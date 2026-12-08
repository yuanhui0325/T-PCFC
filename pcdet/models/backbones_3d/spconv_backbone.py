# Derived from VirConv / OpenPCDet; see docs/THIRD_PARTY.md.
"""Single public VirConv-L backbone: registered coding and reconstruction modules."""
from functools import partial
from pcdet.utils.voxel_order import canonical_permutation
import torch
from torch import nn
import spconv.pytorch as spconv
import MinkowskiEngine as ME
from pcdet.datasets.augmentor.X_transform import X_TRANS
from .virconv_layers import NRConvBlock, layer_voxel_discard
from ..feature_compaction.unet import UNet3D
from ..feature_compaction.compaction import (
    SparseSEReduction,
    SparseSEExpansion,
    hard_mask_indices,
)
from ..channel_coding.attribute import channel_encoder, channel_decoder, ComplexAWGN
from ..feature_upsampling.diffusion import (
    ConditionalFusion,
    EnhancedNoisePredictor,
    upsample,
)


class VirConvL8x(nn.Module):
    def __init__(
        self,
        model_cfg,
        input_channels,
        grid_size,
        voxel_size=None,
        point_cloud_range=None,
        **kwargs,
    ):
        super().__init__()
        self.model_cfg = model_cfg
        self.sparse_shape = list(grid_size[::-1] + [1, 0, 0])
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range
        # Two stride-2, padding-1 convolutions: F3 support shape from fixed grid geometry.
        self.high_resolution_shape = [
            (int(size) + 3) // 4 for size in self.sparse_shape
        ]
        self.x_trans_train = X_TRANS()
        self.phase = 1
        self.geometry_channel = None
        self.transmission_writer = None
        self.true_snr = 20.0
        self.estimated_snr = 20.0
        nf = model_cfg.NUM_FILTERS
        norm = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        self.vir_conv1 = NRConvBlock(input_channels, nf[0], stride=1, indice_key="vir1")
        self.vir_conv2 = NRConvBlock(nf[0], nf[1], stride=2, indice_key="vir2")
        self.vir_conv3 = NRConvBlock(nf[1], nf[2], stride=2, indice_key="vir3")
        self.vir_conv4 = NRConvBlock(
            nf[2], nf[3], stride=2, padding=(0, 1, 1), indice_key="vir4"
        )
        for block in [self.vir_conv1, self.vir_conv2, self.vir_conv3, self.vir_conv4]:
            block.voxel_size = voxel_size
            block.point_cloud_range = point_cloud_range
        self.reducer = SparseSEReduction(64, 8)
        self.model_UNet3D = UNet3D(in_channels=8, out_channels=1, device="cpu")
        self.channel_encoder_attri = channel_encoder(8, 5)
        self.channel_decoder_attri = channel_decoder(40, 5)
        self.attribute_channel = ComplexAWGN(model_cfg.get("POWER_EPS", 1e-8))
        self.expander = SparseSEExpansion(8, 64)
        for name in ["dilation_conv1", "dilation_conv2"]:
            setattr(
                self,
                name,
                spconv.SparseSequential(
                    spconv.SparseConv3d(
                        64, 64, 3, stride=1, padding=2, dilation=2, bias=False
                    ),
                    norm(64),
                    nn.ReLU(),
                ),
            )
        for name in ["fusion_conv1", "fusion_conv2"]:
            setattr(
                self,
                name,
                spconv.SparseSequential(
                    spconv.SubMConv3d(64, 64, 3, bias=False), norm(64), nn.ReLU()
                ),
            )
        self.feat_fusion = ConditionalFusion(64)
        self.coord_fusion = ConditionalFusion(3)
        self.feat_noise_predictor = EnhancedNoisePredictor(64)
        self.coord_noise_predictor = EnhancedNoisePredictor(3)
        self.conv_out = spconv.SparseSequential(
            spconv.SparseConv3d(64, 64, (3, 1, 1), stride=(2, 1, 1), bias=False),
            norm(64),
            nn.ReLU(),
        )
        self.num_point_features = {
            "x_conv1": 16,
            "x_conv2": 32,
            "x_conv3": 64,
            "x_conv4": 64,
        }

    def forward(self, batch_dict):
        if batch_dict["batch_size"] != 1 or "transform_param" in batch_dict:
            raise ValueError(
                "Public reference path supports one unflipped scene per batch"
            )
        features = batch_dict["voxel_features"].clone()
        features[:, 4:7] = 0
        x = spconv.SparseConvTensor(
            features, batch_dict["voxel_coords"].int(), self.sparse_shape, 1
        )
        stages = []
        for i in range(1, 5):
            x = getattr(self, "vir_conv" + str(i))(
                x,
                1,
                batch_dict["calib"],
                2 ** (i - 1),
                self.x_trans_train,
                batch_dict.get("aug_param"),
            )
            if self.training and i < 4:
                x = layer_voxel_discard(
                    x, self.model_cfg.get("LAYER_DISCARD_RATE", 0.1)
                )
            stages.append(x)
        compact = self.reducer(stages[-1])
        mx = ME.SparseTensor(features=compact.features, coordinates=compact.indices)
        prediction = self.model_UNet3D(mx)
        # MinkowskiEngine may reorder coordinates: align logits with input voxels.
        lookup = {
            tuple(v): i for i, v in enumerate(prediction.C.detach().cpu().tolist())
        }
        order = torch.tensor(
            [lookup[tuple(v)] for v in compact.indices.detach().cpu().tolist()],
            device=features.device,
        )
        logits = prediction.F[order]
        batch_dict["mask_logits"] = logits
        batch_dict["mask_indices"] = compact.indices
        if self.training:
            compact = compact.replace_feature(compact.features * logits.sigmoid())
        else:
            keep = hard_mask_indices(logits)
            compact = spconv.SparseConvTensor(
                compact.features[keep], compact.indices[keep], compact.spatial_shape, 1
            )
        # Canonical radix order shared by geometry and attribute transmission.
        order = canonical_permutation(compact.indices[:, 1:])
        compact = spconv.SparseConvTensor(
            compact.features[order], compact.indices[order], compact.spatial_shape, 1
        )
        original = compact.features
        if batch_dict.get("export_compact_attributes", False):
            batch_dict["compact_attribute_cache"] = original
            return batch_dict
        batch_dict["attribute_mse"] = original.sum() * 0
        if self.phase != 1:
            encoded = self.channel_encoder_attri(original, self.estimated_snr)
            received = self.attribute_channel(encoded, self.true_snr)
            decoded = self.channel_decoder_attri(received, self.estimated_snr)
            batch_dict["attribute_mse"] = nn.functional.mse_loss(decoded, original)
            compact = compact.replace_feature(decoded)
        if self.phase == 2:
            return batch_dict
        if self.geometry_channel is not None:
            if self.training:
                raise RuntimeError("Fixed geometry transmission is evaluation-only")
            coords = self.geometry_channel(
                compact.indices[:, 1:].detach().cpu().numpy(), self.true_snr
            )
            indices = torch.cat(
                [
                    compact.indices[:, :1],
                    torch.as_tensor(coords, device=features.device, dtype=torch.int32),
                ],
                -1,
            )
            compact = spconv.SparseConvTensor(
                compact.features, indices, compact.spatial_shape, 1
            )
        if self.transmission_writer is not None:
            if self.training or self.phase != 3:
                raise RuntimeError(
                    "Transmission export requires Phase Three evaluation"
                )
            self.transmission_writer.write(
                str(batch_dict["frame_id"][0]),
                stages[2],
                stages[3],
                self.attribute_channel.symbol_quantizer.last_symbols,
                self.geometry_channel,
            )
        recovered = self.expander(compact)
        out = self.conv_out(recovered)
        high, roi_low = upsample(
            self,
            recovered,
            self.high_resolution_shape,
            return_prompt=True,
            training_reference=stages[2] if self.training else None,
        )
        batch_dict.update(
            encoded_spconv_tensor=out,
            encoded_spconv_tensor_stride=8,
            multi_scale_3d_features={
                "x_conv1": stages[0],
                "x_conv2": stages[1],
                "x_conv3": high,
                "x_conv4": roi_low,
            },
            multi_scale_3d_strides={
                "x_conv1": 1,
                "x_conv2": 2,
                "x_conv3": 4,
                "x_conv4": 8,
            },
        )
        return batch_dict
