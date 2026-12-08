"""Prompt-conditioned geometry/attribute recovery for the paper's M=1 setting."""
import math
import torch
from torch import nn
import spconv.pytorch as spconv
from pcdet.utils.differentiable_voxelization import trilinear_voxelize


class ConditionalFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(channels * 2, channels), nn.ReLU(), nn.Linear(channels, channels)
        )

    def forward(self, condition, noisy):
        return self.fusion(torch.cat([condition, noisy], -1))


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, t):
        pos = torch.arange(self.dim // 2, device=t.device, dtype=t.dtype)
        phase = t[:, None] * torch.exp(
            pos * (-math.log(10000.0) / max(self.dim // 2, 1))
        )
        emb = torch.cat([phase.sin(), phase.cos()], -1)
        emb = nn.functional.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.linear2(nn.functional.silu(self.linear1(emb)))


class EnhancedNoisePredictor(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.time_embed = TimeEmbedding(channels)
        self.net = spconv.SparseSequential(
            spconv.SubMConv3d(channels, channels, 3, padding=1, bias=False),
            nn.ReLU(),
            spconv.SubMConv3d(channels, channels, 3, padding=1, bias=False),
            nn.ReLU(),
            spconv.SubMConv3d(channels, channels, 3, padding=1, bias=False),
        )

    def forward(self, features, indices, shape, t):
        # The prompt supplies a unique shared support in the same row order.
        x = spconv.SparseConvTensor(features + self.time_embed(t), indices, shape, 1)
        return self.net(x).features


def normalize(x):
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("Expected a nonempty [N,C] tensor")
    mean = x.mean(0, keepdim=True)
    std = x.std(0, unbiased=len(x) > 1, keepdim=True).clamp_min(1e-8)
    return (x - mean) / std, mean, std


def nearest_reference_indices(reference_coords, prompt_coords):
    """Find one F3 neighbor per prompt row in unnormalized z/y/x grid units.

    A CPU KD-tree avoids allocating the full prompt-by-reference distance
    matrix. Multiple prompt rows may select the same reference row. Equidistant
    ties may select any nearest row; coordinates and attributes use one shared
    index, so their correspondence is preserved. Matching is training-only.
    """
    from scipy.spatial import cKDTree

    for coords in (reference_coords, prompt_coords):
        if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) == 0:
            raise ValueError(
                "Nearest-neighbor matching requires nonempty [N,3] coordinates"
            )
        if not torch.isfinite(coords).all():
            raise ValueError("Matching coordinates must be finite")
    reference = reference_coords.detach().to(device="cpu", dtype=torch.float64).numpy()
    queries = prompt_coords.detach().to(device="cpu", dtype=torch.float64).numpy()
    _, selected = cKDTree(reference).query(queries, k=1, workers=1)
    return torch.as_tensor(selected, device=reference_coords.device, dtype=torch.long)


def noisy_training_states(features, coords, prompt_coords, t):
    """Match F3 pairs to prompt rows, standardize, and add independent noise."""
    if len(features) == 0 or len(features) != len(coords):
        raise ValueError("Training requires nonempty, aligned F3 pairs")
    if features.ndim != 2 or coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("Expected F3 features [N,C] and coordinates [N,3]")
    t = torch.as_tensor(t, dtype=features.dtype, device=features.device).reshape(())
    if not bool(torch.isfinite(t)) or not 0 <= float(t) <= 1:
        raise ValueError("Timestep must be in [0,1]")
    if features.device != coords.device:
        raise ValueError("F3 coordinates and attributes must share a device")
    chosen = nearest_reference_indices(coords, prompt_coords)
    f = normalize(features.detach()[chosen])[0]
    c = normalize(coords.detach()[chosen].to(features.dtype))[0]
    return (
        (1 - t).sqrt() * f + t.sqrt() * torch.randn_like(f),
        (1 - t).sqrt() * c + t.sqrt() * torch.randn_like(c),
    )


def upsample(backbone, low, target_shape, return_prompt=False, training_reference=None):
    if int(backbone.model_cfg.get("DENOISING_STEPS", 1)) != 1:
        raise ValueError("This release implements the paper's M=1 experiment")
    low_prompt = backbone.fusion_conv1(backbone.dilation_conv1(low))
    indices = low_prompt.indices.clone()
    indices[:, 1:] *= 2
    prompt = spconv.SparseConvTensor(low_prompt.features, indices, target_shape, 1)
    prompt = backbone.fusion_conv2(backbone.dilation_conv2(prompt))
    feat, fm, fs = normalize(prompt.features)
    coords, cm, cs = normalize(prompt.indices[:, 1:].to(feat.dtype))
    n = len(feat)
    if backbone.training:
        if training_reference is None:
            raise ValueError("F3 reference is required during training only")
        t = torch.rand((), device=feat.device, dtype=feat.dtype)
        noisy_f, noisy_c = noisy_training_states(
            training_reference.features,
            training_reference.indices[:, 1:],
            prompt.indices[:, 1:],
            t,
        )
    else:
        # Pure-noise inference never reads original F3 values or statistics.
        t = feat.new_tensor(1.0)
        noisy_f, noisy_c = torch.randn_like(feat), torch.randn_like(coords)
    ff = backbone.feat_fusion(feat, noisy_f)
    fc = backbone.coord_fusion(coords, noisy_c)
    query = prompt.indices
    times = t.expand(n)
    nf = backbone.feat_noise_predictor(ff, query, target_shape, times)
    nc = backbone.coord_noise_predictor(fc, query, target_shape, times)
    recovered = (noisy_f - nf) * fs + fm
    continuous = (noisy_c - nc) * cs + cm
    extent = continuous.new_tensor(target_shape)
    continuous = (extent - 1) * torch.sigmoid(continuous / extent)
    output_indices, output_features = trilinear_voxelize(
        continuous, recovered, target_shape
    )
    result = spconv.SparseConvTensor(output_features, output_indices, target_shape, 1)
    return (result, low_prompt) if return_prompt else result
