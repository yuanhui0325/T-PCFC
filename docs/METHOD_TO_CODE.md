# Method to code

| Component | Implementation |
|---|---|
| Canonical geometry / attribute order | `pcdet/models/backbones_3d/spconv_backbone.py`, `VirConvL8x.forward` |
| SE attribute reduction and expansion | `pcdet/models/feature_compaction/compaction.py` |
| Soft training mask / hard inference mask with bounded top-128 fallback | `pcdet/models/feature_compaction/compaction.py`, `hard_mask_indices` |
| Sparse U-Net with stride-2 transpose and stride-1 3x3x3 decoder convolutions | `pcdet/models/feature_compaction/unet.py` |
| Eight-channel attribute reconstruction MSE, 8-to-40-to-8 codec | `pcdet/models/channel_coding/attribute.py`, `pcdet/training/cached_attributes.py` |
| Unit complex power and differentiable AWGN | `pcdet/models/channel_coding/attribute.py`, `ComplexAWGN` |
| Evaluation int8 quantization, step 0.1, truncation and saturation | `pcdet/models/channel_coding/attribute.py`, `Int8SymbolQuantizer` |
| Measured F3/F4 and transmitted representation files | `pcdet/utils/transmission_volume.py`, `TransmissionWriter` |
| Fixed G-PCC / LDPC / BPSK | `geometry_channel/` |
| Training-only prompt-to-F3 nearest-neighbor matching and Gaussian noising | `pcdet/models/feature_upsampling/diffusion.py`, `nearest_reference_indices`, `noisy_training_states` |
| Pure Gaussian inference, fixed prompt conditioning, shared prompt indices | `pcdet/models/feature_upsampling/diffusion.py`, `upsample` |
| Coordinate-gradient path, trilinear output splatting | `pcdet/utils/differentiable_voxelization.py`, `trilinear_voxelize` |
| Joint task losses | `pcdet/models/detectors/voxel_rcnn.py` |
| Phase parameter selection and schedules | `tools/common.py`, `tools/train.py`, `configs/phase*.yaml` |

The registered backbone implements the M=1 configuration. Prompt voxel support and output splatting support are distinct: predictor indices are fixed within a prediction; reconstructed continuous positions determine the final differentiable weights.

Matching is performed before normalization, with a CPU KD-tree and Euclidean distance in z/y/x voxel-index units. No physical-axis rescaling is applied. Each prompt row selects one F3 row; repeated selections are allowed. Equidistant ties may select any nearest row. Both geometry and attributes always use the same selected index. Inference does not execute matching or access F3.
