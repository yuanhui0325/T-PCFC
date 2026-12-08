# Third-party components

Third-party components retain their original licenses and attribution. No additional project-wide license is specified.

| Component | License / distribution |
|---|---|
| VirConv / OpenPCDet-derived detector, data utilities and CUDA operators | Apache-2.0; see `third_party/VirConv_OpenPCDet_APACHE_2_0.txt`. Cite VirConv (Wu et al., CVPR 2023) and OpenPCDet. |
| KITTI evaluator | MIT; see `third_party/KITTI_EVALUATOR_LICENSE.txt`. Dataset use is subject to separate KITTI terms. |
| MinkowskiEngine | External MIT-licensed dependency; notice retained under `third_party/`. |
| MPEG G-PCC / TMC13 | External dependency. The BSD-style notice and additional-rights statement from TMC13 v31.0-rc1 are retained in `third_party/GPCC_COPYING.txt`. The paper uses v23.0; external installations retain their accompanying terms. |
| pyldpc 0.7.9 | External BSD-3-Clause dependency; see `third_party/PYLDPC_LICENSE.txt`. |
| spconv / cumm, PyTorch, NumPy, SciPy, Numba, scikit-image, easydict, PyYAML and prefetch-generator | External dependencies distributed under their respective upstream terms. |

Upstream projects: `Haiyang-Wang/VirConv`, `open-mmlab/OpenPCDet`, `NVIDIA/MinkowskiEngine`, `MPEGGroup/mpeg-pcc-tmc13`, `hichamjanati/pyldpc`, and `traveller59/spconv`. Optimizer utilities retain the attribution chain to SECOND/second.pytorch and fastai-style optimization.

The derived detector includes the T-PCFC feature compaction, attribute channel, conditional reconstruction, and training/evaluation interfaces. Original copyright and license notices are preserved.
