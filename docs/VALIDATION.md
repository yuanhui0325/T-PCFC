# Tests

Run the checks from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
python tools/audit_release.py
```

The suite covers phase parameter selection, eight-channel attribute MSE, floating-point training gradients, evaluation int8 truncation and saturation, odd-row complex packing, unit power, AWGN variance, canonical voxel order, nearest-neighbor reference matching, pure-noise initialization, shared prompt support, trilinear coordinate gradients and collision sums, file-volume accounting, and command-line configuration parsing.

Full detector construction and sparse upsampling checks require CUDA and compiled detection operators. Geometry roundtrip checks require pyldpc and the G-PCC executable; set `TMC3` to its path. These checks are selected automatically when their dependencies are available. CPU predictor doubles check tensor composition and gradients independently of the sparse CUDA kernels.

Dataset training and KITTI AP evaluation use the commands in the main README and require prepared KITTI multimodal inputs and a compatible CUDA environment.
