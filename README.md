# T-PCFC: Point Cloud Feature Coding

Implementation of **Point Cloud Feature Coding for Object Detection over an Error-Prone Cloud-Edge Collaborative System**. This source release implements the method with one denoising step (`M=1`) and provides a KITTI / VirConv-L training and evaluation interface.

## Installation

Use Python 3.9 with compatible PyTorch/CUDA, spconv 2.x and MinkowskiEngine 0.5.x installations. Install these compiled dependencies separately, then run:

```bash
python -m pip install -r requirements.txt
PCFC_BUILD_CUDA=1 python -m pip install -e . --no-build-isolation
```

The CUDA toolkit must match PyTorch. The second command builds the retained detection operators. G-PCC `tmc3` must be installed separately for full transmission evaluation. See [third-party notices](docs/THIRD_PARTY.md).

## Data

Prepare KITTI, ImageSets lists and the multimodal virtual-point files expected by `KittiDatasetMM.get_lidar_mm` in `training/velodyne_depth`. Depth / virtual-point generation is an external prerequisite; this release starts from prepared multimodal points.

```bash
python tools/prepare_kitti.py --data_root data/kitti
```

The configuration uses the paper's voxel size `(0.1, 0.1, 0.15)` and matching BEV feature dimensions. Other datasets and detectors require separate adapters.

## Training

```bash
python tools/train.py --config configs/phase1.yaml --data_root data/kitti --output output/phase1
python tools/export_attributes.py --data_root data/kitti \
  --checkpoint output/phase1/checkpoint_epoch_50.pth --output data/attribute_cache
python tools/train.py --config configs/phase2.yaml \
  --feature_root data/attribute_cache --train_list data/attribute_cache/train_ids.txt --output output/phase2
python tools/train.py --config configs/phase3.yaml --data_root data/kitti \
  --source_checkpoint output/phase1/checkpoint_epoch_50.pth \
  --codec_checkpoint output/phase2/checkpoint_epoch_20.pth --output output/phase3
```

Phases use 50 / 20 / 5 epochs. Objectives are `L1 = Lmask + 10 Ldet`, `L2 = attribute MSE`, and `L3 = L1 + L2`. Phase Two compares eight-channel source attributes with eight-channel decoded attributes. No auxiliary diffusion loss is added. Phase One bypasses the attribute channel; Phase Two trains only the attribute codec; Phase Three enables all registered neural modules. Conventional geometry coding is outside autograd.

Phase One and Three use cosine OneCycle with divisor 10, start rates 0.01 and 1e-7, and corresponding peaks 0.1 and 1e-6. Phase Two uses Adam at 1e-4. Runtime outputs include the optimizer parameter names. Checkpoints are loaded strictly against the configured architecture.

## Conditional reconstruction

- Geometry and attributes are synchronously sorted by a deterministic coordinate key before separate transmission. Recovered geometry is aligned to the same order before pairing with decoded attributes.
- Training matches each high-resolution prompt voxel to its nearest F3 voxel using Euclidean distance in the same unnormalized voxel-grid coordinates. The corresponding coordinate-attribute pair is selected together, preserving prompt row order; several prompt voxels may share one F3 neighbor. Matched coordinates and attributes are standardized separately and noised at a sampled timestep.
- Inference starts from independent standard Gaussian geometry and attribute states. F3 values and statistics are not accessed at inference.
- Both predictors use the unnormalized integer coordinates of the high-resolution prompt as their shared sparse support. The three- and 64-channel fused representations are floating-point features.
- One noise-prediction/subtraction update is followed by amplitude/coordinate-scale restoration using prompt statistics. Continuous coordinates are smoothly bounded to the target grid. Trilinear splatting distributes attributes to eight neighbors, summing collisions. This same operation is used in training and inference and provides the detection-gradient path to the geometry predictor.

The implementation uses one residual prediction and subtraction update (`M=1`, `t=1` at inference).

## Evaluation

```bash
python tools/test.py --data_root data/kitti --checkpoint output/phase3/checkpoint_epoch_5.pth \
  --true_snr 10 --estimated_snr 10 --tmc3 /path/to/tmc3 --save_transmission
python tools/evaluate_snr_mismatch.py --data_root data/kitti --checkpoint output/phase3/checkpoint_epoch_5.pth \
  --true_snr 0 5 10 15 20 --estimated_snr 0 5 10 15 20 --tmc3 /path/to/tmc3
```

`--geometry_mode ideal` explicitly bypasses geometry transmission. Full mode uses lossless G-PCC, LDPC, BPSK and AWGN; unsupported or failed geometry recovery raises an error. KITTI AP uses R40.

## SNR and volume accounting

The attribute signal is normalized by `sqrt(mean(abs(z)**2))`. With `gamma = 10**(SNR_dB/10)`, real and imaginary AWGN components each have variance `1/(2*gamma)`, and total complex noise power is `1/gamma`. Unit-power BPSK uses the corresponding real component. The sample-dependent attribute scale is assumed perfectly available at the receiver; its transmission and protection overhead is not modeled.

CR uses saved F3 plus F4 coordinate/attribute file sizes as its numerator (int32 indices, float32 attributes). Measured file sizes include format overhead. The normalization-factor overhead is excluded. Source-coded volumes use G-PCC / CABAC file bytes; protected geometry uses packed LDPC bits including padding. DeepJSCC attributes use floating-point symbols during training. Evaluation applies `q = clip(trunc(10*z), -128, 127)` and stores the components as int8. The same components are converted to floating point and divided by 10 before complex representation, power normalization and AWGN injection. Thus detection evaluation includes the quantization used for file-volume accounting.

With `--save_transmission`, evaluation saves the original F3/F4 arrays, the exact int8 attribute components used by the channel, the G-PCC bitstream and byte-packed LDPC codewords under `output/evaluation/transmission/<frame_id>/`. `volume.json` records measured file sizes and symbol counts; `summary.json` reports the ratio of total uncompressed bytes to total coded bytes. Measurement JSON files are not payload files. In ideal geometry mode, full-transmission CR is not reported. The file-volume ratio and the number of continuous complex channel uses are reported separately.

```bash
python tools/compute_compression_ratio.py --uncompressed_bytes 1000 --representation_bytes 10 --scope scheme4_source
```

Inputs to this utility are measured bytes, not generated paper results. CABAC baseline bitstreams must be obtained with an external DeepCABAC installation; this repository's learned transmission path uses DeepJSCC.

## Validation

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
python tools/audit_release.py
```

See [test requirements](docs/VALIDATION.md) for CPU and CUDA checks.
