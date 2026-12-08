"""Export canonical eight-channel source attributes for Phase Two training."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.common import detector_config, runtime, load_checkpoint


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--detector_config", default="configs/virconv_l.yaml")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args(argv)
    import numpy as np
    import torch
    from pcdet.models import load_data_to_gpu

    if not torch.cuda.is_available():
        raise RuntimeError("Source feature export requires CUDA/custom operators")
    cfg = detector_config(args.detector_config, args.data_root)
    # Use the training split but deterministic evaluation preprocessing.
    split_cfg = dict(cfg.DATA_CONFIG.DATA_SPLIT)
    info_cfg = dict(cfg.DATA_CONFIG.INFO_PATH)
    cfg.DATA_CONFIG.DATA_SPLIT["test"] = split_cfg["train"]
    cfg.DATA_CONFIG.INFO_PATH["test"] = info_cfg["train"]
    model, _, loader = runtime(cfg, args.data_root, False, args.workers)
    load_checkpoint(model, args.checkpoint)
    model.cuda().eval()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    ids = []
    with torch.no_grad():
        for batch in loader:
            frame = str(batch["frame_id"][0])
            load_data_to_gpu(batch)
            batch = model.vfe(batch)
            batch["export_compact_attributes"] = True
            batch = model.backbone_3d(batch)
            path = output / frame
            path.mkdir(parents=True, exist_ok=True)
            np.save(
                path / "features.npy", batch["compact_attribute_cache"].cpu().numpy()
            )
            ids.append(frame)
    (output / "train_ids.txt").write_text("\n".join(ids) + "\n")
    print("Exported", len(ids), "source attribute arrays")


if __name__ == "__main__":
    main()
