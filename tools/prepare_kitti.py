"""Generate metadata for user-owned KITTI data; no data is distributed."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--config", default="configs/virconv_l.yaml")
    p.add_argument("--validate_args", action="store_true")
    a = p.parse_args(argv)
    from tools.common import detector_config

    cfg = detector_config(a.config, a.data_root)
    if a.validate_args:
        print("Data preparation arguments parsed")
        return
    from pcdet.datasets.kitti.kitti_dataset_mm import create_kitti_infos

    root = Path(a.data_root)
    if not root.is_dir():
        p.error("User KITTI data directory does not exist")
    create_kitti_infos(cfg.DATA_CONFIG, cfg.CLASS_NAMES, root, root, a.workers)


if __name__ == "__main__":
    main()
