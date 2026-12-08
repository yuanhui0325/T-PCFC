"""Reuse one checkpoint for all true/estimated SNR pairs; never train."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--true_snr", nargs="+", type=float, required=True)
    p.add_argument("--estimated_snr", nargs="+", type=float, required=True)
    p.add_argument("--tmc3", default="tmc3")
    p.add_argument("--output", default="output/mismatch")
    p.add_argument("--geometry_mode", choices=["full", "ideal"], default="full")
    p.add_argument("--validate_args", action="store_true")
    p.add_argument("--save_transmission", action="store_true")
    a = p.parse_args(argv)
    if a.validate_args:
        print("SNR grid parsed; no model loaded")
        return
    from tools.test import main as evaluate

    for true in a.true_snr:
        for estimate in a.estimated_snr:
            evaluate(
                [
                    "--checkpoint",
                    a.checkpoint,
                    "--data_root",
                    a.data_root,
                    "--true_snr",
                    str(true),
                    "--estimated_snr",
                    str(estimate),
                    "--tmc3",
                    a.tmc3,
                    "--geometry_mode",
                    a.geometry_mode,
                    "--output",
                    str(Path(a.output) / f"true_{true}_estimated_{estimate}"),
                ]
                + (["--save_transmission"] if a.save_transmission else [])
            )


if __name__ == "__main__":
    main()
