"""Evaluate a user-provided checkpoint; full geometry is the default path."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.common import config_file, detector_config, runtime, load_checkpoint


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/evaluation.yaml")
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--true_snr", type=float)
    p.add_argument("--estimated_snr", type=float)
    p.add_argument("--geometry_mode", choices=["full", "ideal"])
    p.add_argument("--tmc3")
    p.add_argument("--output", default="output/evaluation")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--save_transmission",
        action="store_true",
        help="Save F3/F4 files, int8 attribute symbols and geometry bitstreams",
    )
    p.add_argument("--validate_args", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = config_file(args.config)
    if args.validate_args:
        detector_config(cfg["detector_config"], args.data_root)
        print("Arguments parsed; no checkpoint, dataset or model loaded")
        return
    import torch, numpy as np, json

    if not torch.cuda.is_available():
        raise RuntimeError("Detector evaluation requires CUDA/custom operators")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model, dataset, loader = runtime(
        detector_config(cfg["detector_config"], args.data_root),
        args.data_root,
        False,
        args.workers,
    )
    load_checkpoint(model, args.checkpoint)
    model.cuda().eval()
    backbone = model.backbone_3d
    backbone.phase = 3
    backbone.true_snr = cfg["true_snr"] if args.true_snr is None else args.true_snr
    backbone.estimated_snr = (
        cfg["estimated_snr"] if args.estimated_snr is None else args.estimated_snr
    )
    mode = args.geometry_mode or cfg["geometry_mode"]
    if mode == "full":
        from geometry_channel.channel import GeometryChannel

        backbone.geometry_channel = GeometryChannel(
            args.tmc3 or cfg["tmc3"], seed=args.seed
        )
    from pcdet.models import load_data_to_gpu

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.save_transmission:
        from pcdet.utils.transmission_volume import TransmissionWriter

        backbone.transmission_writer = TransmissionWriter(output / "transmission")
    annotations = []
    with torch.no_grad():
        for batch in loader:
            load_data_to_gpu(batch)
            predictions, _ = model(batch)
            annotations.extend(
                dataset.generate_prediction_dicts(
                    batch, predictions, dataset.class_names, output_path=None
                )
            )
    text, metrics = dataset.evaluation(
        annotations, dataset.class_names, eval_metric="kitti"
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if backbone.transmission_writer is not None:
        print("Volume accounting:", backbone.transmission_writer.summarize())
    print(text)
    return metrics


if __name__ == "__main__":
    main()
