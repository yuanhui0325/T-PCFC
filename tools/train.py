"""Three-stage KITTI training. No training runs occur on import or --help."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.common import (
    config_file,
    detector_config,
    phase_parameters,
    frozen_eval,
    load_checkpoint,
    runtime,
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--data_root", default="data/kitti")
    p.add_argument("--feature_root")
    p.add_argument("--train_list")
    p.add_argument("--phase", type=int, choices=[1, 2, 3])
    p.add_argument("--epochs", type=int)
    p.add_argument("--output", default="output/run")
    p.add_argument("--init_checkpoint")
    p.add_argument("--source_checkpoint")
    p.add_argument("--codec_checkpoint")
    p.add_argument("--max_lr", type=float)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--validate_args", action="store_true")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    cfg = config_file(args.config)
    phase = args.phase or cfg["phase"]
    epochs = args.epochs or cfg["epochs"]
    if epochs <= 0:
        p.error("epochs must be positive")
    if args.validate_args:
        detector_config(cfg["detector_config"], args.data_root)
        print("Arguments and configuration parsed; no model or data loaded")
        return
    if phase == 2:
        if not args.feature_root or not args.train_list:
            p.error(
                "Phase Two requires --feature_root and --train_list for user-owned cached attributes"
            )
        import torch

        torch.manual_seed(args.seed)
        from pcdet.training.cached_attributes import train_cached_attributes

        train_cached_attributes(args, cfg)
        return
    if phase == 3 and not (args.init_checkpoint or args.source_checkpoint):
        p.error("Phase Three requires --source_checkpoint or --init_checkpoint")
    if phase == 3 and not (args.init_checkpoint or args.codec_checkpoint):
        p.error(
            "Phase Three requires --codec_checkpoint or a complete --init_checkpoint"
        )
    import random, numpy as np, torch, json

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Full sparse detector training requires CUDA and compiled custom operators"
        )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    detector_cfg = detector_config(cfg["detector_config"], args.data_root)
    model, _, loader = runtime(detector_cfg, args.data_root, True, args.workers)
    if args.init_checkpoint or args.source_checkpoint:
        load_checkpoint(model, args.init_checkpoint or args.source_checkpoint)
    if args.codec_checkpoint:
        load_checkpoint(model, args.codec_checkpoint, codec_only=True)
    names = phase_parameters(model, phase)
    model.cuda()
    parameters = [p for p in model.parameters() if p.requires_grad]
    from easydict import EasyDict
    from pcdet.training.optimization import build_optimizer
    from pcdet.training.optimization.learning_schedules_fastai import OneCycle

    peak = args.max_lr if args.max_lr is not None else cfg["max_learning_rate"]
    if peak <= 0:
        p.error("Configured learning rate must be positive")
    optim_cfg = EasyDict(
        OPTIMIZER="adam_onecycle", LR=peak, WEIGHT_DECAY=cfg["weight_decay"]
    )
    optimizer = build_optimizer(model, optim_cfg)
    scheduler = OneCycle(
        optimizer,
        epochs * len(loader),
        peak,
        cfg["moms"],
        cfg["div_factor"],
        cfg["pct_start"],
    )
    global_step = 0
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "trainable_parameters.json").write_text(json.dumps(names, indent=2))
    from pcdet.models import load_data_to_gpu

    for epoch in range(epochs):
        for batch in loader:
            model.train()
            frozen_eval(model)
            true_snr = float(np.random.uniform(cfg["snr_min"], cfg["snr_max"]))
            model.backbone_3d.true_snr = true_snr
            model.backbone_3d.estimated_snr = true_snr + cfg["estimated_snr_offset"]
            scheduler.step(global_step)
            load_data_to_gpu(batch)
            optimizer.zero_grad()
            ret, _, _ = model(batch)
            loss = ret["loss"].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, cfg["gradient_clip"])
            optimizer.step()
            global_step += 1
        torch.save(
            {
                "model_state": model.state_dict(),
                "phase": phase,
                "epoch": epoch + 1,
                "config": cfg,
                "trainable_parameters": names,
            },
            output / f"checkpoint_epoch_{epoch+1}.pth",
        )
        print("phase", phase, "epoch", epoch + 1, "last_loss", float(loss.detach()))


if __name__ == "__main__":
    main()
