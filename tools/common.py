"""Portable experiment configuration, phase selection and checkpoint handling."""
from pathlib import Path
import logging

ROOT = Path(__file__).resolve().parents[1]


def config_file(path):
    import yaml

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError("Configuration not found: " + str(p))
    return yaml.safe_load(p.read_text())


def detector_config(path, data_root):
    from easydict import EasyDict

    def merge(base, override):
        for k, v in override.items():
            if isinstance(v, dict):
                base[k] = merge(base.get(k, {}), v)
            else:
                base[k] = v
        return base

    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    cfg = config_file(p)
    data = cfg["DATA_CONFIG"]
    base = data.pop("_BASE_CONFIG_", None)
    cfg["DATA_CONFIG"] = merge(config_file(p.parent / base) if base else {}, data)
    cfg["DATA_CONFIG"]["DATA_PATH"] = str(Path(data_root).resolve())
    return EasyDict(cfg)


def phase_parameters(model, phase):
    if phase not in (1, 2, 3):
        raise ValueError("phase must be 1, 2 or 3")
    codec = ("backbone_3d.channel_encoder_attri.", "backbone_3d.channel_decoder_attri.")
    names = []
    for name, param in model.named_parameters():
        active = (
            name.startswith(codec)
            if phase == 2
            else not name.startswith(codec)
            if phase == 1
            else True
        )
        param.requires_grad_(active)
        if active:
            names.append(name)
    model.backbone_3d.phase = phase
    return names


def frozen_eval(model):
    # Freeze running statistics as well as weights, but retain training-time soft mask policy.
    for module in model.modules():
        params = list(module.parameters())
        if params and not any(p.requires_grad for p in params):
            module.eval()


def load_checkpoint(model, path, codec_only=False):
    import torch

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            "Checkpoint not found: "
            + str(p)
            + "; train the preceding phase or supply a checkpoint"
        )
    ckpt = torch.load(str(p), map_location="cpu")
    state = ckpt.get("model_state", ckpt.get("state_dict", ckpt))
    if codec_only:
        prefix = (
            "backbone_3d.channel_encoder_attri.",
            "backbone_3d.channel_decoder_attri.",
        )
        state = {k: v for k, v in state.items() if k.startswith(prefix)}
        expected = {k for k in model.state_dict() if k.startswith(prefix)}
        if set(state) != expected:
            raise ValueError(
                "Codec checkpoint parameter names do not match the configured architecture"
            )
        merged = model.state_dict()
        merged.update(state)
        state = merged
    model.load_state_dict(state, strict=True)


def runtime(cfg, data_root, training, workers=2):
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError("Dataset root not found: " + str(root))
    split = "train" if training else "test"
    for name in cfg.DATA_CONFIG.INFO_PATH[split]:
        if not (root / name).is_file():
            raise FileNotFoundError(
                "Missing KITTI metadata: "
                + str(root / name)
                + "; run tools/prepare_kitti.py"
            )
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network

    logger = logging.getLogger("pcfc")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())
    dataset, loader, _ = build_dataloader(
        cfg.DATA_CONFIG,
        cfg.CLASS_NAMES,
        1,
        False,
        root_path=Path(data_root),
        workers=workers,
        training=training,
        logger=logger,
    )
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    return model, dataset, loader
