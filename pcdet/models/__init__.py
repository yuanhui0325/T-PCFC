# Derived from VirConv / OpenPCDet; see docs/THIRD_PARTY.md.
import numpy as np
import torch


def build_network(model_cfg, num_class, dataset):
    from .detectors import build_detector

    return build_detector(model_cfg, num_class, dataset)


def load_data_to_gpu(batch_dict, device="cuda"):
    for key, val in list(batch_dict.items()):
        if isinstance(val, np.ndarray) and key not in [
            "frame_id",
            "metadata",
            "calib",
            "image_shape",
            "seq_id",
        ]:
            batch_dict[key] = torch.from_numpy(val).float().to(device)
