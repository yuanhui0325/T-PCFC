# Derived from VirConv / OpenPCDet; see docs/THIRD_PARTY.md.
from .voxel_rcnn import VoxelRCNN


def build_detector(model_cfg, num_class, dataset):
    if model_cfg.NAME != "VoxelRCNN":
        raise ValueError("This release supports VirConv-L / VoxelRCNN on KITTI only")
    return VoxelRCNN(model_cfg, num_class, dataset)
