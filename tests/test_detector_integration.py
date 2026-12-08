import unittest
import torch


class DetectorTest(unittest.TestCase):
    def test_full_detector_build(self):
        if not torch.cuda.is_available():
            self.skipTest(
                "CUDA unavailable; custom detection operators require a compatible build"
            )
        from types import SimpleNamespace
        import numpy as np
        from tools.common import detector_config
        from pcdet.models import build_network

        cfg = detector_config("configs/virconv_l.yaml", "data/kitti")
        dataset = SimpleNamespace(
            class_names=cfg.CLASS_NAMES,
            test_flip=False,
            point_feature_encoder=SimpleNamespace(num_point_features=8),
            grid_size=np.array([704, 800, 27]),
            voxel_size=np.array([0.1, 0.1, 0.15]),
            point_cloud_range=np.array([0, -40, -3, 70.4, 40, 1]),
        )
        model = build_network(cfg.MODEL, 1, dataset)
        self.assertTrue(any("channel_encoder_attri" in k for k in model.state_dict()))
