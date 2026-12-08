import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from easydict import EasyDict


class SourceDefaultsTest(unittest.TestCase):
    def test_original_schedule(self):
        from pcdet.training.optimization import build_optimizer
        from pcdet.training.optimization.learning_schedules_fastai import OneCycle

        model = torch.nn.Sequential(torch.nn.Linear(2, 2))
        opt = build_optimizer(
            model, EasyDict(OPTIMIZER="adam_onecycle", LR=0.01, WEIGHT_DECAY=0.01)
        )
        scheduler = OneCycle(opt, 100, 0.01, [0.95, 0.85], 10, 0.4)
        scheduler.step(0)
        self.assertAlmostEqual(opt.lr, 0.001)
        scheduler.step(40)
        self.assertAlmostEqual(opt.lr, 0.01)
        scheduler.step(100)
        self.assertAlmostEqual(opt.lr, 1e-7)
        self.assertTrue(opt.true_wd)

    def test_paper_voxel_configuration(self):
        from tools.common import detector_config, config_file

        cfg = detector_config("configs/virconv_l.yaml", "data/kitti")
        self.assertEqual(
            cfg.DATA_CONFIG.DATA_PROCESSOR[-1].VOXEL_SIZE, [0.1, 0.1, 0.15]
        )
        self.assertEqual(cfg.MODEL.MAP_TO_BEV.NUM_BEV_FEATURES, 64)
        for phase in [1, 3]:
            c = config_file(f"configs/phase{phase}.yaml")
            self.assertEqual(c["div_factor"], 10)
            self.assertEqual(c["pct_start"], 0.4)
            self.assertEqual(
                c["max_learning_rate"] / c["div_factor"], c["learning_rate"]
            )

    def test_cached_attribute_input_and_mse_gradient(self):
        from pcdet.training.cached_attributes import (
            CachedAttributes,
            AttributeTrainingCodec,
        )

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "scene").mkdir()
            np.save(root / "scene/features.npy", np.ones((9, 8), dtype=np.float32))
            (root / "ids.txt").write_text("scene\n")
            features = CachedAttributes(root, root / "ids.txt")[0]
            model = AttributeTrainingCodec()
            loss = torch.nn.functional.mse_loss(model(features, 5.0, 5.0), features)
            loss.backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_mask_corner_mapping(self):
        from pcdet.models.feature_compaction.compaction import mask_labels

        indices = torch.tensor([[0, 2, 1, 1], [0, 2, 4, 4]], dtype=torch.int32)
        boxes = torch.tensor([[[20.0, 20.0, 20.0, 8.0, 8.0, 8.0, 0.0, 1.0]]])
        labels = mask_labels(indices, boxes, [1, 1, 1], [0, 0, 0, 80, 80, 80], margin=0)
        self.assertEqual(labels[:, 0].tolist(), [1.0, 0.0])
