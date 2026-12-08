import unittest
import torch
import numpy as np
from easydict import EasyDict
from pcdet.models.backbones_3d import VirConvL8x
from pcdet.models.feature_compaction.compaction import hard_mask_indices


class RegistrationTest(unittest.TestCase):
    def test_backbone_build_registration_and_optimizer(self):
        model = VirConvL8x(
            EasyDict(NUM_FILTERS=[16, 32, 64, 64]),
            8,
            np.array([704, 800, 27]),
            [0.1, 0.1, 0.15],
            [0, -40, -3, 70.4, 40, 1],
        )
        state = model.state_dict()
        for prefix in [
            "channel_encoder_attri",
            "channel_decoder_attri",
            "reducer",
            "expander",
            "model_UNet3D",
            "feat_noise_predictor",
        ]:
            self.assertTrue(any(k.startswith(prefix + ".") for k in state), prefix)
        optimizer = torch.optim.Adam(model.parameters())
        ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
        self.assertTrue(all(id(p) in ids for p in model.parameters()))

    def test_channels_and_se_gradient(self):
        import spconv.pytorch as spconv
        from pcdet.models.feature_compaction.compaction import (
            SparseSEReduction,
            SparseSEExpansion,
        )

        indices = torch.tensor(
            [[0, 1, 1, 1], [0, 2, 2, 2], [0, 3, 3, 3]], dtype=torch.int32
        )
        x = spconv.SparseConvTensor(
            torch.randn(3, 64, requires_grad=True), indices, [8, 8, 8], 1
        )
        r, e = SparseSEReduction(), SparseSEExpansion()
        self.assertEqual(e.se[0].out_features, 48)
        y = r(x)
        z = e(y)
        self.assertEqual(y.features.shape[1], 8)
        self.assertEqual(y.indices[:, 1:].shape[1] + y.features.shape[1], 11)
        self.assertEqual(z.features.shape[1], 64)
        z.features.square().mean().backward()
        for mod in [r, e]:
            for name, p in mod.named_parameters():
                self.assertIsNotNone(p.grad, name)

    def test_failsafe_only_when_empty(self):
        self.assertEqual(len(hard_mask_indices(torch.full((200, 1), -20.0))), 128)
        logits = torch.full((200, 1), -20.0)
        logits[0] = 20.0
        self.assertEqual(len(hard_mask_indices(logits)), 1)
        self.assertEqual(len(hard_mask_indices(torch.full((7, 1), -20.0))), 7)

    def test_three_phase_parameter_selection(self):
        from tools.common import phase_parameters

        model = torch.nn.Module()
        model.backbone_3d = VirConvL8x(
            EasyDict(NUM_FILTERS=[16, 32, 64, 64]),
            8,
            np.array([32, 32, 16]),
            [0.1, 0.1, 0.15],
            [0, -40, -3, 70.4, 40, 1],
        )
        model.dense_head = torch.nn.Linear(4, 4)
        for phase in [1, 2, 3]:
            names = phase_parameters(model, phase)
            codec = [
                n
                for n in names
                if ".channel_encoder_attri." in n or ".channel_decoder_attri." in n
            ]
            self.assertEqual(bool(codec), phase != 1)
            self.assertEqual("dense_head.weight" in names, phase != 2)
            self.assertEqual(
                any(".coord_noise_predictor." in n for n in names), phase != 2
            )

    def test_paper_focal_sum(self):
        from pcdet.models.feature_compaction.compaction import mask_focal_loss

        logits = torch.zeros(3, 1)
        targets = torch.tensor([[1.0], [0.0], [1.0]])
        self.assertTrue(
            torch.allclose(
                mask_focal_loss(logits, targets, reduction="sum"),
                3 * mask_focal_loss(logits, targets, reduction="mean"),
            )
        )
