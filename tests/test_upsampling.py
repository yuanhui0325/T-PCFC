import unittest
import numpy as np
import torch
from easydict import EasyDict
from pcdet.models.backbones_3d import VirConvL8x
from pcdet.models.feature_upsampling.diffusion import upsample


class UpsamplingTest(unittest.TestCase):
    @unittest.skipUnless(
        torch.cuda.is_available(),
        "CUDA unavailable: spconv implicit-GEMM dilation requires GPU",
    )
    def test_one_step_feature_gradient(self):
        import spconv.pytorch as spconv

        torch.manual_seed(5)
        model = (
            VirConvL8x(
                EasyDict(NUM_FILTERS=[16, 32, 64, 64]),
                8,
                np.array([32, 32, 16]),
                [0.1, 0.1, 0.15],
                [0, -40, -3, 70.4, 40, 1],
            )
            .cuda()
            .eval()
        )
        indices = torch.tensor(
            [[0, 2, 2, 2], [0, 2, 3, 2], [0, 3, 2, 3], [0, 3, 3, 3]],
            dtype=torch.int32,
            device="cuda",
        )
        values = torch.randn(4, 64, device="cuda", requires_grad=True)
        low = spconv.SparseConvTensor(values, indices, [8, 8, 8], 1)
        result = upsample(model, low, [16, 16, 16])
        self.assertEqual(result.features.shape[1], 64)
        self.assertEqual(len(result.indices), len(torch.unique(result.indices, dim=0)))
        positions = (
            result.indices[:, 1:].float() * values.new_tensor([1.0, 2.0, 3.0])
        ).sum(-1)
        (result.features * positions[:, None]).square().mean().backward()
        coord_grads = [p.grad for p in model.coord_noise_predictor.parameters()]
        self.assertTrue(
            all(g is not None and torch.isfinite(g).all() for g in coord_grads)
        )
        self.assertGreater(sum(g.abs().sum().item() for g in coord_grads), 0.0)
        self.assertIsNotNone(values.grad)
        self.assertTrue(
            any(p.grad is not None for p in model.feat_noise_predictor.parameters())
        )
