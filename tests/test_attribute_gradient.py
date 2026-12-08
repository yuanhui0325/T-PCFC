import unittest
import torch
from pcdet.models.channel_coding.attribute import (
    channel_encoder,
    channel_decoder,
    ComplexAWGN,
)


class GradientTest(unittest.TestCase):
    def test_gradient_and_odd_padding(self):
        torch.manual_seed(3)
        e = channel_encoder()
        d = channel_decoder()
        x = torch.randn(9, 8, requires_grad=True)
        y = d(ComplexAWGN()(e(x, 15.0), 0.0), 15.0)
        self.assertEqual(tuple(y.shape), (9, 8))
        y.square().mean().backward()
        for module in [e, d]:
            for name, p in module.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertGreater(x.grad.abs().sum().item(), 0.0)

    def test_snr_separation(self):
        e = channel_encoder()
        x = torch.randn(8, 8)
        h = e(x, 15.0)
        torch.manual_seed(4)
        a = ComplexAWGN()(h, 0.0)
        torch.manual_seed(4)
        b = ComplexAWGN()(h, 20.0)
        self.assertFalse(torch.allclose(a, b))
        self.assertFalse(torch.allclose(e(x, 0.0), e(x, 20.0)))

    def test_second_residual_uses_modulated_input(self):
        e = channel_encoder()
        seen = {}
        handle = e.residual_block2.register_forward_pre_hook(
            lambda m, a: seen.update(input=a[0])
        )
        x = torch.randn(8, 8)
        h = e.raw_residual(x) + e.residual_block1(x)
        condition = torch.cat([h, torch.full((8, 1), 10.0)], -1)
        modulated = h * e.factor_block1(condition) + e.addition_block1(condition)
        e(x, 10.0)
        handle.remove()
        self.assertTrue(torch.allclose(seen["input"], modulated))

    def test_registered_sparse_attribute_path(self):
        import spconv.pytorch as spconv
        from pcdet.models.feature_compaction.compaction import (
            SparseSEReduction,
            SparseSEExpansion,
        )

        torch.manual_seed(6)
        r, e, d, a = (
            SparseSEReduction(),
            channel_encoder(),
            channel_decoder(),
            SparseSEExpansion(),
        )
        features = torch.randn(3, 64, requires_grad=True)
        indices = torch.tensor(
            [[0, 1, 1, 1], [0, 2, 2, 2], [0, 3, 3, 3]], dtype=torch.int32
        )
        x = spconv.SparseConvTensor(features, indices, [8, 8, 8], 1)
        compact = r(x)
        decoded = d(ComplexAWGN()(e(compact.features, 15.0), 5.0), 15.0)
        restored = a(compact.replace_feature(decoded))
        restored.features.square().mean().backward()
        for module in [r, e, d, a]:
            self.assertTrue(
                all(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in module.parameters()
                )
            )
            self.assertGreater(
                sum(p.grad.abs().sum().item() for p in module.parameters()), 0.0
            )
        self.assertGreater(features.grad.abs().sum().item(), 0.0)
