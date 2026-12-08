import unittest
import torch
from pcdet.models.channel_coding.attribute import ComplexAWGN


class PowerTest(unittest.TestCase):
    def test_unit_power(self):
        torch.manual_seed(1)
        z = torch.complex(torch.randn(31, 40), torch.randn(31, 40))
        x, _ = ComplexAWGN().normalize(z)
        self.assertAlmostEqual(x.abs().square().mean().item(), 1.0, places=5)

    def test_zero_power(self):
        y = ComplexAWGN()(torch.zeros(5, 40), 10.0)
        self.assertTrue(torch.isfinite(y).all())
