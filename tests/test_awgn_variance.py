import unittest
import torch
from pcdet.models.channel_coding.attribute import ComplexAWGN


class NoiseTest(unittest.TestCase):
    def test_variance(self):
        torch.manual_seed(2)
        for snr in [0.0, 10.0, 20.0]:
            n = ComplexAWGN().inject(torch.zeros(100000, dtype=torch.complex64), snr)
            expected = 1 / (2 * 10 ** (snr / 10))
            for component in [n.real, n.imag]:
                self.assertLess(
                    abs(component.var(unbiased=False).item() / expected - 1), 0.025
                )
            self.assertLess(
                abs(n.abs().square().mean().item() / (2 * expected) - 1), 0.025
            )
