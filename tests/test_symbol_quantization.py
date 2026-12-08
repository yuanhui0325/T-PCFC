import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from pcdet.models.channel_coding.attribute import (
    ComplexAWGN,
    Int8SymbolQuantizer,
    channel_encoder,
    channel_decoder,
)
from pcdet.utils.transmission_volume import TransmissionWriter


class SymbolQuantizationTest(unittest.TestCase):
    def test_truncation_and_saturation(self):
        quantizer = Int8SymbolQuantizer().eval()
        x = torch.tensor([[-20.0, -0.39, 0.39, 20.0]])
        reconstructed = quantizer(x)
        expected = torch.tensor([[-128, -3, 3, 127]], dtype=torch.int8)
        self.assertTrue(torch.equal(quantizer.last_symbols, expected))
        self.assertTrue(torch.equal(reconstructed, expected.float() / 10))

    def test_training_keeps_floating_point_gradients(self):
        encoder, channel, decoder = channel_encoder(), ComplexAWGN(), channel_decoder()
        x = torch.randn(5, 8, requires_grad=True)
        decoded = decoder(channel(encoder(x, 10), 10), 10)
        decoded.square().mean().backward()
        self.assertGreater(x.grad.abs().sum().item(), 0)
        self.assertIsNone(channel.symbol_quantizer.last_symbols)

    def test_evaluation_uses_quantized_values_before_noise(self):
        channel = ComplexAWGN().eval()
        # Values in the same truncation bins must produce identical channel inputs.
        first = torch.full((3, 40), 0.31)
        second = torch.full((3, 40), 0.39)
        torch.manual_seed(4)
        y1 = channel(first, 5)
        torch.manual_seed(4)
        y2 = channel(second, 5)
        self.assertTrue(torch.equal(y1, y2))
        self.assertEqual(y1.shape, first.shape)
        self.assertEqual(channel.symbol_quantizer.last_symbols.dtype, torch.int8)

    def test_training_clears_evaluation_cache(self):
        quantizer = Int8SymbolQuantizer().eval()
        quantizer(torch.ones(3, 40))
        x = torch.randn(3, 40, requires_grad=True)
        self.assertIs(quantizer.train()(x), x)
        self.assertIsNone(quantizer.last_symbols)

    def test_invalid_symbols_are_rejected(self):
        with self.assertRaises(ValueError):
            Int8SymbolQuantizer().eval()(torch.tensor([[float("nan")]]))

    def test_export_uses_exact_symbols_and_measured_file_bytes(self):
        with tempfile.TemporaryDirectory() as root:
            writer = TransmissionWriter(root)
            f3 = SimpleNamespace(
                indices=torch.tensor([[0, 1, 1, 1]], dtype=torch.int32),
                features=torch.ones(1, 64),
            )
            f4 = SimpleNamespace(
                indices=torch.tensor([[0, 0, 0, 0]], dtype=torch.int32),
                features=torch.ones(1, 64),
            )
            geometry = SimpleNamespace(
                last_payload={
                    "geometry_gpcc.bin": b"source",
                    "geometry_ldpc.bin": b"123",
                },
                last_stats={"protected_bits": 20},
            )
            symbols = torch.full((3, 40), -3, dtype=torch.int8)
            writer.write("000001", f3, f4, symbols, geometry)
            path = Path(root) / "000001"
            saved = np.load(path / "attributes_int8.npy", allow_pickle=False)
            self.assertTrue(np.array_equal(saved, symbols.numpy()))
            self.assertEqual(saved.dtype, np.int8)
            result = writer.summarize()
            denominator = (path / "attributes_int8.npy").stat().st_size + 3
            self.assertEqual(result["coded_bytes"], denominator)
            self.assertEqual(writer.frames[0]["attribute_complex_channel_uses"], 80)
            self.assertEqual(
                result["compression_ratio"], result["uncompressed_bytes"] / denominator
            )

    def test_ideal_geometry_does_not_report_full_transmission_cr(self):
        with tempfile.TemporaryDirectory() as root:
            writer = TransmissionWriter(root)
            feature = SimpleNamespace(
                indices=torch.zeros(1, 4, dtype=torch.int32),
                features=torch.ones(1, 64),
            )
            writer.write(
                "000001", feature, feature, torch.ones(1, 40, dtype=torch.int8), None
            )
            self.assertIsNone(writer.summarize()["compression_ratio"])
