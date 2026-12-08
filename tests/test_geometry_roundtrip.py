import os
import shutil
import unittest
import numpy as np


class GeometryTest(unittest.TestCase):
    def test_ldpc_bpsk_roundtrip(self):
        try:
            from geometry_channel.ldpc_bpsk import LDPCBPSK

            channel = LDPCBPSK()
        except ImportError as e:
            self.skipTest("pyldpc dependency: " + str(e))
        bits = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0], dtype=np.uint8)
        recovered, stats = channel.roundtrip(bits, 60.0)
        np.testing.assert_array_equal(recovered, bits)
        self.assertGreaterEqual(stats["protected_bits"], len(bits))

    def test_gpcc_geometry_roundtrip(self):
        executable = os.environ.get("TMC3", "tmc3")
        if not shutil.which(executable):
            self.skipTest("tmc3 executable not installed or TMC3 unset")
        try:
            from geometry_channel.channel import GeometryChannel

            channel = GeometryChannel(executable)
        except ImportError as e:
            self.skipTest("pyldpc dependency: " + str(e))
        coords = np.array([[4, 1, 2], [0, 0, 0], [1, 3, 1]], dtype=np.int32)
        order = np.lexsort((coords[:, 0], coords[:, 1], coords[:, 2]))
        np.testing.assert_array_equal(channel(coords, 60.0), coords[order])
