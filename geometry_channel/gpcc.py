"""Lossless geometry G-PCC adapter. The external tmc3 is never bundled."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np


class GPCC:
    def __init__(self, executable):
        found = shutil.which(str(executable))
        if found is None:
            raise FileNotFoundError(
                "tmc3 not found; install G-PCC v23.0 and set --tmc3"
            )
        self.executable = found

    def run(self, args):
        result = subprocess.run(
            [self.executable] + args, capture_output=True, text=True
        )
        if result.returncode:
            raise RuntimeError(
                "G-PCC failed: " + result.stderr[-2000:] + result.stdout[-2000:]
            )

    def encode(self, coords):
        coords = np.asarray(coords, dtype=np.int32)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ply = root / "input.ply"
            stream = root / "geometry.bin"
            header = (
                "ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
                % len(coords)
            )
            ply.write_text(
                header + "\n".join("%d %d %d" % tuple(p) for p in coords) + "\n"
            )
            self.run(
                [
                    "--mode=0",
                    "--positionQuantizationScale=1",
                    "--trisoupNodeSizeLog2=0",
                    "--uncompressedDataPath=" + str(ply),
                    "--compressedStreamPath=" + str(stream),
                ]
            )
            return stream.read_bytes()

    def decode(self, stream):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bits = root / "geometry.bin"
            ply = root / "decoded.ply"
            bits.write_bytes(stream)
            self.run(
                [
                    "--mode=1",
                    "--compressedStreamPath=" + str(bits),
                    "--reconstructedDataPath=" + str(ply),
                    "--outputBinaryPly=0",
                ]
            )
            lines = ply.read_text().splitlines()
            end = lines.index("end_header")
            rows = [
                list(map(lambda x: int(float(x)), line.split()[:3]))
                for line in lines[end + 1 :]
                if line.strip()
            ]
            return np.asarray(rows, dtype=np.int32).reshape(-1, 3)
