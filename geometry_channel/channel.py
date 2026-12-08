import numpy as np
from .gpcc import GPCC
from .ldpc_bpsk import LDPCBPSK


class GeometryChannel:
    """Fixed transmission; fail explicitly if decoded geometry loses alignment."""

    def __init__(self, tmc3, n=20, d_v=2, d_c=5, seed=0):
        self.codec = GPCC(tmc3)
        self.protection = LDPCBPSK(n, d_v, d_c, seed)
        self.last_stats = {}
        self.last_payload = None

    def __call__(self, coords, true_snr):
        raw = np.asarray(coords, dtype=np.int32)
        stream = self.codec.encode(raw)
        bits = np.unpackbits(np.frombuffer(stream, dtype=np.uint8))
        recovered, stats = self.protection.roundtrip(bits, true_snr)
        decoded = self.codec.decode(np.packbits(recovered).tobytes())
        lookup = {tuple(row): row for row in decoded.tolist()}
        if len(decoded) != len(raw) or set(map(tuple, raw.tolist())) != set(lookup):
            raise RuntimeError(
                "Geometry voxel support changed; attribute alignment is undefined"
            )
        self.last_stats = dict(stats, gpcc_bytes=len(stream))
        self.last_payload = {
            "geometry_gpcc.bin": stream,
            "geometry_ldpc.bin": self.protection.last_codeword_bytes,
        }
        # q2 is the primary key, then q1, then q0: same radix order as sender.
        return decoded[np.lexsort((decoded[:, 0], decoded[:, 1], decoded[:, 2]))]
