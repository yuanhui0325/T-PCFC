"""LDPC bits C_G -> BPSK signal X_G -> AWGN Y_G -> decoded bits B_G."""
import numpy as np


class LDPCBPSK:
    def __init__(self, n=20, d_v=2, d_c=5, seed=0):
        from pyldpc import make_ldpc

        self.H, self.G = make_ldpc(n, d_v, d_c, systematic=True, sparse=True, seed=seed)
        self.n, self.k = self.G.shape
        self.rng = np.random.RandomState(seed)
        self.last_codeword_bytes = None

    def roundtrip(self, geometry_bitstream, true_snr):
        from pyldpc import decode, get_message, utils

        bits = np.asarray(geometry_bitstream, dtype=np.int64)
        if bits.ndim != 1 or not len(bits) or not np.isin(bits, [0, 1]).all():
            raise ValueError("geometry_bitstream must contain binary information bits")
        pad = (-len(bits)) % self.k
        messages = np.pad(bits, (0, pad)).reshape(-1, self.k)
        gamma = 10.0 ** (float(true_snr) / 10.0)
        # Match paper Eq. (10): real BPSK component variance 1/(2 gamma).
        std = (2.0 * gamma) ** -0.5
        results, codewords = [], []
        for message in messages:
            modulated_bits = utils.binaryproduct(self.G, message)
            codewords.append(np.asarray(modulated_bits, dtype=np.uint8))
            modulated_signal = 1.0 - 2.0 * modulated_bits
            received_signal = modulated_signal + self.rng.randn(self.n) * std
            # pyldpc expects variance 10^(-snr/10); convert to the actual variance.
            decoded_codeword = decode(
                self.H, received_signal, 10.0 * np.log10(2.0 * gamma), maxiter=100
            )
            results.append(get_message(self.G, decoded_codeword))
        received = np.concatenate(results)[: len(bits)].astype(np.uint8)
        self.last_codeword_bytes = np.packbits(np.concatenate(codewords)).tobytes()
        return received, {
            "information_bits": len(bits),
            "padding_bits": pad,
            "protected_bits": len(messages) * self.n,
            "bpsk_real_symbols": len(messages) * self.n,
        }
