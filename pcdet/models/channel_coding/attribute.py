# Derived from VirConv / OpenPCDet; see docs/THIRD_PARTY.md.
"""SNR-adaptive attribute codec with floating training and int8 evaluation."""
import torch
from torch import nn


def snr_rows(snr, x):
    s = torch.as_tensor(snr, dtype=x.dtype, device=x.device).reshape(-1, 1)
    if s.numel() != 1:
        raise ValueError("Pass one SNR per scene; scenes are transmitted separately")
    return s.expand(x.shape[0], 1)


class channel_encoder(nn.Module):
    """Eq. (11)-(13): the second residual block consumes modulation output."""

    def __init__(self, C_channel=8, upratio=5):
        super().__init__()
        d = C_channel * upratio
        self.residual_block1 = nn.Sequential(
            nn.Linear(C_channel, d // 2),
            nn.LeakyReLU(0.2),
            nn.Linear(d // 2, d),
            nn.LeakyReLU(0.2),
        )
        self.raw_residual = nn.Linear(C_channel, d)
        self.factor_block1 = nn.Sequential(
            nn.Linear(d + 1, d), nn.LeakyReLU(0.2), nn.Linear(d, d), nn.Sigmoid()
        )
        self.addition_block1 = nn.Sequential(
            nn.Linear(d + 1, d), nn.LeakyReLU(0.2), nn.Linear(d, d)
        )
        self.residual_block2 = nn.Sequential(
            nn.Linear(d, d), nn.LeakyReLU(0.2), nn.Linear(d, d), nn.LeakyReLU(0.2)
        )

    def forward(self, x, estimated_snr):
        h = self.raw_residual(x) + self.residual_block1(x)
        condition = torch.cat([h, snr_rows(estimated_snr, h)], -1)
        h = h * self.factor_block1(condition) + self.addition_block1(condition)
        return h + self.residual_block2(h)


class channel_decoder(nn.Module):
    """Eq. (14)-(16); both reduction branches use modulation output."""

    def __init__(self, C_channel=40, upratio=5):
        super().__init__()
        target = C_channel // upratio
        self.residual_block1 = nn.Sequential(
            nn.Linear(C_channel, C_channel),
            nn.LeakyReLU(0.2),
            nn.Linear(C_channel, C_channel),
            nn.LeakyReLU(0.2),
        )
        self.factor_block1 = nn.Sequential(
            nn.Linear(C_channel + 1, C_channel),
            nn.LeakyReLU(0.2),
            nn.Linear(C_channel, C_channel),
            nn.Sigmoid(),
        )
        self.addition_block1 = nn.Sequential(
            nn.Linear(C_channel + 1, C_channel),
            nn.LeakyReLU(0.2),
            nn.Linear(C_channel, C_channel),
        )
        self.reduce_block = nn.Sequential(
            nn.Linear(C_channel, C_channel // 2),
            nn.LeakyReLU(0.2),
            nn.Linear(C_channel // 2, target),
            nn.LeakyReLU(0.2),
        )
        self.raw_residual = nn.Linear(C_channel, target)

    def forward(self, x, estimated_snr):
        h = x + self.residual_block1(x)
        condition = torch.cat([h, snr_rows(estimated_snr, h)], -1)
        h = h * self.factor_block1(condition) + self.addition_block1(condition)
        return self.reduce_block(h) + self.raw_residual(h)


class Int8SymbolQuantizer(nn.Module):
    """Training identity; evaluation truncates at step 0.1 and saturates to int8.

    The saved integer components and the dequantized channel input represent
    the same symbols. Quantization precedes complex power normalization.
    """

    def __init__(self):
        super().__init__()
        self.last_symbols = None

    def forward(self, encoded):
        self.last_symbols = None
        if self.training:
            return encoded
        if not torch.isfinite(encoded).all():
            raise ValueError("Encoded attribute symbols must be finite")
        symbols = torch.trunc(encoded * 10.0).clamp(-128, 127).to(torch.int8)
        self.last_symbols = symbols.detach()
        return symbols.to(encoded.dtype) / 10.0


class ComplexAWGN(nn.Module):
    """Global complex power normalization per scene and amplitude restoration.

    SNR = normalized signal power / total complex noise power (not Eb/N0).
    The clamp only guards the degenerate near-zero-power case.
    """

    def __init__(self, eps=1e-8):
        super().__init__()
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.eps = eps
        self.symbol_quantizer = Int8SymbolQuantizer()

    def normalize(self, z):
        power = z.abs().square().mean()
        scale = power.clamp_min(self.eps).sqrt()
        return z / scale, scale

    def inject(self, x, true_snr):
        s = torch.as_tensor(true_snr, dtype=x.real.dtype, device=x.device)
        if s.numel() != 1 or not torch.isfinite(s).all():
            raise ValueError("true_snr must be one finite dB value per scene")
        gamma = torch.pow(x.real.new_tensor(10.0), s.reshape(()) / 10.0)
        std = (2.0 * gamma).rsqrt()
        noise = torch.complex(torch.randn_like(x.real), torch.randn_like(x.real)) * std
        return x + noise

    def forward(self, encoded, true_snr):
        if encoded.ndim != 2 or encoded.shape[0] == 0:
            raise ValueError("encoded attributes must be a nonempty [N,C] tensor")
        encoded = self.symbol_quantizer(encoded)
        n = encoded.shape[0]
        padded = torch.cat([encoded, encoded[-1:]], 0) if n % 2 else encoded
        real, imag = padded.chunk(2, dim=0)
        z = torch.complex(real, imag)
        x, scale = self.normalize(z)
        y = self.inject(x, true_snr) * scale
        return torch.cat([y.real, y.imag], 0)[:n]
