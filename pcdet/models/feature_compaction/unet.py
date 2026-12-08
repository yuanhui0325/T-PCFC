# Derived from VirConv / OpenPCDet; see docs/THIRD_PARTY.md.
import torch
from torch import nn
import MinkowskiEngine as ME


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, device):
        super(ConvBlock, self).__init__()
        self.block = nn.Sequential(
            ME.MinkowskiConvolution(
                in_channels, out_channels, kernel_size=3, stride=1, dimension=3
            ).to(device),
            ME.MinkowskiBatchNorm(out_channels).to(device),
            ME.MinkowskiReLU().to(device),
            ME.MinkowskiConvolution(
                out_channels, out_channels, kernel_size=3, stride=1, dimension=3
            ).to(device),
            ME.MinkowskiBatchNorm(out_channels).to(device),
            ME.MinkowskiReLU().to(device),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, channel_of_input, channels, device):
        super(Encoder, self).__init__()
        self.device = device
        self.layers = nn.ModuleList()
        self.layers.append(ConvBlock(channel_of_input, 16, device))
        self.layers.append(
            ME.MinkowskiConvolution(16, 16, kernel_size=2, stride=2, dimension=3).to(
                device
            )
        )
        self.layers.append(ConvBlock(16, 32, device))
        self.layers.append(
            ME.MinkowskiConvolution(32, 32, kernel_size=2, stride=2, dimension=3).to(
                device
            )
        )
        self.layers.append(ConvBlock(32, 64, device))
        self.layers.append(
            ME.MinkowskiConvolution(64, 64, kernel_size=2, stride=2, dimension=3).to(
                device
            )
        )
        self.layers.append(ConvBlock(64, 128, device))

    def forward(self, x):
        features = []
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        return features


class Decoder(nn.Module):
    def __init__(self, encoder_channels, device):
        super(Decoder, self).__init__()
        self.device = device
        self.layers = nn.ModuleList()
        self.layers.append(
            ME.MinkowskiConvolutionTranspose(
                128, 64, kernel_size=2, stride=2, dimension=3
            ).to(device)
        )
        self.layers.append(ConvBlock(128, 64, device))
        self.layers.append(
            ME.MinkowskiConvolutionTranspose(
                64, 32, kernel_size=2, stride=2, dimension=3
            ).to(device)
        )
        self.layers.append(ConvBlock(64, 32, device))
        self.layers.append(
            ME.MinkowskiConvolutionTranspose(
                32, 16, kernel_size=2, stride=2, dimension=3
            ).to(device)
        )
        self.layers.append(ConvBlock(32, 16, device))

    def forward(self, x, encoder_features):
        x = self.layers[0](x)
        x = ME.cat(x, encoder_features[-2])
        x = self.layers[1](x)
        x = self.layers[2](x)
        x = ME.cat(x, encoder_features[-4])
        x = self.layers[3](x)
        x = self.layers[4](x)
        x = ME.cat(x, encoder_features[-6])
        x = self.layers[5](x)
        return x


class LogitsClipping(nn.Module):
    def __init__(self, clip_value=10):
        super().__init__()
        self.clip_value = clip_value

    def forward(self, x):
        clipped_features = torch.clamp(x.F, -self.clip_value, self.clip_value)
        return ME.SparseTensor(
            features=clipped_features,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager,
        )


class UNet3D(nn.Module):
    def __init__(
        self, in_channels, out_channels, features=[16, 32, 64, 128], device="cpu"
    ):
        super(UNet3D, self).__init__()
        self.device = device
        self.encoder = Encoder(in_channels, [in_channels] + features, device)
        self.decoder = Decoder(features, device)
        self.final_conv = nn.Sequential(
            ME.MinkowskiConvolution(16, 1, kernel_size=1, stride=1, dimension=3),
            LogitsClipping(clip_value=10),
        )

    def forward(self, x):
        encoder_features = self.encoder(x)
        x = encoder_features[-1]
        x = self.decoder(x, encoder_features[:-1])
        x = self.final_conv(x)
        return x
