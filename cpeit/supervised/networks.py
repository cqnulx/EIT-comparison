"""Compact networks adapted from eit_fenicsx and eit-transformer.

See SOURCES.md and THIRD_PARTY_NOTICES.txt for provenance and license terms.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _conv(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1),
        nn.GroupNorm(16, outputs),
        nn.LeakyReLU(0.2, inplace=True),
    )


class Up(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.skip = nn.Sequential(nn.Conv2d(outputs, 4, 1), nn.GroupNorm(1, 4), nn.LeakyReLU(0.2))
        self.merge = nn.Sequential(
            nn.GroupNorm(1, inputs + 4), _conv(inputs + 4, outputs), _conv(outputs, outputs)
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=True)
        return self.merge(torch.cat((x, self.skip(skip)), dim=1))


class UNet(nn.Module):
    """Three resolution levels and compressed skip connections."""

    def __init__(self):
        super().__init__()
        self.start = _conv(1, 16)
        self.down1 = nn.Sequential(_conv(16, 32, 2), _conv(32, 32))
        self.down2 = nn.Sequential(_conv(32, 32, 2), _conv(32, 32))
        self.up1 = Up(32, 32)
        self.up2 = Up(32, 16)
        self.output = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        first = self.start(x)
        second = self.down1(first)
        bottom = self.down2(second)
        return self.output(self.up2(self.up1(bottom, second), first))


class FCUNet(nn.Module):
    """Learn both the voltage-to-image map and the U-Net decoder."""

    def __init__(self, initial):
        super().__init__()
        self.lift = nn.Linear(initial.shape[1], initial.shape[0], bias=False)
        with torch.no_grad():
            self.lift.weight.copy_(initial)
        self.decoder = UNet()

    def forward(self, y):
        return self.decoder(self.lift(y).view(len(y), 1, 32, 32))


class LearnedIterative(nn.Module):
    """Unroll three image updates with a new voltage residual at each step."""

    def __init__(self, forward_matrix, inverse):
        super().__init__()
        self.register_buffer("matrix", forward_matrix)
        self.register_buffer("inverse", inverse)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(2, 16, 3, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(16, 16, 3, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(16, 1, 3, padding=1),
            )
            for _ in range(3)
        )

    def forward(self, y):
        x = y.new_zeros(len(y), 1, 32, 32)
        for block in self.blocks:
            residual = y - x.flatten(1) @ self.matrix.T
            update = (residual @ self.inverse.T).view_as(x)
            x = x + update + block(torch.cat((x, update), dim=1))
        return x


class FourierLayer(nn.Module):
    """Mix low frequencies on both sides of the first Fourier axis."""

    def __init__(self, width=12, modes=5):
        super().__init__()
        self.local = nn.Conv2d(width, width, 1)
        self.modes = modes
        self.weights = nn.Parameter(torch.randn(2, width, width, modes, modes, 2) / width)

    def forward(self, x):
        spectrum = torch.fft.rfft2(x, norm="ortho")
        out = torch.zeros_like(spectrum)
        m = self.modes
        for i, band in enumerate((slice(0, m), slice(-m, None))):
            w = torch.view_as_complex(self.weights[i])
            out[:, :, band, :m] = torch.einsum("bihw,iohw->bohw", spectrum[:, :, band, :m], w)
        global_part = torch.fft.irfft2(out, s=x.shape[-2:], norm="ortho")
        return F.silu(self.local(x) + global_part)


def fourier_model():
    return nn.Sequential(
        nn.Conv2d(3, 12, 1),
        FourierLayer(),
        FourierLayer(),
        FourierLayer(),
        nn.Conv2d(12, 24, 1),
        nn.SiLU(),
        nn.Conv2d(24, 1, 1),
    )
