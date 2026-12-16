"""Supervised voltage maps, graph and attention models, and D-bar postprocessing."""

import torch
from torch import nn
from torch.nn import functional as F


class ResMLP(nn.Module):
    """Dense residual voltage-to-image regressor."""

    def __init__(self, channels, width=192):
        super().__init__()
        self.lift = nn.Linear(channels, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
            for _ in range(4)
        )
        self.readout = nn.Linear(width, 32**2)

    def forward(self, voltage):
        h = self.lift(voltage)
        for block in self.blocks:
            h = h + block(h)
        return self.readout(h).reshape(-1, 1, 32, 32)


class PODDeepONet(nn.Module):
    """Project learned voltage coefficients onto empirical spatial modes."""

    def __init__(self, channels, basis, mean):
        super().__init__()
        self.register_buffer("basis", torch.as_tensor(basis, dtype=torch.float32))
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.branch = nn.Sequential(
            nn.Linear(channels, 192),
            nn.GELU(),
            nn.Linear(192, 128),
            nn.GELU(),
            nn.Linear(128, len(basis)),
        )

    def forward(self, voltage):
        image = self.mean + self.branch(voltage) @ self.basis
        return image.reshape(-1, 1, 32, 32)


class GIN(nn.Module):
    """Graph isomorphism network on the four-neighbor interior pixel graph."""

    def __init__(self, inside):
        super().__init__()
        self.register_buffer("mask", torch.as_tensor(inside).reshape(1, 1, 32, 32))
        self.lift = nn.Conv2d(3, 16, 1)
        self.epsilon = nn.Parameter(torch.zeros(4))
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv2d(16, 32, 1), nn.ReLU(), nn.Conv2d(32, 16, 1)) for _ in range(4)
        )
        self.readout = nn.Sequential(nn.Conv2d(16, 16, 1), nn.ReLU(), nn.Conv2d(16, 1, 1))

    def forward(self, features):
        h = self.lift(features) * self.mask
        for eps, block in zip(self.epsilon, self.blocks):
            padded = F.pad(h, (1, 1, 1, 1))
            neighbors = (
                padded[:, :, :-2, 1:-1]
                + padded[:, :, 2:, 1:-1]
                + padded[:, :, 1:-1, :-2]
                + padded[:, :, 1:-1, 2:]
            )
            h = block((1 + eps) * h + neighbors) * self.mask
        return self.readout(h) * self.mask


def _stage(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, 1),
        nn.GroupNorm(4, outputs),
        nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.GroupNorm(4, outputs),
        nn.SiLU(),
    )


class SpatialAttention(nn.Module):
    """Single-head dot-product attention on two spatial feature maps."""

    def __init__(self, query_channels, context_channels):
        super().__init__()
        self.query = nn.Conv2d(query_channels, 8, 1)
        self.key = nn.Conv2d(context_channels, 8, 1)
        self.value = nn.Conv2d(context_channels, query_channels, 1)

    def forward(self, x, context):
        query = self.query(x).flatten(2)
        key = self.key(context).flatten(2)
        value = self.value(context).flatten(2)
        weights = torch.softmax(key.transpose(1, 2) @ query / 8**0.5, dim=1)
        return (value @ weights).reshape_as(x)


class CrossScale(nn.Module):
    """Fine-scale queries attend to coarse feature keys and values."""

    def __init__(self, coarse, fine):
        super().__init__()
        self.attention = SpatialAttention(fine, coarse)
        self.merge = _stage(2 * fine, fine)

    def forward(self, skip, coarse):
        update = self.attention(skip, coarse)
        return self.merge(torch.cat([skip, update], 1))


class UTransformer(nn.Module):
    """Attention at the bottleneck and across the two coarsest skip connections."""

    def __init__(self):
        super().__init__()
        self.start = _stage(3, 8)
        self.down1 = _stage(8, 16, 2)
        self.down2 = _stage(16, 32, 2)
        self.down3 = _stage(32, 64, 2)
        self.attention = SpatialAttention(64, 64)
        self.up2 = CrossScale(64, 32)
        self.up1 = CrossScale(32, 16)
        self.output = nn.Sequential(_stage(24, 8), nn.Conv2d(8, 1, 1))

    def forward(self, x):
        high = self.start(x)
        middle = self.down1(high)
        low = self.down2(middle)
        coarse = self.down3(low)
        state = coarse + self.attention(coarse, coarse)
        state = self.up1(middle, self.up2(low, state))
        state = F.interpolate(state, scale_factor=2, mode="bilinear", align_corners=False)
        return self.output(torch.cat((high, state), dim=1))


class ResidualDBar(nn.Module):
    """Refine a D-bar contrast estimate with a two-resolution residual U-Net."""

    def __init__(self):
        super().__init__()
        self.fine = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 16, 3, padding=1), nn.GELU()
        )
        self.coarse = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        )
        self.correction = nn.Sequential(
            nn.Conv2d(48, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 3, padding=1)
        )

    def forward(self, x):
        fine = self.fine(x)
        return x + self.correction(torch.cat([fine, self.coarse(fine)], dim=1))
