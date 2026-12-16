"""Voltage-only coordinate networks using SIREN and real WIRE layers."""

import math

import numpy as np
import torch
from torch import nn

from .nodal import NodalProblem


class Sine(nn.Module):
    def __init__(self, features, width, first=False):
        super().__init__()
        self.linear = nn.Linear(features, width)
        self.omega = 15 if first else 30
        radius = 1 / features if first else math.sqrt(6 / features) / self.omega
        nn.init.uniform_(self.linear.weight, -radius, radius)

    def forward(self, x):
        return torch.sin(self.omega * self.linear(x))


class RealGabor(nn.Module):
    def __init__(self, features, width, first=False):
        super().__init__()
        self.frequency = nn.Linear(features, width)
        self.envelope = nn.Linear(features, width)
        self.omega = 12 if first else 5

    def forward(self, x):
        carrier = torch.cos(self.omega * self.frequency(x))
        return carrier * torch.exp(-(3 * self.envelope(x)).square())


def _fit(frame, layer):
    # The sparse forward and adjoint solves use SciPy on the CPU.
    problem = NodalProblem(frame, torch.device("cpu"))
    bg, low, high = frame["bg"], frame["floor"], frame["ceil"]
    delta = np.linalg.norm(frame["V"] - frame["Vref"])
    if delta == 0:
        return problem.result(torch.full_like(problem.coords[:, 0], bg))
    if not low < bg < high:
        raise ValueError("The background must lie inside the conductivity bounds")

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2026)
        net = nn.Sequential(layer(2, 48, first=True), layer(48, 48), nn.Linear(48, 1)).double()
        nn.init.normal_(net[-1].weight, std=0.002)
        nn.init.constant_(net[-1].bias, math.log((bg - low) / (high - bg)))
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001 if layer is Sine else 0.004)
    best_loss = math.inf
    for _ in range(250):
        optimizer.zero_grad(set_to_none=True)
        sigma = low + (high - low) * torch.sigmoid(net(problem.coords).flatten())
        error = problem.residual(sigma) / delta
        loss = error.square().sum() + 0.002 * problem.tv(sigma) / (frame["R"] * bg)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite coordinate network loss")
        if loss.item() < best_loss:
            best_loss = loss.item()
            best = sigma.detach()
        loss.backward()
        optimizer.step()
    return problem.result(best)


def siren(frame):
    """Fit sinusoidal hidden layers to one measured voltage frame."""
    return _fit(frame, Sine)


def wire_real(frame):
    """Fit real Gabor wavelet layers to one measured voltage frame."""
    return _fit(frame, RealGabor)
