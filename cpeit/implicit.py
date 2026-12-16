"""Voltage-only coordinate networks for per-frame EIT."""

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


class GaborFilters(nn.Module):
    """Multiply learned features by spatially localized coordinate filters."""

    def __init__(self, width=48):
        super().__init__()
        self.centres = nn.Parameter(torch.empty(3, width, 2).uniform_(-1, 1))
        self.log_precision = nn.Parameter(torch.ones(3, width))
        self.waves = nn.ModuleList(nn.Linear(2, width) for _ in range(3))
        self.mix = nn.ModuleList(nn.Linear(width, width) for _ in range(2))

    def _filter(self, x, i):
        d2 = (x[:, None, :] - self.centres[i]).square().sum(-1)
        window = torch.exp(-0.5 * self.log_precision[i].exp() * d2)
        return window * torch.sin(8 * self.waves[i](x))

    def forward(self, x):
        h = self._filter(x, 0)
        for i, linear in enumerate(self.mix, start=1):
            h = linear(h) * self._filter(x, i)
        return h


class SplineLayer(nn.Module):
    """Add a learnable spline and a SiLU term on each edge of a KAN."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.base = nn.Linear(inputs, outputs)
        self.spline = nn.Linear(inputs * 11, outputs, bias=False)
        self.register_buffer("knots", torch.arange(-7, 8) / 4)

    def forward(self, x):
        t = self.knots
        values = x.unsqueeze(-1)
        basis = ((values >= t[:-1]) & (values < t[1:])).to(x.dtype)
        for order in range(1, 4):
            left = (values - t[: -order - 1]) * basis[..., :-1]
            right = (t[order + 1 :] - values) * basis[..., 1:]
            basis = (left + right) * (4 / order)
        return self.base(torch.nn.functional.silu(x)) + self.spline(basis.flatten(1))


def _network(layer):
    if layer is GaborFilters:
        return nn.Sequential(GaborFilters(), nn.Linear(48, 1))
    if layer is SplineLayer:
        return nn.Sequential(SplineLayer(2, 16), nn.Tanh(), SplineLayer(16, 16), nn.Linear(16, 1))
    return nn.Sequential(layer(2, 48, first=True), layer(48, 48), nn.Linear(48, 1))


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
        net = _network(layer).double()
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


def gabor_net(frame):
    """Fit a multiplicative filter network to electrode voltages."""
    return _fit(frame, GaborFilters)


def kan(frame):
    """Fit a coordinate network with cubic B-spline edge functions."""
    return _fit(frame, SplineLayer)
