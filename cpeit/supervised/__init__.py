"""Supervised EIT reconstruction on synthetic pairs for the given acquisition."""

import numpy as np
import torch

from ..common import pixels
from ..dbar import DBar
from .operators import GIN, PODDeepONet, ResMLP, ResidualDBar, UTransformer
from ..glsl import pixel_model
from ..regularization import measurement_mask, ridge, _norm_squared
from .networks import FCUNet, LearnedIterative, UNet, fourier_model

N_TRAIN = 384
N_VALID = 64


def _phantoms(grid, bg, low, high, rng):
    """Sample relative conductivity contrasts independently of the input voltages."""
    x, y = (grid["centres"] - (grid["hi"] + grid["lo"]) / 2).T
    radius = max(grid["hi"] - grid["lo"]) / 2
    x, y = x / radius, y / radius
    labels = np.zeros((N_TRAIN + N_VALID, len(x)))
    for image in labels:
        for _ in range(rng.integers(1, 4)):
            a, b = rng.uniform(0.10, 0.33, 2)
            r = np.sqrt(rng.uniform()) * (1 - max(a, b))
            angle, rotation = rng.uniform(0, 2 * np.pi, 2)
            dx, dy = x - r * np.cos(angle), y - r * np.sin(angle)
            u = (dx * np.cos(rotation) - dy * np.sin(rotation)) / a
            v = (dy * np.cos(rotation) + dx * np.sin(rotation)) / b
            if rng.uniform() < 0.5:
                inside = u**2 + v**2 < 1
            else:
                inside = np.maximum(np.abs(u), np.abs(v)) < 1
            sign = rng.choice([-1, 1])
            image[inside] = sign * rng.uniform(0.15, 0.95)
    return np.clip(labels, low / bg - 1, high / bg - 1)


def _pairs(frame, mask):
    """Build the training and validation sets without using the target frame."""
    rng = np.random.default_rng(2026)
    J, grid, bg, _ = pixel_model(frame, mask, 32, int(len(frame["nodes"]) <= 4000))
    labels = _phantoms(grid, bg, frame["floor"], frame["ceil"], rng)
    # Normalize channels by the training set alone, before pixel inversion.
    A = bg * J
    voltage = labels @ A.T
    scale = np.sqrt(np.mean(voltage[:N_TRAIN] ** 2, axis=0))
    if scale.max() == 0:
        raise ValueError("Zero voltage response for the simulated training scenes")
    scale = np.maximum(scale, scale.max() * 1e-4)
    voltage = voltage / scale + rng.normal(0, 0.01, voltage.shape)
    forward = np.zeros((len(scale), 32**2))
    forward[:, grid["inside"]] = A / scale[:, None]
    return grid, bg, scale, forward, voltage, labels


def _pod_basis(grid, labels):
    """Compute a spatial basis exclusively from the training conductivity images."""
    train = labels[:N_TRAIN]
    mean = np.zeros(32**2)
    mean[grid["inside"]] = train.mean(0)
    _, _, modes = np.linalg.svd(train - train.mean(0), full_matrices=False)
    basis = np.zeros((48, 32**2))
    basis[:, grid["inside"]] = modes[:48]
    return basis, mean


def _dbar_transform(frame, mask, grid, scale):
    solver = DBar(frame, mask, grid["centres"])

    def scatter(y):
        images = np.zeros((len(y), 32**2))
        images[:, grid["inside"]] = solver.images(y * scale)
        return images.reshape(-1, 1, 32, 32)

    return scatter


def _model(method, grid, forward, voltage, labels):
    """Return the network and the transform applied to both train and test voltages."""
    if method == "resmlp":
        return ResMLP(voltage.shape[1]), lambda y: y
    if method == "pod_deeponet":
        return PODDeepONet(voltage.shape[1], *_pod_basis(grid, labels)), lambda y: y
    if method == "fc_unet":
        # Fit the initial voltage-to-image layer using only the training fold.
        X = voltage[:N_TRAIN]
        initial = np.zeros((32**2, X.shape[1]))
        initial[grid["inside"]] = ridge(X, labels[:N_TRAIN], 0.1 * len(X)).T
        return FCUNet(torch.from_numpy(initial).float()), lambda y: y

    damping = 0.002 * _norm_squared(forward)
    inverse = ridge(forward, np.eye(len(forward)), damping)
    if method == "learned_iterative":
        model = LearnedIterative(
            torch.from_numpy(forward).float(), torch.from_numpy(inverse).float()
        )
        return model, lambda y: y

    def project(y):
        return (y @ inverse.T).reshape(-1, 1, 32, 32)

    if method == "tikhonov_unet":
        return UNet(), project

    if method == "u_transformer":

        def with_gradients(y):
            image = project(y)
            return np.concatenate([image, *np.gradient(image, axis=(2, 3))], axis=1)

        return UTransformer(), with_gradients

    if method not in ("fno", "gin"):
        raise ValueError(f"Unknown supervised network {method!r}")

    def features(y):
        coords = np.stack([grid["X"], grid["Y"]])
        coords = (coords - coords.mean(axis=(1, 2), keepdims=True)) / (
            max(grid["hi"] - grid["lo"]) / 2
        )
        return np.concatenate(
            (project(y), np.broadcast_to(coords, (len(y), *coords.shape))), axis=1
        )

    if method == "gin":
        return GIN(grid["inside"]), features
    return fourier_model(), features


def _train(model, inputs, targets, inside):
    """Select the lowest validation MSE over a fixed training schedule."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    best_score = np.inf
    generator = torch.Generator().manual_seed(2026)
    for _ in range(12):
        model.train()
        for batch in torch.randperm(N_TRAIN, generator=generator).split(32):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs[batch]).flatten(1)[:, inside]
            loss = (prediction - targets[batch]).square().mean()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(inputs[N_TRAIN:]).flatten(1)[:, inside]
            score = (pred - targets[N_TRAIN:]).square().mean().item()
        if not np.isfinite(score):
            raise FloatingPointError("Non-finite supervised validation error")
        if score < best_score:
            best_score = score
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best)


def _reconstruct(frame, method):
    mask = measurement_mask(frame)
    grid, bg, scale, forward, voltage, labels = _pairs(frame, mask)
    observed = (frame["V"] - frame["Vref"]).ravel()[mask]
    if not np.any(observed):
        return pixels(grid, np.full(len(grid["centres"]), bg))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2026)
        if method == "deep_dbar":
            model, transform = ResidualDBar(), _dbar_transform(frame, mask, grid, scale)
        else:
            model, transform = _model(method, grid, forward, voltage, labels)
    model.to(device)
    inside = torch.as_tensor(grid["inside"], device=device)
    inputs = torch.as_tensor(transform(voltage), dtype=torch.float32, device=device)
    targets = torch.as_tensor(labels, dtype=torch.float32, device=device)
    _train(model, inputs, targets, inside)
    model.eval()
    with torch.inference_mode():
        test_input = transform((observed / scale)[None])
        target = torch.as_tensor(test_input, dtype=torch.float32, device=device)
        change = model(target).flatten()[inside].cpu().numpy()
    sigma = np.clip(bg * (1.0 + change), frame["floor"], frame["ceil"])
    return pixels(grid, sigma)


def tikhonov_unet(frame):
    """Postprocess a regularized pixel reconstruction."""
    return _reconstruct(frame, "tikhonov_unet")


def fc_unet(frame):
    """Map voltage channels directly to a trainable spatial representation."""
    return _reconstruct(frame, "fc_unet")


def learned_iterative(frame):
    """Alternate linearized data consistency and learned image corrections."""
    return _reconstruct(frame, "learned_iterative")


def fno(frame):
    """Predict contrast with a Fourier neural operator on a projected image and coordinates."""
    return _reconstruct(frame, "fno")


def resmlp(frame):
    """Residual MLP from voltage channels to pixels."""
    return _reconstruct(frame, "resmlp")


def pod_deeponet(frame):
    """Voltage branch and an image basis learned by proper orthogonal decomposition."""
    return _reconstruct(frame, "pod_deeponet")


def gin(frame):
    """Graph isomorphism network on neighboring tank pixels."""
    return _reconstruct(frame, "gin")


def u_transformer(frame):
    """Multiscale attention with image gradients and skip connections."""
    return _reconstruct(frame, "u_transformer")


def deep_dbar(frame):
    """Residual U-Net correction of D-bar reconstructions."""
    return _reconstruct(frame, "deep_dbar")
