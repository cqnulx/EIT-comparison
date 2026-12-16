"""Classical difference EIT solvers. See SOURCES.md for the upstream algorithms."""

import numpy as np
from scipy.linalg import eigh, solve

from .common import CEM, field, reading_mask


def measurement_mask(frame):
    mask = reading_mask(frame["C"], frame["M"], "nodrive")
    if not mask.any():
        raise ValueError("Expected measurements away from the drive electrodes")
    return mask


def _problem(frame):
    cem = CEM(frame["nodes"], frame["tri"], frame["el"], frame["z"], frame["C"], frame["M"])
    mask = measurement_mask(frame)
    data = (frame["V"] - frame["Vref"]).ravel()[mask]
    sigma = np.full(len(cem.tri), float(frame["bg"]))
    return cem, mask, data, sigma


def _result(frame, change):
    sigma = np.clip(frame["bg"] + change, frame["floor"], frame["ceil"])
    return field(frame["nodes"], frame["tri"], sigma)


def _norm_squared(A):
    gram = A @ A.T
    last = len(gram) - 1
    value = eigh(gram, eigvals_only=True, subset_by_index=[last, last])[0]
    if value <= 0:
        raise ValueError("Zero sensitivity for this measurement protocol")
    return value


def ridge(A, b, damping):
    """Solve in measurement space. b can contain several right-hand sides."""
    gram = A @ A.T
    gram.flat[:: len(gram) + 1] += damping
    return A.T @ solve(gram, b, assume_a="pos")


def bp(frame):
    """Equipotential-band backprojection with a fitted conductivity scale."""
    cem, mask, data, sigma = _problem(frame)
    M = frame["M"]
    if not (np.all((abs(M) > 1e-12).sum(axis=1) == 2) and np.allclose(M.sum(1), 0)):
        raise ValueError("BP requires bipolar voltage measurements")
    _, solution, blank = cem.solve(sigma)
    reduced = solution[cem.n :]
    potentials = np.vstack((reduced.sum(0), -reduced))
    drive, pair = np.nonzero(mask.reshape(blank.shape))
    left = potentials[M.argmax(1)[pair], drive]
    right = potentials[M.argmin(1)[pair], drive]
    u = solution[: cem.n, drive]
    bands = (u > np.minimum(left, right)) & (u <= np.maximum(left, right))
    raw = bands @ (-np.sign(blank.ravel()[mask]) * data)
    _, J = cem.jacobian(sigma)
    response = J[mask] @ raw[cem.tri].mean(1)
    power = response @ response
    gain = max(0.0, (response @ data) / power) if power > 0 else 0.0
    return _result(frame, raw * gain)


def _linear(frame, solver):
    cem, mask, data, sigma = _problem(frame)
    _, J = cem.jacobian(sigma)
    return _result(frame, solver(J[mask], data))


def tikhonov(frame):
    """Zero-order Tikhonov with a relative spectral damping factor."""
    return _linear(frame, lambda A, b: ridge(A, b, 1e-3 * _norm_squared(A)))


def tsvd(frame):
    """Truncate singular values below 2% of the largest singular value."""

    def solve_truncated(A, b):
        values, U = eigh(A @ A.T)
        keep = values > max(0.0, 0.02**2 * values[-1])
        modes = U[:, keep]
        return A.T @ (modes @ ((modes.T @ b) / values[keep]))

    return _linear(frame, solve_truncated)


def gauss_newton(frame):
    """Damped nonlinear inversion with backtracking and conductivity bounds."""
    cem, mask, data, sigma = _problem(frame)
    target = cem.predict(sigma).ravel()[mask] + data
    for step in range(6):
        prediction, J = cem.jacobian(sigma)
        residual = target - prediction.ravel()[mask]
        if np.linalg.norm(residual) <= 1e-4 * np.linalg.norm(data):
            break
        A = J[mask]
        damping = max(1e-5, 0.002 * 0.3**step) * _norm_squared(A)
        update = ridge(A, residual, damping)
        for fraction in (1.0, 0.5, 0.25, 0.125):
            candidate = np.clip(sigma + fraction * update, frame["floor"], frame["ceil"])
            error = target - cem.predict(candidate).ravel()[mask]
            if error @ error < residual @ residual:
                sigma = candidate
                break
        else:
            break
    return field(cem.nodes, cem.tri, sigma)


def landweber(frame):
    """Early-stopped Landweber iteration in the linearized voltage model."""

    def iterate(A, b):
        x = np.zeros(A.shape[1])
        step = 1.5 / _norm_squared(A)
        for _ in range(140):
            x += step * (A.T @ (b - A @ x))
        return x

    return _linear(frame, iterate)


def cgls(frame):
    """Conjugate gradients for least squares with early stopping."""

    def iterate(A, b):
        x = np.zeros(A.shape[1])
        residual = b.copy()
        direction = A.T @ residual
        power = direction @ direction
        threshold = 1e-14 * power
        for _ in range(15):
            if power <= threshold:
                break
            image = A @ direction
            alpha = power / (image @ image)
            x += alpha * direction
            residual -= alpha * image
            gradient = A.T @ residual
            new_power = gradient @ gradient
            direction = gradient + (new_power / power) * direction
            power = new_power
        return x

    return _linear(frame, iterate)


def l1_fista(frame):
    """Sparse contrast reconstruction in sensitivity-normalized coordinates."""

    def iterate(A, b):
        norms = np.linalg.norm(A, axis=0)
        weights = np.maximum(norms, max(1e-30, 1e-4 * norms.max()))
        B = A / weights
        step = 1 / _norm_squared(B)
        threshold = 0.01 * np.max(np.abs(B.T @ b)) * step
        x = y = np.zeros(B.shape[1])
        t = 1.0
        for _ in range(120):
            z = y + step * (B.T @ (b - B @ y))
            new = np.sign(z) * np.maximum(np.abs(z) - threshold, 0)
            t_next = (1 + np.sqrt(1 + 4 * t**2)) / 2
            y = new + ((t - 1) / t_next) * (new - x)
            x, t = new, t_next
        return x / weights

    return _linear(frame, iterate)
