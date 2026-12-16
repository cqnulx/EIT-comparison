"""Linearized EIT with spatially correlated or sparse geometric priors."""

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from .common import pixels
from .glsl import pixel_model
from .regularization import measurement_mask


def _reconstruct(frame, estimator):
    mask = measurement_mask(frame)
    J, grid, bg, _ = pixel_model(frame, mask, 32, int(len(frame["nodes"]) <= 4000))
    data = (frame["V"] - frame["Vref"]).ravel()[mask]
    positions = grid["centres"] / frame["R"]
    distances = cdist(positions, positions, "sqeuclidean")
    change = estimator(J, data, distances)
    return pixels(grid, np.clip(bg + change, frame["floor"], frame["ceil"]))


def _gaussian(J, data, distances):
    covariance = np.exp(-distances / (2 * 0.15**2))
    cross = covariance @ J.T
    gram = J @ cross
    gram.flat[:: len(gram) + 1] += 0.005 * gram.trace() / len(gram)
    return cross @ solve(gram, data, assume_a="pos")


def gaussian_map(frame):
    """Maximum a posteriori estimate under a squared-exponential field prior."""
    return _reconstruct(frame, _gaussian)


def _pursuit(J, data, distances):
    # Each atom describes a single inclusion at one of three spatial scales.
    dictionary = np.hstack([distances < r**2 for r in (0.10, 0.18, 0.28)])
    response = J @ dictionary
    norm = np.linalg.norm(response, axis=0)
    atoms = np.divide(response, norm, out=np.zeros_like(response), where=norm > 0)
    residual = data.copy()
    selected = []
    image = np.zeros(J.shape[1])
    for _ in range(8):
        scores = np.abs(atoms.T @ residual)
        scores[selected] = 0
        index = np.argmax(scores)
        if scores[index] <= 1e-10 * np.linalg.norm(data):
            break
        selected.append(index)
        basis = response[:, selected]
        coefficients = np.linalg.lstsq(basis, data, rcond=1e-6)[0]
        residual = data - basis @ coefficients
        image = dictionary[:, selected] @ coefficients
        if np.linalg.norm(residual) < 0.05 * np.linalg.norm(data):
            break
    return image


def omp(frame):
    """Greedily select inclusion locations and refit their contrasts jointly."""
    return _reconstruct(frame, _pursuit)
