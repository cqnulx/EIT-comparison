"""Reconstruct 2D conductivity fields from electrode voltages."""

from importlib import import_module
from types import MappingProxyType

__all__ = ["CATEGORIES", "METHODS", "example", "load_frame", "reconstruct"]

# Insertion order defines persistent output numbers, independent of category.
_METHODS = {
    "NOSER": ("regularization", "noser.reconstruct"),
    "DeepEIT": ("unsupervised", "deepeit.reconstruct"),
    "NASDIP": ("unsupervised", "nasdip.reconstruct"),
    "FFP": ("unsupervised", "ffp.reconstruct"),
    "GLSL": ("regularization", "glsl.reconstruct"),
    "GAT": ("unsupervised", "gat.reconstruct"),
    "MR-EIT": ("unsupervised", "mr_eit.reconstruct"),
    "R-SIP": ("unsupervised", "rsip.reconstruct"),
    "SULEIT": ("unsupervised", "suleit.reconstruct"),
    "GREIT": ("supervised", "greit.reconstruct"),
    "TV-PDIPM": ("regularization", "tv_pdipm.reconstruct"),
    "IAS": ("regularization", "ias.reconstruct"),
    "BP": ("regularization", "regularization.bp"),
    "Tikhonov": ("regularization", "regularization.tikhonov"),
    "TSVD": ("regularization", "regularization.tsvd"),
    "Gauss-Newton": ("regularization", "regularization.gauss_newton"),
    "Landweber": ("regularization", "regularization.landweber"),
    "CGLS": ("regularization", "regularization.cgls"),
    "L1-FISTA": ("regularization", "regularization.l1_fista"),
    "SIREN": ("unsupervised", "implicit.siren"),
    "WIRE-real": ("unsupervised", "implicit.wire_real"),
    "Tikhonov-UNet": ("supervised", "supervised.tikhonov_unet"),
    "FC-UNet": ("supervised", "supervised.fc_unet"),
    "Learned-Iterative": ("supervised", "supervised.learned_iterative"),
    "FNO": ("supervised", "supervised.fno"),
    "D-bar": ("regularization", "dbar.reconstruct"),
    "Gaussian-MAP": ("regularization", "spatial.gaussian_map"),
    "OMP": ("regularization", "spatial.omp"),
    "GaborNet": ("unsupervised", "implicit.gabor_net"),
    "KAN": ("unsupervised", "implicit.kan"),
    "ResMLP": ("supervised", "supervised.resmlp"),
    "POD-DeepONet": ("supervised", "supervised.pod_deeponet"),
    "GIN": ("supervised", "supervised.gin"),
    "U-Transformer": ("supervised", "supervised.u_transformer"),
    "Deep-D-bar": ("supervised", "supervised.deep_dbar"),
}
METHODS = tuple(_METHODS)
CATEGORIES = MappingProxyType(
    {
        group: tuple(name for name, (category, _) in _METHODS.items() if category == group)
        for group in ("regularization", "unsupervised", "supervised")
    }
)
_LOOKUP = {name.lower().replace("-", "_"): path for name, (_, path) in _METHODS.items()}
_LOOKUP["rsip"] = _LOOKUP["r_sip"]


def example():
    """Return a simulated voltage frame and its reference conductivity field."""
    from .inputs import example as simulate

    return simulate()


def load_frame(file):
    """Read a simulation_input.npz or data.npz file as a reconstruction frame."""
    from .inputs import load_frame as read

    return read(file)


def reconstruct(frame, method="NOSER"):
    """Reconstruct one frame. Return xy, conductivity, sampling and any mesh arrays.

    Method names are case-insensitive. Hyphens and underscores are interchangeable.
    """
    name = method.strip().lower().replace("-", "_")
    if name not in _LOOKUP:
        raise ValueError(f"Unknown method {method!r}. Choose from {', '.join(METHODS)}.")
    module, function = _LOOKUP[name].rsplit(".", 1)
    return getattr(import_module(f".{module}", __name__), function)(frame)
