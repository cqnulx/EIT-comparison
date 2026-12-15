"""Reconstruct 2D conductivity fields from electrode voltages."""

from importlib import import_module

__all__ = ["METHODS", "example", "load_frame", "reconstruct"]

_MODULES = {
    "NOSER": "noser",
    "DeepEIT": "deepeit",
    "NASDIP": "nasdip",
    "FFP": "ffp",
    "GLSL": "glsl",
    "GAT": "gat",
    "MR-EIT": "mr_eit",
    "R-SIP": "rsip",
    "SULEIT": "suleit",
    "GREIT": "greit",
    "TV-PDIPM": "tv_pdipm",
    "IAS": "ias",
}
METHODS = tuple(_MODULES)
_LOOKUP = {name.lower().replace("-", "_"): module for name, module in _MODULES.items()}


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
    module = _LOOKUP.get(name, name)
    if module not in _MODULES.values():
        raise ValueError(f"Unknown method {method!r}. Choose from {', '.join(METHODS)}.")
    return import_module(f".{module}", __name__).reconstruct(frame)
