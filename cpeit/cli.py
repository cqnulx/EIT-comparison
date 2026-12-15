"""Run the twelve methods on an input directory or the built-in example."""

import os
from pathlib import Path
from time import perf_counter

from . import METHODS, reconstruct


def save(path, result):
    import numpy as np

    xy, sigma = result["xy"], result["conductivity"]
    if xy.shape != (len(sigma), 2) or sigma.ndim != 1 or len(sigma) == 0:
        raise ValueError(f"Invalid field dimensions for {path.name}")
    if not np.isfinite(xy).all() or not np.isfinite(sigma).all():
        raise FloatingPointError(f"Non-finite reconstruction in {path.name}")
    np.savez_compressed(path, **result)


def main(directory=None):
    """Use the caller's working directory for the installed command."""
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")

    from .inputs import cases
    from .nasdip import reconstruct_from_noser

    root = Path.cwd() if directory is None else Path(directory)
    for case, frame, truth in cases(root / "inputs"):
        folder = root / "results" / case
        folder.mkdir(parents=True, exist_ok=True)
        if truth is not None:
            save(folder / "00_Truth.npz", truth)
        reference = None
        for index, name in enumerate(METHODS, 1):
            print(f"[{case}] {index}/{len(METHODS)} {name}", flush=True)
            start = perf_counter()
            if name == "NASDIP" and reference is not None:
                result = reconstruct_from_noser(frame, reference)
            else:
                result = reconstruct(frame, method=name)
            if name == "NOSER":
                reference = result
            save(folder / f"{index:02d}_{name}.npz", result)
            print(f'  {len(result["xy"])} samples, {perf_counter()-start:.1f} s', flush=True)
        print(f"Saved to {folder}", flush=True)
