"""Run the full EIT comparison without command-line arguments."""
import os
from pathlib import Path
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from eit import (
    noser,
    deepeit,
    nasdip,
    ffp,
    glsl,
    gat,
    mr_eit,
    rsip,
    suleit,
    greit,
    tv_pdipm,
    ias,
)
from eit.inputs import cases

METHODS = {
    "NOSER": noser,
    "DeepEIT": deepeit,
    "NASDIP": nasdip,
    "FFP": ffp,
    "GLSL": glsl,
    "GAT": gat,
    "MR-EIT": mr_eit,
    "R-SIP": rsip,
    "SULEIT": suleit,
    "GREIT": greit,
    "TV-PDIPM": tv_pdipm,
    "IAS": ias,
}


def save(path, result):
    xy, sigma = result["xy"], result["conductivity"]
    if xy.shape != (len(sigma), 2) or sigma.ndim != 1 or len(sigma) == 0:
        raise ValueError(f"Invalid field dimensions for {path.name}")
    if not np.isfinite(xy).all() or not np.isfinite(sigma).all():
        raise FloatingPointError(f"Non-finite reconstruction in {path.name}")
    np.savez_compressed(path, **result)


def main():
    for case, frame, truth in cases():
        folder = Path(__file__).resolve().parent / "results" / case
        folder.mkdir(parents=True, exist_ok=True)
        if truth is not None:
            save(folder / "00_Truth.npz", truth)
        reference = None
        for index, (name, module) in enumerate(METHODS.items(), 1):
            print(f"[{case}] {index}/{len(METHODS)} {name}", flush=True)
            start = perf_counter()
            if module is nasdip and reference is not None:
                result = nasdip.reconstruct_from_noser(frame, reference)
            else:
                result = module.reconstruct(frame)
            if module is noser:
                reference = result
            save(folder / f"{index:02d}_{name}.npz", result)
            print(f'  {len(result["xy"])} samples, {perf_counter()-start:.1f} s', flush=True)
        print(f"Saved to {folder}", flush=True)


if __name__ == "__main__":
    main()
