# cpeit

**cpeit** reconstructs two-dimensional conductivity fields from electrical impedance tomography (EIT) measurements. It provides 12 methods that accept the same voltage frame and return conductivity values with their sampling coordinates. A built-in simulation lets you try a reconstruction without downloading a dataset or model weights.

## Install

Use Python 3.10 or later. Install the wheel directly from [GitHub Releases](https://github.com/cquqx/EIT-comparison/releases/tag/v0.1.0).

```bash
python -m pip install https://github.com/cquqx/EIT-comparison/releases/download/v0.1.0/cpeit-0.1.0-py3-none-any.whl
```

You can also install the same release from the GitHub source archive without Git.

```bash
python -m pip install https://codeload.github.com/cquqx/EIT-comparison/zip/refs/tags/v0.1.0
```

The package uses NumPy, SciPy, Matplotlib and PyTorch. Neural methods run on CUDA when available and otherwise use the CPU. For a specific CUDA version, install the [matching PyTorch build](https://pytorch.org/get-started/locally/) first.

## Reconstruct one frame

The example simulates a low-conductivity circle and square on a fine mesh. The inverse solver uses a separate, coarser mesh. Only the voltage frame and its acquisition geometry enter the solver.

```python
import cpeit

frame, truth = cpeit.example()
result = cpeit.reconstruct(frame, method="NOSER")

xy = result["xy"]
sigma = result["conductivity"]
print(result["sampling"], xy.shape, sigma.shape)
# element (636, 2) (636,)
```

Use `cpeit.METHODS` to list all methods. The default is NOSER. Method names are case-insensitive and accept underscores in place of hyphens. Each implementation also exposes its own `reconstruct(frame)` function.

```python
from cpeit import greit

result = greit.reconstruct(frame)
```

## Run all 12 methods

Run the following command in the directory where you want to keep your inputs and results.

```bash
python -m cpeit
```

The installed `cpeit` command does the same thing. With no input files, the command runs the example and writes one compressed NumPy file per method under `results/example/`. Neural methods fit models during the run, so the full comparison takes longer than the single NOSER example.

| Order | Method | Sampling | Implementation |
| --- | --- | --- | --- |
| 01 | NOSER | Element | [noser.py](cpeit/noser.py) |
| 02 | DeepEIT | Node | [deepeit.py](cpeit/deepeit.py) |
| 03 | NASDIP | Node | [nasdip.py](cpeit/nasdip.py) |
| 04 | FFP | Node | [ffp.py](cpeit/ffp.py) |
| 05 | GLSL | Pixel | [glsl.py](cpeit/glsl.py) |
| 06 | GAT | Node | [gat.py](cpeit/gat.py) |
| 07 | MR-EIT | Element | [mr_eit.py](cpeit/mr_eit.py) |
| 08 | R-SIP | Pixel | [rsip.py](cpeit/rsip.py) |
| 09 | SULEIT | Pixel | [suleit](cpeit/suleit/) |
| 10 | GREIT | Pixel | [greit.py](cpeit/greit.py) |
| 11 | TV-PDIPM | Element | [tv_pdipm.py](cpeit/tv_pdipm.py) |
| 12 | IAS | Element | [ias.py](cpeit/ias.py) |

NASDIP screens candidate architectures against the spectrum of a NOSER reconstruction. The batch runner reuses the same frame's NOSER result. SULEIT selects 208 adjacent-drive measurements, trains on separately simulated voltages, selects a model by validation loss, and refines the prediction on a 64 × 64 grid.

## Use your own data

Load one frame directly from a NumPy archive.

```python
import cpeit

frame = cpeit.load_frame("inputs/case_1/simulation_input.npz")
result = cpeit.reconstruct(frame, method="GREIT")
```

For batch runs, place one archive in each `inputs/<case>/` directory. If a directory contains both formats, the loader prefers `simulation_input.npz`. Each voltage matrix has one row per current pattern and one column per measurement pattern.

| Quantity | `simulation_input.npz` | `data.npz` |
| --- | --- | --- |
| Physical and unit-disk coordinates | `fem_nodes_cm`, `nodes` | `nodes`, `unit` |
| Tank radius | `radius_cm` | `R` |
| Triangles, electrode edges, contact impedances | `triangles`, `electrode_edges`, `contacts` | `tri`, `el`, `z` |
| Drive and measurement patterns | `current_pattern`, `measurement_pattern` | `C`, `M` |
| Target and blank voltages | `observed_voltage_difference`, `background_voltage_difference` | `V`, `Vref` |
| Background conductivity and bounds | `background_sigma`, `floor`, `ceil` | `bg`, `floor`, `ceil` |

The full comparison assumes a centered disk with 16 equally spaced electrodes numbered clockwise from the top. Include adjacent electrode pairs in both pattern matrices. Use zero-based indices and counterclockwise triangle vertices. Absolute methods subtract the recorded blank and add the simulated background voltage on the inverse mesh. Difference methods use voltage changes or relative changes.

## Read the results

```python
import numpy as np

with np.load("results/example/01_NOSER.npz") as result:
    xy = result["xy"]                 # (N, 2) sample coordinates
    sigma = result["conductivity"]    # (N,) conductivity estimates
    sampling = result["sampling"].item()
```

Each result retains its native nodes, element centers or pixel centers. Mesh results also include `nodes` and `triangles`. Interpolate results onto common coordinates before comparing them point by point.

The runner exports the reference field as `00_Truth.npz` when available. For external cases, put `ground_truth_fine_5833.npz` or `truth.npz` next to the input archive. The reference field is kept separate from the reconstruction frame.

## Install from source

```bash
git clone https://github.com/cquqx/EIT-comparison.git
cd EIT-comparison
python -m pip install -e .
python run_all.py
```

The repository script reads `inputs/` and writes `results/` beside `run_all.py`.

## License

[MIT](LICENSE)
