# cpeit

**cpeit** reconstructs two-dimensional conductivity fields from electrical impedance tomography (EIT) measurements. Its [25 methods](#methods) share one voltage frame format and return conductivity values with their sampling coordinates. The built-in simulation runs without external data or pretrained weights.

## Install

Use Python 3.10 or later. Install the wheel directly from [GitHub Releases](https://github.com/cquqx/EIT-comparison/releases/tag/v0.2.0).

```bash
python -m pip install https://github.com/cquqx/EIT-comparison/releases/download/v0.2.0/cpeit-0.2.0-py3-none-any.whl
```

You can also install the same release from the GitHub source archive without Git.

```bash
python -m pip install https://codeload.github.com/cquqx/EIT-comparison/zip/refs/tags/v0.2.0
```

cpeit uses NumPy, SciPy, Matplotlib and PyTorch. All methods support CPU execution. Most neural networks use CUDA when available. SIREN and WIRE-real run alongside the sparse solver on the CPU. For a specific CUDA version, install the [matching PyTorch build](https://pytorch.org/get-started/locally/) first.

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

The default method is NOSER. Names are case-insensitive and accept underscores in place of hyphens. Use `cpeit.METHODS` for the ordered list and `cpeit.CATEGORIES` to select a group.

```python
for category, names in cpeit.CATEGORIES.items():
    print(category, len(names))

reconstruction = cpeit.reconstruct(frame, "Gauss-Newton")
```

## Run a comparison

Run these commands in the directory where you keep your inputs and results. Use `--list` to see the available methods without starting a reconstruction.

```bash
python -m cpeit --list
python -m cpeit --category regularization
python -m cpeit --category unsupervised
python -m cpeit --category supervised
```

To run all 25 methods with their defaults, use the installed `cpeit` command or run

```bash
python -m cpeit
```

With no input files, the runner writes one compressed NumPy file per method under `results/example/`. File numbers are fixed across runs, including when running a single category. Neural methods fit models during the run, so a full comparison takes longer than the single NOSER example.

## Methods

The groups reflect how each method uses training data. The [source guide](SOURCES.md) links to the upstream implementations for the 13 additions in 0.2 and describes the changes for this package.

### Regularization and classical inversion (11)

These methods solve the inverse problem without fitting a neural network. This group includes classical backprojection, explicit penalties and iterative regularization by early stopping.

| ID | Method | Sampling | Approach |
| --- | --- | --- | --- |
| 01 | [NOSER](cpeit/noser.py) | Element | Sensitivity-weighted one-step inversion |
| 05 | [GLSL](cpeit/glsl.py) | Pixel | Graph Laplacian and sparse contrast penalties |
| 11 | [TV-PDIPM](cpeit/tv_pdipm.py) | Element | Primal-dual interior point solver for total variation |
| 12 | [IAS](cpeit/ias.py) | Element | Iterative alternating sequential estimation |
| 13 | [BP](cpeit/regularization.py) | Node | Backprojection along equipotential bands |
| 14 | [Tikhonov](cpeit/regularization.py) | Element | Zero-order quadratic penalty |
| 15 | [TSVD](cpeit/regularization.py) | Element | Truncated singular value decomposition |
| 16 | [Gauss-Newton](cpeit/regularization.py) | Element | Nonlinear CEM updates with damping and backtracking |
| 17 | [Landweber](cpeit/regularization.py) | Element | Early-stopped gradient iteration |
| 18 | [CGLS](cpeit/regularization.py) | Element | Conjugate gradients for least squares |
| 19 | [L1-FISTA](cpeit/regularization.py) | Element | Accelerated soft thresholding for sparse contrast |

### Unsupervised (9)

These networks fit voltage measurements without reference conductivity images. NASDIP screens architectures with a NOSER reconstruction. SULEIT trains on simulated voltages with a voltage consistency loss and refines the target estimate.

| ID | Method | Sampling | Approach |
| --- | --- | --- | --- |
| 02 | [DeepEIT](cpeit/deepeit.py) | Node | Deep image prior with voltage fitting |
| 03 | [NASDIP](cpeit/nasdip.py) | Node | Architecture search using a NOSER spectrum |
| 04 | [FFP](cpeit/ffp.py) | Node | Fourier feature prior with total variation |
| 06 | [GAT](cpeit/gat.py) | Node | Graph attention on the inverse mesh |
| 07 | [MR-EIT](cpeit/mr_eit.py) | Element | Multiresolution mesh feature fusion |
| 08 | [R-SIP](cpeit/rsip.py) | Pixel | Shallow image prior with total variation |
| 09 | [SULEIT](cpeit/suleit/) | Pixel | Voltage-only training and per-frame refinement |
| 20 | [SIREN](cpeit/implicit.py) | Node | Sinusoidal coordinate network |
| 21 | [WIRE-real](cpeit/implicit.py) | Node | Real Gabor coordinate network |

### Supervised (5)

GREIT learns a linear map from simulated responses to desired images. The four neural methods each train on 384 synthetic voltage–image pairs and select a model on 64 held-out pairs. The linearized simulator uses the input geometry. The target image is kept separate.

| ID | Method | Sampling | Approach |
| --- | --- | --- | --- |
| 10 | [GREIT](cpeit/greit.py) | Pixel | Linear reconstruction matrix calibrated on simulated targets |
| 22 | [Tikhonov-UNet](cpeit/supervised/) | Pixel | U-Net postprocessing of a Tikhonov image |
| 23 | [FC-UNet](cpeit/supervised/) | Pixel | Trainable voltage-to-image layer and U-Net |
| 24 | [Learned-Iterative](cpeit/supervised/) | Pixel | Three learned steps with voltage residual updates |
| 25 | [FNO](cpeit/supervised/) | Pixel | Fourier neural operator on projected images and coordinates |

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

cpeit is released under the [MIT license](LICENSE). See the [third-party notices](THIRD_PARTY_NOTICES.txt) for the upstream license terms.
