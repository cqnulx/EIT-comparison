# Sources for the 13 methods added in cpeit 0.2

The links below pin the upstream files used for each implementation. The [method catalog](README.md#methods) links to every local solver, including the 12 carried forward from 0.1. Each solver follows the cpeit input convention and returns conductivity in the units of the supplied background.

## Regularization and classical inversion

The seven new methods use voltage differences and omit voltage pairs that touch a drive electrode. The forward operator is the cpeit complete electrode model (CEM). Conductivities are clipped to the bounds in the input frame.

| Method | Open implementation | cpeit adaptation |
| --- | --- | --- |
| BP | pyEIT [bp.py](https://github.com/eitcom/pyEIT/blob/106863ab123e7763e6cdad0d43b338672731121c/pyeit/eit/bp.py), [fem.py](https://github.com/eitcom/pyEIT/blob/106863ab123e7763e6cdad0d43b338672731121c/pyeit/eit/fem.py) | Form equipotential bands from CEM nodes and electrodes. Fit one nonnegative amplitude to the linearized voltage response. |
| Tikhonov | EIT Reconstruction Toolkit [tikhonov.py](https://github.com/abdgafartunde/eit-reconstruction-toolkit/blob/ed4c5c1ffb5db11c86011503479fde4898c80f3a/eitkit/inverse/classical/tikhonov.py) | Solve the zero-order problem in measurement space with damping relative to the largest squared singular value. |
| TSVD | pyEIT [svd.py](https://github.com/eitcom/pyEIT/blob/106863ab123e7763e6cdad0d43b338672731121c/pyeit/eit/svd.py) | Recover the left singular modes from the measurement Gram matrix and retain singular values above 2% of the maximum. |
| Gauss-Newton | pyEIT [jac.py](https://github.com/eitcom/pyEIT/blob/106863ab123e7763e6cdad0d43b338672731121c/pyeit/eit/jac.py) | Recompute the nonlinear CEM Jacobian at each step. Decrease damping and backtrack until the measured residual decreases. |
| Landweber | ODL [iterative.py](https://github.com/odlgroup/odl/blob/60bcd6b409d3280ce130abc52a0459d6f650a854/src/odl/solvers/iterative/iterative.py) | Use a fixed step of 1.5 divided by the squared operator norm and stop after 140 steps. |
| CGLS | ODL [iterative.py](https://github.com/odlgroup/odl/blob/60bcd6b409d3280ce130abc52a0459d6f650a854/src/odl/solvers/iterative/iterative.py) | Apply conjugate gradients to the normal equations with at most 15 iterations. |
| L1-FISTA | PyLops [sparsity.py](https://github.com/PyLops/pylops/blob/f1ec9813899f372d830200afd194da2b2d17d820/pylops/optimization/sparsity.py) | Apply accelerated soft thresholding to sensitivity-normalized columns for 120 iterations. |

Landweber, CGLS and FISTA are independent NumPy implementations of the standard mathematical recurrences. ODL and PyLops provide reference implementations. The package includes no source files from either project.

## Unsupervised neural fields

Both methods fit a coordinate network to the observed voltages on the inverse mesh. The loss combines the squared CEM residual, normalized by the voltage change, with a total variation penalty. Each run uses 250 Adam steps and retains the field with the lowest objective.

| Method | Open implementation | cpeit adaptation |
| --- | --- | --- |
| SIREN | vsitzmann/siren [modules.py](https://github.com/vsitzmann/siren/blob/4df34baee3f0f9c8f351630992c1fe1f69114b5f/modules.py) | Two sinusoidal layers with frequency-scaled initialization and a bounded conductivity output. |
| WIRE-real | vishwa91/wire [wire.py](https://github.com/vishwa91/wire/blob/bf95232e0f60434bcbd9b4398ef4c11490832526/modules/wire.py) | Use the real Gabor layer with independent projections for the cosine carrier and Gaussian envelope. |

These are EIT applications of general coordinate network architectures. The CEM, optimizer schedule and conductivity bounds are specific to cpeit.

## Supervised networks

Each network learns from the same deterministic set of 384 training and 64 validation phantoms for the supplied geometry. A phantom has one to three rotated ellipses or rectangles with positive or negative conductivity changes. A linearized CEM maps the relative contrast image to voltage changes. Channel scaling uses only the training fold. Additive Gaussian noise has a standard deviation of 0.01 in normalized units.

The training objective is mean squared error on pixels inside the tank. The model with the lowest validation error across 12 epochs predicts the target frame once. Each call trains from scratch. The release contains source code and generates the training pairs locally.

| Method | Open implementation | cpeit adaptation |
| --- | --- | --- |
| Tikhonov-UNet | eit_fenicsx [unet.py](https://github.com/alexdenker/eit_fenicsx/blob/bc88e81004d6fea8f4c13108e4d48970d32c98d3/src/networks/unet.py) | Decode a fixed Tikhonov projection with a three-level U-Net and compressed skip connections. |
| FC-UNet | eit_fenicsx [unet.py](https://github.com/alexdenker/eit_fenicsx/blob/bc88e81004d6fea8f4c13108e4d48970d32c98d3/src/networks/unet.py) | Initialize the dense voltage-to-image layer by regression on the training fold. Train the layer jointly with the U-Net. |
| Learned-Iterative | eit_fenicsx [learned_iterative_reconstruction.py](https://github.com/alexdenker/eit_fenicsx/blob/bc88e81004d6fea8f4c13108e4d48970d32c98d3/src/reconstructor/learned_iterative_reconstruction.py) | Unroll three steps with a fixed linearized CEM, a regularized residual update and a separate convolutional block at each step. |
| FNO | eit-transformer [fno.py](https://github.com/scaomath/eit-transformer/blob/7b2c5f386d4d385658161f12df3feb650581f7f5/libs/fno.py) | Use three spectral layers with two frequency bands on a projected image and its spatial coordinates. |

The 32 × 32 grids, training scenes, observation model and network sizes are cpeit choices. Results describe these configurations. Upstream papers and checkpoints use their own experimental protocols.

## Licenses

The [third-party notices](THIRD_PARTY_NOTICES.txt) accompany both the wheel and source distribution. pyEIT uses the [new BSD license](https://github.com/eitcom/pyEIT/blob/106863ab123e7763e6cdad0d43b338672731121c/LICENSE.txt). The EIT Reconstruction Toolkit, SIREN, WIRE, eit_fenicsx and eit-transformer use MIT licenses.
