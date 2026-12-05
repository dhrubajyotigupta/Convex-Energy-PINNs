# Mechanical PINNs and MCR refinement

The mechanical models predict deformation and stress in a laser-heated SS316L substrate (40 x 8 x 4 mm) using the temperature history from the Thermal Energy PINN. Both PINNs use temperature-dependent J2 plasticity with isotropic hardening. The bottom surface is clamped during heating and cooling (0-12 s), followed by ambient closure at 298 K and gradual release of the clamp reaction. No FEM solution data enter training.

## Methods

- `Mechanics_Vanilla/`: Strong-form PINN with displacement and stress outputs. The network has five hidden layers of width 32. Optimization uses FP32, while plastic history and its spatial gradients are updated in FP64.
- `Mechanics_Energy/`: Energy PINN with displacement outputs and an incremental elastoplastic potential. The network has five hidden layers of width 48. Stress is obtained from the J2 constitutive law.
- `Proposed_MCR_Refinement/`: Refines the released Energy PINN using a quadratic B-spline displacement correction (48 x 20 x 18 spline intervals). An elastic predictor is followed by elastoplastic correction without retraining the network.

The shared modules `mechanical_material.py`, `j2_torch.py` and `thermal_loader.py` handle material properties, constitutive updates and temperature evaluation. They reuse the material tables in `FEM_Mechanics/material/` and the saved Thermal Energy PINN. Both mechanical PINNs use the same time grid in `Mechanics_Energy/best_run/time_grid_s.npy` and advance through 380 heating and cooling increments, one ambient closure increment and 20 release increments.

## Requirements

Python, PyTorch, NumPy, SciPy and Matplotlib are required. MCR also requires PETSc, petsc4py and threadpoolctl. A CUDA-capable GPU is recommended for training and history replay.

Run the following commands from the repository root.

## Training and refinement

```bash
bash Mechanics_PINNs/Mechanics_Vanilla/run.sh --seed 6 --device cuda:0
bash Mechanics_PINNs/Mechanics_Energy/run.sh --seed 4 --device cuda:0
bash Mechanics_PINNs/Proposed_MCR_Refinement/run.sh --device cuda:0
```

The PINN launchers support `--all` to train seeds 0-6 and `--resume` to continue an interrupted run. MCR uses the saved Energy PINN by default. Use `--help` to see the available options. The training settings are defined in the corresponding scripts.

The following checks can be run without training or refinement:

```bash
bash Mechanics_PINNs/Mechanics_Vanilla/run.sh --device cpu --preflight-only
bash Mechanics_PINNs/Proposed_MCR_Refinement/run.sh --self-test
```

## Verification

```bash
python -B Mechanics_PINNs/Mechanics_Vanilla/mechanics_vanilla_verify.py --device cuda:0
python -B Mechanics_PINNs/Mechanics_Energy/mechanics_energy_verify.py --device cuda:0
python -B Mechanics_PINNs/Proposed_MCR_Refinement/mcr_verify.py --device cuda:0
```

These scripts reproduce the physics diagnostics in each method's `results/physics_verification.csv` using the saved solutions. They check history reconstruction, constitutive response, boundary constraints and equilibrium diagnostics, as applicable to each method. No retraining or FEM solution files are required.

## Visualization

```bash
python -B Mechanics_PINNs/Mechanics_Vanilla/mechanics_vanilla_plot.py --device cpu
python -B Mechanics_PINNs/Mechanics_Energy/mechanics_energy_plot.py
python -B Mechanics_PINNs/Proposed_MCR_Refinement/mcr_plot.py
```

The plots include training or refinement diagnostics, displacement histories and displacement fields. All figures are saved as 600 dpi PNG files. Training, refinement, verification and plotting outputs are written to the repository-level `_local_runs/` directory.

## Saved solutions and data

Each method includes its selected solution in `best_run/` and a standalone verification CSV in `results/`. The selected seeds are 6 for Vanilla and 4 for Energy, chosen using physics-based ranking. The MCR coefficients correspond to the selected Energy run.

The saved PINN checkpoints support prediction and chronological history replay, but are not complete training restart archives. Stress and plastic history at arbitrary points require replay of the preceding increments.

The accompanying Zenodo archive will provide the full seven-seed results, restart checkpoints, hyperparameter searches and detailed numerical fields for the manuscript results notebook. The standalone verification and plotting scripts do not require these additional data.
