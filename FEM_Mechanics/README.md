# Mechanical FEM

The mechanical finite element model is implemented in FEniCSx and provides reference displacement and stress fields for evaluating the mechanical PINNs.

The model considers the thermo-elastoplastic response of a 40 x 8 x 4 mm SS316L substrate subjected to the temperature history obtained from FEM7. Quadratic tetrahedral elements and incremental J2 plasticity with temperature-dependent material properties and nonlinear isotropic hardening are employed. The substrate is clamped during heating and cooling, followed by gradual release of the clamp reactions at 298 K.

## Installation

Create the shared FEM environment using

```bash
conda env create -f ../environment_fem.yml
conda activate convex-energy-fem
```

## Running the simulations

The FEM7 temperature history must be available in `../_local_runs/thermal_fem/FEM7/`.

Check the solver using a small test:

```bash
bash run_fem.sh smoke
```

The configurations P2_80_I1, P2_80_I1_FULL, P2_120_I1 and P2_120_I2 correspond to the symmetry and convergence studies presented in the manuscript.

To reproduce the primary mechanical reference solution, run

```bash
bash run_fem.sh P2_80_I1_FULL
```

An interrupted simulation can be resumed using

```bash
bash run_fem.sh P2_80_I1_FULL --resume
```

**Note:** The reference simulation uses 115,200 quadratic tetrahedral elements and 495,075 displacement degrees of freedom and requires substantial computational time, memory and disk space. Run the smoke test before attempting the reference simulation.

Results are saved in `../_local_runs/mechanical_fem/`. Custom simulation parameters can be specified directly through `mechanical_fem.py`.

## Numerical verification

```bash
python mechanical_verification.py --material
python mechanical_verification.py --free-expansion
python mechanical_verification.py --smoke-campaign
python mechanical_verification.py --fem7-pilot
```

## Supplementary analysis

Generate the simulation statistics and detailed symmetry comparison results from the saved FEM solutions:

```bash
python mechanical_verification.py --summary
python mechanical_verification.py --symmetry
```

The supplementary results are available in [postprocessing](postprocessing/).

## Visualization

Generate symmetry comparison and computational time plots directly from the available CSV files:

```bash
python mechanical_plotting.py --no-snapshots
```

Visualize transient displacement, released deformation and residual stress:

```bash
python mechanical_plotting.py --base ../_local_runs/mechanical_fem
```

Figures are saved as 600 dpi PNG files.

## Data and reproducibility

The complete mechanical FEM solutions will be available through Zenodo. The repository implementation reproduces the original symmetry comparison and released warpage statistics to numerical precision. The manuscript results notebook reproduces the reported convergence analysis, figures and tables using the saved reference solutions.