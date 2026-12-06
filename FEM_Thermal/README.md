# Thermal FEM

The thermal finite element model is implemented in FEniCSx and provides reference temperature fields for the thermal PINNs and subsequent mechanical analysis. The model considers a moving Gaussian laser heat source over a 40 x 8 x 4 mm SS316L substrate with temperature-dependent material properties. Linear tetrahedral elements and backward Euler time integration are used with a sensible enthalpy formulation.

Use the FEM environment described in the [main README](../README.md#environment-setup). Run the following commands from `FEM_Thermal/`.

## Running the simulations

Check the solver using a small test:

```bash
bash run_fem.sh smoke
```

The configurations FEM1 to FEM7 and FEM2_Q8 correspond to the convergence study presented in the manuscript. To reproduce the reference solution, run:

```bash
bash run_fem.sh FEM7
```

FEM7 uses approximately 7.4 million tetrahedral elements and requires substantial computational time, memory and disk space. Run the smoke test or a coarser configuration (FEM1) first.

Results are saved in `../_local_runs/thermal_fem/`. Custom simulation parameters can be specified through `thermal_fem.py`.

## Convergence analysis

```bash
python thermal_verification.py \
    --base ../_local_runs/thermal_fem \
    --out ../_local_runs/thermal_verification
```

The convergence results are available in [postprocessing](postprocessing/).

## Visualization

Generate convergence plots from the supplied CSV files:

```bash
python thermal_plotting.py --no-snapshots
```

Visualize the reference temperature field from the saved FEM solution:

```bash
python thermal_plotting.py --base ../_local_runs/thermal_fem
```

Figures are saved as 600 dpi PNG files.

## Data

The complete temperature histories and numerical convergence records are included in `FEM_Thermal.zip` on Zenodo. See the [main README](../README.md) for data access and manuscript reproduction.
