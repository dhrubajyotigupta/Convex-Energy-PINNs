# Thermal PINNs

This directory contains the Vanilla thermal PINN and the proposed Thermal Energy PINN for transient thermal modeling of a single laser scan over an SS316L substrate. Both models account for temperature-dependent thermal conductivity and specific heat capacity, moving laser heating, convection and radiation. The bottom surface is maintained at ambient temperature. Material properties and sensible enthalpy calculations are shared through `material.csv` and `thermal_material.py`.

## Physical problem

The computational domain is 40 x 8 x 4 mm, with a total simulation time of 12 s. A 500 W laser with an absorptivity of 0.4 and a radius of 1.5 mm travels along the substrate at 10 mm/s for the first 3 s. The remaining 9 s correspond to cooling. The ambient temperature is 298 K, material density is 7950 kg/m3, convection coefficient is 20 W/m2/K and emissivity is 0.3. The problem considers sensible heat transfer without latent heat or material deposition.

## PINN formulations

### Vanilla Thermal PINN

The Vanilla PINN predicts temperature as a continuous function of space and time by minimizing the strong-form governing equation, initial condition and boundary condition residuals. The selected network contains five hidden layers with 64 neurons per layer and 17025 trainable parameters. It is trained using Adam with an initial learning rate of 0.002 for a maximum of 100000 iterations. An independent physics monitor is used for learning rate scheduling, checkpoint selection and early stopping.

### Proposed Thermal Energy PINN

The proposed PINN advances the temperature field incrementally by minimizing a Ritz energy functional constructed using the Kirchhoff transformation. The network predicts temperature directly, while the temperature integrals in the energy functional are evaluated analytically. Spatial integration uses weighted Sobol quadrature, with separate Gauss-Legendre quadrature for laser work.

The selected network contains four hidden layers with 48 neurons per layer and 7297 trainable parameters. Training is performed over 210 time increments with 250 Adam iterations per increment and an initial learning rate of 0.002. Independent Ritz energy is used for checkpoint selection, while an independent strong-form residual controls learning rate scheduling.

## Training

Use the PINN environment described in the [main README](../README.md#environment-setup). Run all commands from the repository root.

```bash
bash Thermal_PINNs/Thermal_Vanilla/run.sh
bash Thermal_PINNs/Proposed_Thermal_Energy/run.sh
```

The scripts use the selected hyperparameters and seeds 101 (Vanilla) and 707 (Thermal Energy) by default. The default training device is `cuda:0`. Use `--seed` and `--device` to change the seed or device, including `--device cpu` for CPU training. Interrupted training can resume from saved checkpoints if the source files and training configuration remain unchanged.

To train all seven independent seeds (101, 202, 303, 404, 505, 606 and 707):

```bash
bash Thermal_PINNs/Thermal_Vanilla/run.sh --all
bash Thermal_PINNs/Proposed_Thermal_Energy/run.sh --all
```

Neither formulation requires FEM data or pretrained models for training.

## Verification

```bash
python Thermal_PINNs/Thermal_Vanilla/thermal_vanilla_verify.py
python Thermal_PINNs/Proposed_Thermal_Energy/thermal_energy_verify.py
```

These scripts reproduce the recorded monitoring quantities, evaluate independent physics residuals and generate volumetric temperature predictions. For the proposed PINN, all 210 checkpoints are checked, and the monitors are reproduced at nine representative increments. Use `--all` to replay the monitors at every increment. Residual diagnostics quantify satisfaction of the governing equations at sampled points, rather than accuracy against FEM.

## Visualization

```bash
python Thermal_PINNs/Thermal_Vanilla/thermal_vanilla_plot.py
python Thermal_PINNs/Proposed_Thermal_Energy/thermal_energy_plot.py
```

Both scripts generate thermal cycles at four probe locations, a longitudinal temperature section at 1.5 s and three-dimensional temperature snapshots at 0.5, 1.5, 2.5, 3.5 and 4.5 s. Figures are saved as 600 dpi PNG files. Verification and visualization use CPU by default, with optional GPU selection through `--device`.

## Saved models and results

Each implementation contains separate Python files for the network architecture, data generation, physics, training, verification and visualization. The selected Vanilla PINN is provided in `Thermal_Vanilla/best_model.pt`. The selected Thermal Energy PINN is provided in `Proposed_Thermal_Energy/best_run/`, including the initial neural state and all 210 time-increment checkpoints. Its `thermal_energy_loader.py` reconstructs the transient temperature field through linear temporal interpolation. The original Energy PINN training uses a near-ambient initialized network as the previous field at the first increment; the prediction loader returns the prescribed ambient temperature at time zero.

The `results/` directory of each implementation contains:

- `monitor_replay.csv`: recorded and recomputed monitoring quantities.
- `physics_residuals.csv`: independent physics residual diagnostics.
- `temperature_snapshots.csv`: temperature predictions on a uniform 0.25 mm grid at five times.
- `thermal_cycles.csv`: temperature histories at four probe locations.

Generated outputs are saved in `_local_runs/thermal_vanilla/` or `_local_runs/proposed_thermal_energy/`. The supplied models and results remain unchanged. Standalone verification and visualization require no external numerical data. See the [main README](../README.md) for manuscript reproduction and the full numerical data on Zenodo.
