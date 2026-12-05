# Thermal PINNs

This directory contains the Vanilla thermal PINN and the proposed Thermal Energy PINN for transient thermal modeling of a single laser scan over an SS316L substrate.

Both models account for temperature-dependent thermal conductivity and specific heat capacity, moving laser heating, convection and radiation. The bottom surface is maintained at ambient temperature. Material properties and sensible enthalpy calculations are shared through `material.csv` and `thermal_material.py`.

## Physical problem

The computational domain is 40 x 8 x 4 mm, with a total simulation time of 12 s. A 500 W laser with an absorptivity of 0.4 and a radius of 1.5 mm travels along the substrate at 10 mm/s for the first 3 s. The remaining 9 s correspond to cooling.

The ambient temperature is 298 K, material density is 7950 kg/m3, convection coefficient is 20 W/m2/K and emissivity is 0.3. The problem considers sensible heat transfer without latent heat or material deposition.

## PINN formulations

### Vanilla Thermal PINN

The Vanilla PINN predicts temperature as a continuous function of space and time by minimizing the strong-form governing equation, initial condition and boundary condition residuals.

The selected network contains five hidden layers with 64 neurons per layer and 17025 trainable parameters. It is trained using Adam with an initial learning rate of 0.002 for a maximum of 100000 iterations.

An independent physics monitor is used for learning rate scheduling, checkpoint selection and early stopping.

### Proposed Thermal Energy PINN

The proposed PINN advances the temperature field incrementally by minimizing a Ritz energy functional constructed using the Kirchhoff transformation. The network predicts temperature directly, while the temperature integrals in the energy functional are evaluated analytically.

Spatial integration uses weighted Sobol quadrature, with separate Gauss-Legendre quadrature for laser work.

The selected network contains four hidden layers with 48 neurons per layer and 7297 trainable parameters. Training is performed over 210 time increments with 250 Adam iterations per increment and an initial learning rate of 0.002.

Independent Ritz energy is used for checkpoint selection, while an independent strong-form residual controls learning rate scheduling.

## Files

Each implementation contains separate Python files for the network architecture, data generation, physics, training, verification and visualization.

The proposed Thermal Energy PINN also includes `thermal_energy_loader.py` for loading the saved spatial networks and reconstructing the transient temperature field through linear temporal interpolation.

The best trained Vanilla PINN is provided as `Thermal_Vanilla/best_model.pt`. The best trained Thermal Energy PINN is provided in `Proposed_Thermal_Energy/best_run/`, containing the initial neural state and all 210 selected time-increment checkpoints.

The original Energy PINN training uses a near-ambient initialized network as the previous field for the first increment. The prediction loader returns the prescribed ambient temperature at time zero.

## Training

Activate the PINN Python environment and execute the following commands from the repository root.

Vanilla Thermal PINN:

```bash
bash Thermal_PINNs/Thermal_Vanilla/run.sh
```

Proposed Thermal Energy PINN:

```bash
bash Thermal_PINNs/Proposed_Thermal_Energy/run.sh
```

Both scripts train using the selected hyperparameters and the best-performing seed by default (101 for Vanilla and 707 for the proposed PINN).

A different seed or computational device can be specified:

```bash
bash Thermal_PINNs/Thermal_Vanilla/run.sh --seed 303 --device cuda:1
```

To train all seven independent seeds used in the manuscript:

```bash
bash Thermal_PINNs/Thermal_Vanilla/run.sh --all

bash Thermal_PINNs/Proposed_Thermal_Energy/run.sh --all
```

The seven seeds are 101, 202, 303, 404, 505, 606 and 707.

The default training device is `cuda:0`. CPU training is supported using `--device cpu`.

Both formulations are trained using physics alone and do not require FEM data or pretrained models. Interrupted training can resume from saved checkpoints provided the source files and training configuration remain unchanged.

## Verification

The released trained models can be verified without retraining or downloading FEM reference data.

```bash
python Thermal_PINNs/Thermal_Vanilla/thermal_vanilla_verify.py

python Thermal_PINNs/Proposed_Thermal_Energy/thermal_energy_verify.py
```

The verification scripts reproduce the recorded monitoring quantities, evaluate physics residuals at independent spatial points and generate volumetric temperature predictions.

For the proposed PINN, all 210 checkpoints are checked, and the energy and residual monitors are reproduced at nine representative time increments. Use `--all` to replay the monitors at every increment.

The residual diagnostics quantify satisfaction of the governing equations at the sampled points and do not replace accuracy comparisons against FEM.

## Visualization

Temperature distributions and thermal histories can be visualized directly using the released trained models.

```bash
python Thermal_PINNs/Thermal_Vanilla/thermal_vanilla_plot.py

python Thermal_PINNs/Proposed_Thermal_Energy/thermal_energy_plot.py
```

Both scripts generate thermal cycles at four probe locations, a longitudinal temperature section at 1.5 s and three-dimensional temperature snapshots at 0.5, 1.5, 2.5, 3.5 and 4.5 s.

Figures are exported as 600 dpi PNG files. Verification and visualization use CPU by default, with optional GPU selection through `--device`.

## Results

The `results/` directory of each implementation contains four CSV files:

- `monitor_replay.csv`: recorded and recomputed monitoring quantities.
- `physics_residuals.csv`: independent physics residual diagnostics.
- `temperature_snapshots.csv`: volumetric temperature predictions on a uniform 0.25 mm grid at five time instances.
- `thermal_cycles.csv`: temperature histories at four probe locations.

All generated training outputs, CSV files and figures are stored in the repository-root `_local_runs/` directory under `thermal_vanilla/` or `proposed_thermal_energy/`. The published results and trained models remain unchanged.

## Manuscript reproduction

Training, verification and visualization can be performed independently using this repository without external numerical datasets.

The complete manuscript results, including FEM comparisons, seven-seed statistics and energy consistency analyses, are reproduced through the repository-level `manuscript_results.ipynb` using the accompanying Zenodo numerical archive.