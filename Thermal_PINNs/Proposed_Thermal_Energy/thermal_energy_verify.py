"""Verify the selected Thermal Energy PINN without FEM data or retraining."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from thermal_energy_train import (
    HERE, ROOT, DEFAULT_SEED, Candidate, NODES, LC_MM, TC_K, T_AMB_K,
    DTYPE, EPOCHS, MONITOR_EVERY, MONITOR_COUNTS, MONITOR_CHUNK,
    MONITOR_TOP_WEIGHT, LR_MODE, Datagen, get_model, get_physics,
    get_checkpoint, energy_chunks, reseed,
)
from thermal_energy_loader import load_run

BEST_RUN = HERE / 'best_run'
OUTPUT_ROOT = ROOT / '_local_runs' / 'proposed_thermal_energy'
SNAPSHOT_TIMES = (0.5, 1.5, 2.5, 3.5, 4.5)
SNAPSHOT_SPACING_MM = 0.25
# Include initial heating, the five snapshots, shutdown and final cooling.
VERIFY_STEPS = (1, 20, 60, 100, 120, 121, 160, 170, 210)
FRESH_DRAW = 1
REL_TOL = 0.005
ABS_TOL = 1e-8


def write_rows(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


## Checkpoint integrity

def checkpoint_path(run_dir, step):
    return run_dir / 'checkpoints' / f'step_{step:04d}.pt'


def check_history(run_dir, device):
    """Check all selected states, time nodes and recorded selection criteria."""
    config = json.loads((run_dir / 'manifest.json').read_text())
    candidate = Candidate()
    if (config['seed'] != DEFAULT_SEED or
            tuple(config['architecture']) != candidate.layers or
            config['initial_learning_rate'] != candidate.lr or
            config['monitor_counts'] != MONITOR_COUNTS):
        raise ValueError('Unexpected released model configuration.')
    np.testing.assert_array_equal(config['time_nodes_s'], NODES)
    model = get_model(candidate.layers, device).eval()
    if sum(p.numel() for p in model.parameters()) != 7297:
        raise ValueError('Unexpected parameter count.')

    def check_state(state):
        model.load_state_dict(state, strict=True)
        if not all(torch.isfinite(v).all().item() for v in state.values()):
            raise ValueError('Nonfinite checkpoint parameters.')

    check_state(get_checkpoint(run_dir / 'initial_model.pt'))
    expected = {checkpoint_path(run_dir, step).name for step in range(1, len(NODES))}
    actual = {p.name for p in (run_dir / 'checkpoints').glob('*.pt')}
    if actual != expected:
        raise ValueError('Missing or unexpected slab checkpoints.')
    for step in range(1, len(NODES)):
        cp = get_checkpoint(checkpoint_path(run_dir, step))
        if (cp['step'] != step or cp['seed'] != DEFAULT_SEED or
                tuple(cp['layers']) != candidate.layers or
                cp['learning_rate'] != candidate.lr or cp['scheduler_mode'] != LR_MODE):
            raise ValueError(f'Checkpoint configuration mismatch at step {step}.')
        np.testing.assert_allclose([cp['t0'], cp['t1']], NODES[step-1:step+1],
                                   rtol=0, atol=1e-10)
        check_state(cp['model_state_dict'])
        records = cp['monitor_records']
        if [r['epoch'] for r in records] != list(range(MONITOR_EVERY, EPOCHS+1, MONITOR_EVERY)):
            raise ValueError(f'Incomplete monitor history at step {step}.')
        if not all(math.isfinite(r[key]) for r in records
                   for key in ('val_energy', 'val_residual')):
            raise ValueError(f'Nonfinite monitor at step {step}.')
        selected = min(records, key=lambda row: row['val_energy'])
        if (cp['selected_epoch'] != selected['epoch'] or
                cp['selected_val_energy'] != selected['val_energy'] or
                cp['selected_val_residual'] != selected['val_residual']):
            raise ValueError(f'Checkpoint selection mismatch at step {step}.')
    print(f'PASS: Initial state and {len(NODES)-1} selected checkpoints')


## Incremental physics verification

def slab_diagnostics(run_dir, physics, device, steps):
    """Replay selected monitors and evaluate residuals on new Sobol points."""
    model = get_model(Candidate().layers, device).eval()
    prev = get_model(Candidate().layers, device).eval()
    for param in prev.parameters():
        param.requires_grad_(False)
    generator = Datagen(seed=DEFAULT_SEED, stream_id=1, lc_mm=LC_MM, **MONITOR_COUNTS)
    cp_ref = float(physics.material.cp(physics.material.T_knots.new_tensor(T_AMB_K)).item())
    rho = float(physics.material.rho0.item())
    tc = physics.lc / physics.xvel if physics.xvel > 0 else 0.15
    pde_scale = rho * cp_ref * TC_K / tc
    flux_scale = physics.k_ref * TC_K / physics.lc
    replay, residuals = [], []
    for step in steps:
        cp = get_checkpoint(checkpoint_path(run_dir, step))
        model.load_state_dict(cp['model_state_dict'])
        # Use the original initialized field, not the exact ambient prediction,
        # for the first slab's backward-Euler storage term.
        previous = (get_checkpoint(run_dir / 'initial_model.pt') if step == 1 else
                    get_checkpoint(checkpoint_path(run_dir, step-1))['model_state_dict'])
        prev.load_state_dict(previous)
        t0, t1 = float(NODES[step-1]), float(NODES[step])
        dt = t1 - t0
        samples = generator.sample_step(step, t0, t1, draw_id=0, dtype=DTYPE, device=device)
        prepared = physics.prepare_step(samples, prev, t0, t1)
        energy, parts = energy_chunks(model, prepared, dt, physics)
        residual, _ = physics.monitor_residual_loss(
            model, prepared, dt, chunk_size=MONITOR_CHUNK, top_weight=MONITOR_TOP_WEIGHT)
        recorded = cp['slab_record']
        values = {'energy': energy, 'residual': residual, **parts}
        expected = {'energy': cp['selected_val_energy'], 'residual': cp['selected_val_residual'],
                    **{key: recorded['E_'+key] for key in parts}}
        for key, value in values.items():
            reference = expected[key]
            passed = math.isclose(value, reference, rel_tol=REL_TOL, abs_tol=ABS_TOL)
            replay.append(dict(step=step, t0_s=t0, t1_s=t1, component=key,
                               recorded_value=reference, computed_value=value, passed=passed))
        del prepared, samples

        # A new draw in the monitor namespace is disjoint from training draws.
        samples = generator.sample_step(step, t0, t1, draw_id=FRESH_DRAW, dtype=DTYPE, device=device)
        prepared = physics.prepare_step(samples, prev, t0, t1)
        _, mse = physics.monitor_residual_loss(
            model, prepared, dt, chunk_size=MONITOR_CHUNK, top_weight=MONITOR_TOP_WEIGHT)
        counts = {'pde': len(samples['volume']['x']), 'top': len(samples['top']['x']),
                  'sides': sum(len(face['x']) for face in samples['sides'].values())}
        for key, value in mse.items():
            rms = math.sqrt(value)
            scale = pde_scale if key == 'pde' else flux_scale
            residuals.append(dict(step=step, t0_s=t0, t1_s=t1, residual=key,
                                  draw_id=FRESH_DRAW, points=counts[key],
                                  rms_dimensionless=rms, rms_physical=rms*scale,
                                  physical_unit='W/m^3' if key == 'pde' else 'W/m^2'))
        # The bottom condition is imposed directly by the spatial network.
        with torch.no_grad():
            error = physics.temperature(model, samples['bottom']['x']) - T_AMB_K
            if not torch.all(error == 0).item():
                raise ValueError(f'Bottom temperature mismatch at step {step}.')
        if not all(math.isfinite(v) for v in mse.values()):
            raise ValueError(f'Nonfinite fresh residual at step {step}.')
        print(f'Step {step:3d}, t = {t1:.4f} s: energy = {energy:.8e}, residual = {residual:.8e}', flush=True)
    return replay, residuals


## Temperature snapshots

def temperature_snapshots(history):
    """Yield volumetric temperature predictions on a uniform spatial grid."""
    axes = [np.linspace(0, length, round(length / SNAPSHOT_SPACING_MM) + 1)
            for length in (40, 8, 4)]
    x, y, z = np.meshgrid(*axes, indexing='ij')
    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    for t in SNAPSHOT_TIMES:
        T = history.predict_kelvin(points, t).reshape(x.shape)
        if not np.isfinite(T).all() or np.any(T < T_AMB_K) or not np.all(T[:, :, 0] == T_AMB_K):
            raise ValueError(f'Invalid snapshot temperature at t = {t}.')
        yield t, x, y, z, T


def export_temperature_snapshots(history, path):
    """Export the complete volumetric grid at each snapshot time."""
    with path.open('w', newline='') as file:
        file.write('x_mm,y_mm,z_mm,time_s,temperature_K\n')
        for t, x, y, z, T in temperature_snapshots(history):
            rows = np.column_stack((x.ravel(), y.ravel(), z.ravel(),
                                    np.full(x.size, t), T.ravel()))
            np.savetxt(file, rows, delimiter=',',
                       fmt=('%.2f', '%.2f', '%.2f', '%.1f', '%.9g'))
            print(f't = {t:.1f} s: {len(rows)} predictions', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=BEST_RUN)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--all', action='store_true', help='Replay every slab monitor')
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_default_dtype(DTYPE)
    reseed(DEFAULT_SEED)
    output = OUTPUT_ROOT / 'verification'
    output.mkdir(parents=True, exist_ok=True)
    check_history(args.run_dir, device)
    _, physics = get_physics(device)
    steps = range(1, len(NODES)) if args.all else VERIFY_STEPS
    replay, residuals = slab_diagnostics(args.run_dir, physics, device, steps)
    write_rows(output / 'monitor_replay.csv', replay)
    write_rows(output / 'physics_residuals.csv', residuals)
    if not all(row['passed'] for row in replay):
        raise RuntimeError('Monitor replay differs from the recorded values; inspect monitor_replay.csv.')
    print('PASS: Independent energy and residual monitor replay')
    history = load_run(args.run_dir, device=device)
    export_temperature_snapshots(history, output / 'temperature_snapshots.csv')
    print(f'Verification results saved to {output}')


if __name__ == '__main__':
    main()
