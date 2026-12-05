"""Verify the Vanilla thermal PINN without FEM data or retraining using the selected hyperparameters and the best checkpoint from the seven independent runs."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from thermal_vanilla_train import (HERE, OUTPUT_ROOT, Candidate, DEFAULT_SEED, LC_MM, TC_S, TRAIN_DTYPE,
                   MONITOR_SEED, MONITOR_COUNTS, GROUPS, make_model,
                   make_physics, make_datagen, create_cloud, monitor_components,
                   reseed, save_table)

CHECKPOINT = HERE / 'best_model.pt'
TEST_SEED = 20261205
SNAPSHOT_TIMES = (0.5, 1.5, 2.5, 3.5, 4.5)
SNAPSHOT_SPACING_MM = 0.25


## Model loading and temperature prediction

def load_model(checkpoint, device):
    """Load the released best model and its checkpoint metadata."""
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    candidate = Candidate()
    if state['seed'] != DEFAULT_SEED or state['architecture'] != candidate.layers:
        raise ValueError('Checkpoint does not match the released model.')

    model = make_model(candidate, device)
    model.load_state_dict(state['model_state_dict'], strict=True)
    model.eval()
    if not all(torch.isfinite(v).all().item() for v in model.state_dict().values()):
        raise ValueError('Checkpoint contains nonfinite values.')
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if count != 17025:
        raise ValueError(f'Unexpected parameter count: {count}')
    return model, state


@torch.inference_mode()
def predict_temperature(model, physics, xyzt, batch_size=8192):
    """Predict temperature [K] at rows of [x, y, z, t] in mm and s."""
    xyzt = np.asarray(xyzt, dtype=np.float32)
    if xyzt.ndim != 2 or xyzt.shape[1] != 4 or len(xyzt) == 0:
        raise ValueError('Expected a nonempty (N, 4) array.')
    if not np.isfinite(xyzt).all() or np.any(xyzt < 0) or np.any(xyzt > [40, 8, 4, 12]):
        raise ValueError('Coordinates must lie within the space-time domain.')
    if batch_size <= 0:
        raise ValueError('batch_size must be positive.')

    device = next(model.parameters()).device
    scales = torch.tensor([LC_MM, LC_MM, LC_MM, TC_S], dtype=TRAIN_DTYPE, device=device)
    temperatures = np.empty(len(xyzt), dtype=np.float32)
    for i in range(0, len(xyzt), batch_size):
        j = min(i + batch_size, len(xyzt))
        X = torch.as_tensor(xyzt[i:j], dtype=TRAIN_DTYPE, device=device) / scales
        temperatures[i:j] = physics.temperature(model, X).flatten().cpu().numpy()
    if not np.isfinite(temperatures).all():
        raise ValueError('Nonfinite temperature prediction.')
    return temperatures


## Physics verification

def replay_monitor(model, physics, state, device):
    """Recreate the original fixed monitor and compare its recorded losses."""
    points, digest = create_cloud(make_datagen(MONITOR_SEED, MONITOR_COUNTS), device)
    if digest != state['monitor_hash']:
        raise ValueError('Original monitor point hash does not match.')
    components, total = monitor_components(model, physics, points)
    recorded = {**state['monitor_components'], 'weighted_total': state['best_monitor_total']}
    computed = {**components, 'weighted_total': total}
    rows = []
    for name, value in computed.items():
        expected = recorded[name]
        # Allow small differences between CPU and GPU arithmetic.
        passed = math.isclose(value, expected, rel_tol=0.005, abs_tol=1e-9)
        rows.append(dict(component=name, recorded_loss=expected,
                         computed_loss=value, passed=passed))
        print(f'  {name}: {value:.8e} (recorded {expected:.8e})', flush=True)
    return rows


def physics_diagnostics(model, physics, device):
    """Evaluate residuals on a new fixed enriched sample, not the training monitor."""
    points, _ = create_cloud(make_datagen(TEST_SEED, MONITOR_COUNTS), device)
    rows = []
    for kind in GROUPS:
        stats = physics.residual_statistics(model, points[kind], kind, batch_size=256)
        if not all(math.isfinite(v) for v in stats.values() if isinstance(v, (float, int))):
            raise ValueError(f'Nonfinite {kind} residual statistics.')
        rows.append(dict(residual=kind, sample_seed=TEST_SEED, **stats))
        print(f"  {kind}: RMS = {stats['rms_physical']:.6g} {stats['physical_unit']}", flush=True)
    return rows


## Temperature snapshots

def temperature_snapshots(model, physics):
    """Yield time, coordinate grids and temperature on a regular volumetric grid."""
    spacing = SNAPSHOT_SPACING_MM
    axes = [np.linspace(0, length, round(length / spacing) + 1)
            for length in (40, 8, 4)]
    x, y, z = np.meshgrid(*axes, indexing='ij')
    xyz = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    for t in SNAPSHOT_TIMES:
        xyzt = np.column_stack((xyz, np.full(len(xyz), t)))
        T = predict_temperature(model, physics, xyzt).reshape(x.shape)
        yield t, x, y, z, T


def export_temperature_snapshots(model, physics, path):
    """Write predicted temperatures at all grid points for each snapshot."""
    with path.open('w', newline='') as file:
        file.write('x_mm,y_mm,z_mm,time_s,temperature_K\n')
        for t, x, y, z, T in temperature_snapshots(model, physics):
            rows = np.column_stack((x.ravel(), y.ravel(), z.ravel(),
                                    np.full(x.size, t), T.ravel()))
            np.savetxt(file, rows, delimiter=',',
                       fmt=('%.2f', '%.2f', '%.2f', '%.1f', '%.9g'))
            print(f'  t = {t:.1f} s: {len(rows)} predictions', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    reseed(DEFAULT_SEED)
    model, state = load_model(args.checkpoint, device)
    physics = make_physics(device)
    output = OUTPUT_ROOT / 'verification'
    output.mkdir(parents=True, exist_ok=True)

    print(f"Seed {state['seed']}, selected iteration {state['best_epoch']}")
    print('Replaying the original independent monitor:')
    replay = replay_monitor(model, physics, state, device)
    save_table(output / 'monitor_replay.csv', replay)
    if not all(row['passed'] for row in replay):
        raise RuntimeError('Monitor replay differs from the recorded losses.')
    print('PASS: checkpoint monitor replay')

    print('Physics residuals on a fresh sample:')
    diagnostics = physics_diagnostics(model, physics, device)
    save_table(output / 'physics_residuals.csv', diagnostics)
    print('Exporting temperature snapshots:')
    export_temperature_snapshots(model, physics, output / 'temperature_snapshots.csv')
    print(f'Diagnostics and snapshots saved to {output}')


if __name__ == '__main__':
    main()
