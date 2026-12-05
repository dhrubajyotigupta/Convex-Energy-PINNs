"""Verify and replay the saved Mechanical Energy PINN without FEM results."""
import argparse
import csv
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import torch

# Load the mechanical energy training module.
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('mechanics_energy_train', HERE / 'mechanics_energy_train.py')
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)

BEST_RUN = train.BEST_RUN
OUTPUT = train.LOCAL_RUNS / 'verification'
HISTORY_TOL = 1e-6


## Saved model history

def stage_name(stage):
    if not 0 <= stage <= 401:
        raise ValueError('Stage must be between 0 and 401')
    if stage == 0:
        return 'initial'
    if stage <= 380:
        return f'level_{stage:03d}'
    if stage == 381:
        return 'clamped_close'
    return f'release_{stage - 381:02d}'


def load_checkpoint(run_dir, stage):
    path = Path(run_dir) / 'checkpoints' / (stage_name(stage) + '.pt')
    # Full restart files from our own training contain NumPy histories and RNG states.
    compact = (Path(run_dir) / 'selected_seed.json').is_file() and (Path(run_dir) / 'gate_history.npz').is_file()
    return torch.load(path, map_location='cpu', weights_only=compact)


class SavedModel:
    """Load a saved stage and evaluate displacement in physical units."""
    def __init__(self, run_dir=BEST_RUN, device='cpu'):
        self.run_dir = Path(run_dir)
        self.device = torch.device(device)
        self.times = train.load_time_grid(self.run_dir / 'time_grid_s.npy')
        self.clamped = train.MechanicsEnergyPINN(hidden_width=48, hidden_layers=5).to(
            self.device, dtype=torch.float32).eval()
        self.release = train.ReleaseCorrectionPINN(self.clamped, 48, 5).to(
            self.device, dtype=torch.float32).eval()

    def model(self, stage):
        ck = load_checkpoint(self.run_dir, stage)
        if stage <= 381:
            self.clamped.load_state_dict(ck['model_state'], strict=True)
            return self.clamped
        self.release.load_state_dict(ck['release_state'], strict=True)
        return self.release

    def displacement(self, xyz_m, stage):
        model = self.model(stage)
        x = torch.as_tensor(xyz_m, device=self.device, dtype=torch.float32)
        with torch.no_grad():
            return (model(x / model.lc) * model.uc).cpu().numpy()


## Export the selected seed for publication

def export_best(source, destination=BEST_RUN):
    """Keep network tensors and small verification data, not restart histories."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'{destination} already exists; move it aside before exporting')
    cfg = train.read_json(source / 'manifest.json')['config']
    if ((cfg['seed'], cfg['width'], cfg['layers'], cfg['eval_seed']) != (4, 48, 5, 172903)
            or not cfg['use_scheduler'] or cfg['learning_rate_first'] != 0.001):
        raise ValueError('Expected the selected production seed 4 and its original configuration')
    final = torch.load(source / 'latest.pt', map_location='cpu', weights_only=False)
    if final['phase'] != 'done' or len(final['ledger']) != 401 or final['release_stage'] != 20:
        raise ValueError('Source run is incomplete')
    train.load_time_grid(source / 'time_grid_s.npy')
    tmp = destination.with_name(destination.name + '.tmp')
    if tmp.exists():
        raise FileExistsError(tmp)
    tmp.mkdir(parents=True)
    (tmp / 'checkpoints').mkdir()
    try:
        for stage in range(402):
            name = stage_name(stage) + '.pt'
            ck = torch.load(source / 'checkpoints' / name, map_location='cpu', weights_only=False)
            key = 'model_state' if stage <= 381 else 'release_state'
            if stage <= 380 and ck['level'] != stage:
                raise ValueError(f'Unexpected loading stage in {name}')
            if stage > 381 and ck['release_stage'] != stage - 381:
                raise ValueError(f'Unexpected release stage in {name}')
            state = ck[key]
            path = tmp / 'checkpoints' / name
            torch.save({key: state}, path)
            saved = torch.load(path, map_location='cpu', weights_only=True)[key]
            assert state.keys() == saved.keys()
            for k, v in state.items():
                assert v.dtype == saved[k].dtype and torch.equal(v, saved[k]), (name, k)
        shutil.copyfile(source / 'time_grid_s.npy', tmp / 'time_grid_s.npy')
        with np.load(source / 'quadrature_anchors_v3.npz', allow_pickle=False) as z:
            x, w = z['gate_xyz'], z['gate_w']
        assert train._bank_fingerprint(dict(xyz=x, w=w)) == final['bank_hashes']['gate']
        gate = final['banks']['gate']
        np.savez_compressed(tmp / 'gate_history.npz', xyz_m=x, weights_m3=w,
                            ep=gate['ep'], kappa=gate['kappa'])
        # Only the small columns needed for the standalone monitor plot.
        columns = ['stage', 'level', 'time_s', 'release_fraction', 'epochs',
                   'monitor_start_J', 'monitor_best_J', 'monitor_improved']
        with (tmp / 'increment_metrics.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
            writer.writeheader()
            writer.writerows({k: row[k] for k in columns} for row in final['ledger'])
        train.atomic_json(tmp / 'selected_seed.json', dict(seed=4, width=48, layers=5,
            eval_seed=172903, stages=401, initial_lr=0.001,
            checkpoint_type='network states for prediction and history replay',
            thermal_identity=train.thermal_identity(train.make_thermal_loader(device='cpu'))))
        tmp.rename(destination)
    except BaseException:
        shutil.rmtree(tmp)
        raise
    size = sum(p.stat().st_size for p in destination.rglob('*') if p.is_file())
    print(f'Exported 402 network states (including initial state): {size / 1024**2:.2f} MiB')
    print('PASS: every exported checkpoint tensor matches the original')


## Constitutive replay and physical checks

def gate_reference(run_dir):
    run_dir = Path(run_dir)
    if (run_dir / 'gate_history.npz').is_file():
        with np.load(run_dir / 'gate_history.npz', allow_pickle=False) as z:
            return tuple(z[k].copy() for k in ('xyz_m', 'weights_m3', 'ep', 'kappa'))
    final = torch.load(run_dir / 'latest.pt', map_location='cpu', weights_only=False)
    if final['phase'] != 'done':
        raise ValueError('Verification requires a complete run')
    with np.load(run_dir / 'quadrature_anchors_v3.npz', allow_pickle=False) as z:
        x, w = z['gate_xyz'], z['gate_w']
    assert train._bank_fingerprint(dict(xyz=x, w=w)) == final['bank_hashes']['gate']
    return x, w, final['banks']['gate']['ep'], final['banks']['gate']['kappa']


def verify(run_dir, device):
    saved = SavedModel(run_dir, device)
    x, w, ep_ref, k_ref = gate_reference(run_dir)
    material = train.MechanicalMaterial(dtype=torch.float32).to(device)
    physics = train.EnergyPhysics(material)
    thermal = train.make_thermal_loader(device=device)
    metadata = Path(run_dir) / 'selected_seed.json'
    if not (Path(run_dir) / 'gate_history.npz').is_file():
        metadata = Path(run_dir) / 'manifest.json'
    expected = train.read_json(metadata).get('thermal_identity' if metadata.name == 'selected_seed.json' else 'thermal_loader_identity')
    if expected != train.thermal_identity(thermal):
        raise RuntimeError('Frozen thermal checkpoint identity differs from the saved run')
    material64 = train.MechanicalMaterial(dtype=torch.float64).to(device)
    physics64 = train.EnergyPhysics(material64)
    energy_check = train.check_energy_stress_consistency(physics64, device=device)
    history_check = train.verify_incremental_energy_with_nonzero_history(physics64, device=device)
    ambient = train.AmbientThermal()
    ep = torch.zeros(len(x), 6, device=device, dtype=torch.float32)
    kappa = torch.zeros(len(x), device=device, dtype=torch.float32)
    corners = np.array([[0, 0, 0], [0.04, 0, 0], [0, 0.008, 0]])
    bottom = x.copy()
    bottom[:, 2] = 0
    max_clamp = max_gauge = max_yield = 0.0
    stationarity = None

    for stage in range(1, 402):
        model = saved.model(stage)
        temp = thermal if stage <= 380 else ambient
        t = float(saved.times[min(stage, 380)])
        data = physics.prepare(x, w, temp, t, device=device, history=(ep, kappa))
        fields = physics.fields(model, data)
        ep_next, k_next = fields['ep'], fields['kappa']
        for name in ('u_m', 'strain', 'stress', 'T', 'ep', 'kappa', 'von_mises'):
            assert torch.isfinite(fields[name]).all(), (stage, name)
        assert not (k_next + 1e-7 < kappa).any(), stage
        ep, kappa = ep_next, k_next
        yield_error = (fields['von_mises'] - material.yield_stress(fields['T'], kappa)).clamp_min(0)
        max_yield = max(max_yield, float(yield_error.max()) / 1e6)
        with torch.no_grad():
            if stage <= 381:
                coords = torch.as_tensor(bottom, device=device, dtype=torch.float32)
                u = model(coords / model.lc) * model.uc
                max_clamp = max(max_clamp, float(u.abs().max()) * 1e6)
            else:
                coords = torch.as_tensor(corners, device=device, dtype=torch.float32)
                u = model(coords / model.lc) * model.uc
                gauge = torch.cat((u[0], u[1, 1:], u[2, 2:]))
                max_gauge = max(max_gauge, float(gauge.abs().max()) * 1e6)
        if stage == 381:
            # At lambda=1, the zero correction must be stationary for the frozen reaction.
            data = physics.prepare(x, w, ambient, 12., device=device, history=(ep, kappa))
            frozen = train.freeze_clamped_reaction(physics, model, data)
            release = train.ReleaseCorrectionPINN(model, 48, 5).to(device)
            stationarity = train.lambda_one_stationarity(physics, release, data, frozen)
        if stage in (1, 100, 200, 300, 380, 381, 401):
            print(f'Replayed {stage}/401 | max kappa = {float(kappa.max()):.6e}')

    ep_error = float(np.linalg.norm(ep.cpu().numpy().astype(np.float64) - ep_ref, axis=1).max())
    k_error = float(np.abs(kappa.cpu().numpy().astype(np.float64) - k_ref).max())
    # These are the original numerical validity checks, not continuum convergence tests.
    report = dict(stages=401, gate_points=len(x), plastic_tensor_max_error=ep_error,
        kappa_max_error=k_error, max_clamp_um=max_clamp, max_gauge_um=max_gauge,
        max_yield_violation_MPa=max_yield, lambda_one_stationarity=stationarity,
        energy_stress_check=energy_check, nonzero_history_check=history_check,
        final_weak_equilibrium=train.weak_release_independent_tests(
            x, w, fields['stress'].cpu().numpy(), frozen['stress_c'].cpu().numpy(), 0.0))
    report['passed'] = bool(ep_error <= HISTORY_TOL and k_error <= HISTORY_TOL
        and max_clamp <= 0.01 and max_gauge <= 0.01 and max_yield <= 0.1
        and stationarity['relative_gradient_mismatch'] <= 5e-4)
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=BEST_RUN)
    parser.add_argument('--device', default=train.default_device())
    parser.add_argument('--export-from', type=Path, help='Trusted original seed-4 run; export only')
    args = parser.parse_args()
    if args.export_from is not None:
        export_best(args.export_from, args.run_dir)
        return
    torch.set_num_threads(1)
    report = verify(args.run_dir, args.device)
    output = OUTPUT / ('best_run' if args.run_dir.resolve() == BEST_RUN.resolve() else args.run_dir.name)
    train.atomic_json(output / 'verification.json', report)

    # Save the verification metrics as a CSV.
    def flatten(data, prefix=""):
        for key, value in data.items():
            name = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                yield from flatten(value, name)
            elif isinstance(value, list):
                for i, v in enumerate(value, 1):
                    yield f"{name}.{i}", v
            else:
                yield name, value

    with (output / "physics_verification.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\\n")
        writer.writerow(["metric", "value"])
        writer.writerows(flatten(report))
    if not report['passed']:
        raise SystemExit('Verification failed. Check the reported errors and device.')
    print('ALL MECHANICAL ENERGY PINN CHECKS PASSED')


if __name__ == '__main__':
    main()
