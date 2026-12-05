"""Train the proposed time-marching Thermal Energy PINN.

The selected network minimizes the incremental Kirchhoff Ritz energy at 210 time slabs.
Independent energy selects the state passed to the next slab; a separate strong-form residual controls the Adam learning rate.
No FEM data are required for training.
"""
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import gc
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from thermal_material import ThermalMaterial
from thermal_energy_model import ThermalEnergyPINN
from thermal_energy_datagen import Datagen
from thermal_energy_physics import Physics

## Selected training configuration
PROTOCOL_VERSION = 'Proposed_Thermal_Energy'
DEFAULT_SEED = 707
SEVEN_SEEDS = (101, 202, 303, 404, 505, 606, 707)
LR_MODE = 'residual_plateau'
SCHEDULER_SETTINGS = dict(mode='min', factor=0.5, patience=4,
                          threshold=0.0, threshold_mode='rel', min_lr=1e-5)
LC_MM, LC_M, TC_K, T_AMB_K = 1.5, 1.5e-3, 3000., 298.
DTYPE = torch.float32
TRAIN_COUNTS = dict(n_vol_hot=6000, n_vol_bg=6000, n_top_hot=3000,
                    n_top_bg=3000, n_side=2000, n_bottom=1500,
                    laser_quad_order=32, laser_time_quad_order=4)
MONITOR_COUNTS = dict(n_vol_hot=8000, n_vol_bg=8000, n_top_hot=4000,
                      n_top_bg=4000, n_side=2500, n_bottom=2000,
                      laser_quad_order=128, laser_time_quad_order=4)
EPOCHS, RESAMPLE_EVERY, MONITOR_EVERY = 250, 10, 25
MONITOR_CHUNK, ENERGY_CHUNK, MONITOR_TOP_WEIGHT = 256, 2048, 2.
SLAB_FIELDS = ('step', 't0_s', 't1_s', 'dt_s', 'selected_epoch',
               'selected_val_energy', 'selected_val_residual',
               'E_gradient', 'E_storage', 'E_top_cooling', 'E_laser_work',
               'E_side_cooling', 'updates_executed', 'wall_seconds',
               'selected_learning_rate', 'final_learning_rate',
               'lr_reductions_per_slab')
MONITOR_FIELDS = ('step', 't0_s', 't1_s', 'epoch', 'train_energy',
                  'val_energy', 'val_residual', 'learning_rate',
                  'learning_rate_after_scheduler', 'lr_reduced',
                  'E_gradient', 'E_storage', 'E_top_cooling', 'E_laser_work',
                  'E_side_cooling')


## Temporal discretization
def log(*args):
    print(*args, flush=True)


def fixed_nodes():
    """Construct the 210 nonuniform time increments used in the manuscript."""
    segments = ((0., 3., .025), (3., 3.5, .0125),
                (3.5, 5., .1), (5., 12., .2))
    nodes = [0.]
    for start, end, dt in segments:
        assert abs(nodes[-1] - start) < 1e-10
        n = int(round((end-start)/dt))
        assert abs((end-start)-n*dt) < 1e-10
        nodes.extend(np.linspace(start, end, n+1)[1:].tolist())
    a = np.array(nodes, dtype=np.float64)
    assert len(a)-1 == 210 and abs(a[-1]-12.) < 1e-10
    return a, segments


NODES, SEGMENTS = fixed_nodes()


## Checkpoint and source utilities
def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False))
    os.replace(tmp, path)


def atomic_torch(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def all_source_hashes():
    paths = (HERE/'thermal_energy_model.py', HERE/'thermal_energy_datagen.py',
             HERE/'thermal_energy_physics.py', HERE.parent/'thermal_material.py',
             HERE.parent/'material.csv', HERE/'thermal_energy_train.py')
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f'Required project source missing: {p}')
    return {p.name: sha256(p) for p in paths}


## Network configuration and initialization
@dataclass(frozen=True)
class Candidate:
    width: int = 48
    hidden_layers: int = 4
    lr: float = 0.002

    @property
    def layers(self):
        return (3,) + (self.width,)*self.hidden_layers + (1,)



def reseed(seed):
    import random
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def get_model(layers, device):
    return ThermalEnergyPINN(layers, lc_mm=LC_MM,
                             initial_raw_bias=.02).to(device)


def capture(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def get_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def load_state(model, obj):
    model.load_state_dict(obj)
    return model.eval()


def get_physics(device):
    material = ThermalMaterial().to(device)
    physics = Physics(material, lc=LC_M, Tc=TC_K, Tamb=T_AMB_K,
                      potential_quad_order=3).to(device)
    return material, physics


## Independent energy evaluation
def energy_chunks(model, prepared, dt, physics, chunk_size=ENERGY_CHUNK):
    """Evaluate the complete independent Ritz energy in bounded chunks."""
    groups = {'volume': prepared['volume'], 'top': prepared['top'],
              'laser': prepared['laser'],
              'side': {'x': prepared['side_x'], 'w': prepared['side_w']}}
    maximum = max(len(g['x']) for g in groups.values())
    total = 0.
    sums = {name: 0. for name in (
        'gradient', 'storage', 'top_cooling', 'laser_work', 'side_cooling')}

    def group_slice(group, a, b):
        n = len(group['x'])
        if a < n:
            return {k: v[a:min(b, n)] for k, v in group.items()}
        # Exhausted groups contribute zero quadrature weight.
        return {k: (torch.zeros_like(v[:1]) if k == 'w' else v[:1].clone())
                for k, v in group.items()}

    for a in range(0, maximum, chunk_size):
        b = a + chunk_size
        volume = group_slice(groups['volume'], a, b)
        top = group_slice(groups['top'], a, b)
        laser = (group_slice(groups['laser'], a, b)
                 if len(groups['laser']['x']) else groups['laser'])
        side = group_slice(groups['side'], a, b)
        batch = {'volume': volume, 'top': top, 'laser': laser,
                 'side_x': side['x'], 'side_w': side['w']}
        with torch.no_grad():
            value, parts = physics.energy(model, batch, dt=dt, return_parts=True)
        total += float(value.detach())
        for k in sums:
            sums[k] += float(parts[k])
    return total, sums


## Training records and restart protection
def append_rows(path, fields, rows):
    path = Path(path)
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        if f.tell() == 0:
            writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})
        f.flush()


def rebuild_csvs_from_checkpoints(run_dir, steps):
    """Reconstruct training histories from completed slab checkpoints."""
    slabs, monitors = [], []
    ckpt_dir = run_dir/'checkpoints'
    for step in range(1, steps+1):
        file = ckpt_dir/f'step_{step:04d}.pt'
        if not file.exists():
            break
        cp = get_checkpoint(file)
        slabs.append(cp['slab_record'])
        monitors.extend(cp['monitor_records'])
    for name, fields, rows in (
        ('slab_training_summary.csv', SLAB_FIELDS, slabs),
        ('monitor_trajectory.csv', MONITOR_FIELDS, monitors),
    ):
        tmp = run_dir/(name+'.tmp')
        with tmp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row[key] for key in fields})
        os.replace(tmp, run_dir/name)
    return len(slabs)


def parameter_count(layers):
    return int(sum(a*b+b for a,b in zip(layers[:-1], layers[1:])))


def trial_manifest(candidate, seed, hashes):
    """Record the numerical configuration and source hashes for safe resume."""
    return {'protocol_version': PROTOCOL_VERSION,
            'seed': int(seed), 'architecture': list(candidate.layers),
            'width': candidate.width, 'hidden_layers': candidate.hidden_layers,
            'trainable_parameter_count': parameter_count(candidate.layers),
            'initial_learning_rate': candidate.lr,
            'learning_rate_policy': LR_MODE,
            'scheduler': SCHEDULER_SETTINGS,
            'scheduler_observation': 'Independent strong-form residual, every 25 updates',
            'optimizer': 'Adam reinitialized every slab',
            'max_epoch_per_slab': EPOCHS, 'resample_every': RESAMPLE_EVERY,
            'monitor_every': MONITOR_EVERY,
            'checkpoint_rule': 'lowest independent Ritz energy',
            'time_nodes_s': NODES.tolist(), 'time_segments': SEGMENTS,
            'n_slabs': 210, 'train_counts': TRAIN_COUNTS,
            'monitor_counts': MONITOR_COUNTS,
            'source_sha256': hashes,
            'temperature_model': 'Kirchhoff energy, hard bottom, squared excess'}


def ensure_manifest(run_dir, manifest):
    run_dir.mkdir(parents=True, exist_ok=True)
    p = run_dir/'manifest.json'
    if p.exists():
        if json.loads(p.read_text()) != json.loads(json.dumps(manifest)):
            raise RuntimeError(f'Resume refused due to manifest mismatch: {p}')
    else:
        if any(run_dir.iterdir()):
            raise RuntimeError(f'Nonempty run without manifest, refusing: {run_dir}')
        atomic_json(p, manifest)
    return p


## Time-marching training
def train_all_slabs(run_dir, candidate, seed, physics, device, hashes, *,
                    train_counts=None, monitor_counts=None, nodes=None,
                    epochs=EPOCHS, resample_every=RESAMPLE_EVERY,
                    monitor_every=MONITOR_EVERY, verbose=True,
                    scheduler_settings=None):
    """Advance sequential time slabs using physics-only Ritz minimization.

    Adam and the scheduler reset per slab. Restart from the most recent
    completed slab, with its selected neural state as the next warm start.
    """
    scheduler_settings = (dict(SCHEDULER_SETTINGS) if scheduler_settings is None
                          else dict(scheduler_settings))
    run_dir = Path(run_dir)
    nodes = NODES if nodes is None else np.asarray(nodes, dtype=float)
    train_counts = TRAIN_COUNTS if train_counts is None else train_counts
    monitor_counts = MONITOR_COUNTS if monitor_counts is None else monitor_counts
    assert epochs % monitor_every == 0 and epochs % resample_every == 0
    ckdir = run_dir/'checkpoints'
    ckdir.mkdir(parents=True, exist_ok=True)
    reseed(seed)
    model = get_model(candidate.layers, device)
    initial = capture(model)
    if (run_dir/'initial_model.pt').exists():
        from_disk = get_checkpoint(run_dir/'initial_model.pt')
        for k in initial:
            if not torch.equal(from_disk[k], initial[k]):
                raise RuntimeError(f'Initial model mismatch on resume: {run_dir}')
    else:
        atomic_torch(run_dir/'initial_model.pt', initial)
    gen_train = Datagen(seed=seed, stream_id=0, lc_mm=LC_MM, **train_counts)
    gen_monitor = Datagen(seed=seed, stream_id=1, lc_mm=LC_MM, **monitor_counts)
    existing = []
    for step in range(1, len(nodes)):
        f = ckdir/f'step_{step:04d}.pt'
        if f.exists():
            existing.append(step)
        else:
            break
    for step in range(len(existing)+1, len(nodes)):
        if (ckdir/f'step_{step:04d}.pt').exists():
            raise RuntimeError('Noncontiguous checkpoint history: manual repair required.')
    if existing:
        final_existing = existing[-1]
        cp = get_checkpoint(ckdir/f'step_{final_existing:04d}.pt')
        assert cp['step'] == final_existing
        if cp.get('scheduler_mode') != LR_MODE:
            raise RuntimeError('Checkpoint LR-policy mismatch; refusing to resume')
        assert abs(cp['t1']-nodes[final_existing]) < 1e-9
        model.load_state_dict(cp['model_state_dict'])
        log(f'RESUME {run_dir.name}: {len(existing)}/{len(nodes)-1} slabs')
    rebuild_csvs_from_checkpoints(run_dir, len(existing))
    start_wall = time.perf_counter()
    for step in range(len(existing)+1, len(nodes)):
        t0, t1 = float(nodes[step-1]), float(nodes[step])
        dt = t1-t0
        # Freeze the previous spatial field, including the near-ambient
        # initialized network for the first slab, as in the production runs.
        prev = copy.deepcopy(model).eval()
        for param in prev.parameters():
            param.requires_grad_(False)
        # Fix an independent quadrature set for this slab.
        sample_monitor = gen_monitor.sample_step(step, t0, t1, draw_id=0,
                             dtype=DTYPE, device=device)
        prep_monitor = physics.prepare_step(sample_monitor, prev, t0, t1)
        del sample_monitor
        optimizer = torch.optim.Adam(model.parameters(), lr=candidate.lr)
        # Reset Adam and the residual-based scheduler at every time slab.
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **scheduler_settings)
        best_energy, best_epoch, best_state, best_row = float('inf'), None, None, None
        monitor_records = []
        wall0 = time.perf_counter()
        for epoch in range(1, epochs+1):
            # Resample training quadrature while holding the previous state fixed.
            if (epoch-1) % resample_every == 0:
                draw_id = (epoch-1)//resample_every
                q_train = gen_train.sample_step(step, t0, t1, draw_id=draw_id,
                                                 dtype=DTYPE, device=device)
                prepared_train = physics.prepare_step(q_train, prev, t0, t1)
                del q_train
            model.train()
            optimizer.zero_grad(set_to_none=True)
            value = physics.energy(model, prepared_train, dt=dt)
            if not bool(torch.isfinite(value)):
                raise FloatingPointError(f'Nonfinite training energy {run_dir.name} step={step} epoch={epoch}')
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.)
            optimizer.step()
            train_E = float(value.detach())
            del value
            if epoch % monitor_every == 0:
                model.eval()
                residual, _ = physics.monitor_residual_loss(model, prep_monitor,
                    dt=dt, chunk_size=MONITOR_CHUNK, top_weight=MONITOR_TOP_WEIGHT)
                independent, parts = energy_chunks(model, prep_monitor, dt, physics)
                if not math.isfinite(independent) or not math.isfinite(float(residual)):
                    raise FloatingPointError(f'Nonfinite monitor {run_dir.name} step={step} epoch={epoch}')
                lr_used = float(optimizer.param_groups[0]['lr'])
                # The residual controls the next learning rate, not checkpoint selection.
                scheduler.step(float(residual))
                lr_next = float(optimizer.param_groups[0]['lr'])
                if lr_next > lr_used + 1e-14:
                    raise AssertionError('ReduceLROnPlateau unexpectedly increased LR')
                row = {'step': step, 't0_s':t0, 't1_s':t1, 'epoch':epoch,
                       'train_energy':train_E, 'val_energy':independent,
                       'val_residual':float(residual), 'learning_rate':lr_used,
                       'learning_rate_after_scheduler':lr_next,
                       'lr_reduced':int(lr_next < lr_used - 1e-14),
                       **{'E_'+k:float(v) for k,v in parts.items()}}
                monitor_records.append(row)
                # Select the current-slab solution using independent Ritz energy.
                if independent < best_energy:
                    best_energy, best_epoch = independent, epoch
                    best_state, best_row = capture(model), dict(row)
        assert best_state is not None
        # Advance from the selected state rather than the final optimizer update.
        model.load_state_dict(best_state)
        model.eval()
        seconds = time.perf_counter() - wall0
        slab_row = {'step':step, 't0_s':t0, 't1_s':t1, 'dt_s':dt,
                    'selected_epoch':best_epoch,
                    'selected_val_energy':best_energy,
                    'selected_val_residual':best_row['val_residual'],
                    **{'E_'+k:best_row['E_'+k] for k in (
                        'gradient','storage','top_cooling','laser_work','side_cooling')},
                    'updates_executed':epochs, 'wall_seconds':seconds,
                    'selected_learning_rate':best_row['learning_rate'],
                    'final_learning_rate':monitor_records[-1]['learning_rate_after_scheduler'],
                    'lr_reductions_per_slab':sum(r['lr_reduced'] for r in monitor_records)}
        cp = {'model_state_dict':capture(model), 'step':step,
              't0':t0, 't1':t1, 'layers':candidate.layers,
              'seed':int(seed), 'learning_rate':candidate.lr,
              'selected_epoch':best_epoch,
              'selected_val_energy':best_energy,
              'selected_val_residual':best_row['val_residual'],
              'slab_record':slab_row, 'monitor_records':monitor_records,
              'protocol_version':PROTOCOL_VERSION,
              'scheduler_mode':LR_MODE,
              'scheduler_settings':scheduler_settings,
              'scheduler_state_dict':scheduler.state_dict(),
              'selected_learning_rate':best_row['learning_rate'],
              'final_learning_rate':slab_row['final_learning_rate']}
        atomic_torch(ckdir/f'step_{step:04d}.pt', cp)
        append_rows(run_dir/'slab_training_summary.csv', SLAB_FIELDS, [slab_row])
        append_rows(run_dir/'monitor_trajectory.csv', MONITOR_FIELDS, monitor_records)
        del prev, prep_monitor, prepared_train, optimizer, scheduler, cp, monitor_records
        if verbose and (step == 1 or step == len(nodes)-1 or step % 10 == 0):
            log(f'{run_dir.name:25s} {step:3d}/{len(nodes)-1} '
                f't={t1:.4f}s epoch={best_epoch:3d} '
                f'R={best_row["val_residual"]:.3e} ({seconds:.1f}s)')
    rebuild_csvs_from_checkpoints(run_dir, len(nodes)-1)
    wall = time.perf_counter()-start_wall
    summary = pd.read_csv(run_dir/'slab_training_summary.csv')
    atomic_json(run_dir/'training_runtime.json', {
        'training_seconds_from_slab_logs':float(summary.wall_seconds.sum()),
        'resume_session_wall_seconds':wall, 'slabs_completed':len(summary),
        'total_optimizer_updates':int(summary.updates_executed.sum()),
        'initial_learning_rate':candidate.lr,
        'learning_rate_policy':LR_MODE,
        'scheduler':scheduler_settings,
        'scheduler_reductions_total':int(summary.lr_reductions_per_slab.sum()),
        'minimum_learning_rate_observed':float(
            min(summary.selected_learning_rate.min(),summary.final_learning_rate.min()))})
    del model
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return wall


## Command-line entry point

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda' and (not torch.cuda.is_available() or
            torch.cuda.device_count() <= int(device.index or 0)):
        raise RuntimeError(f'{device} unavailable; check CUDA_VISIBLE_DEVICES')
    torch.set_default_dtype(DTYPE)
    candidate = Candidate()
    output = ROOT / '_local_runs' / 'proposed_thermal_energy'
    output.mkdir(parents=True, exist_ok=True)
    run_dir = output / f'seed_{args.seed}'

    # Prevent concurrent writes to the same seed without locking other seeds.
    with (output / f'seed_{args.seed}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another process is training seed {args.seed}.')
        hashes = all_source_hashes()
        ensure_manifest(run_dir, trial_manifest(candidate, args.seed, hashes))
        _, physics = get_physics(device)
        log(f'Training seed {args.seed} on {device}: {len(NODES)-1} time slabs')
        train_all_slabs(run_dir, candidate, args.seed, physics, device, hashes)
        log(f'Training complete: {run_dir}')


if __name__ == '__main__':
    main()
