"""Train the strong-form Vanilla thermal PINN using physics-only supervision.

The default architecture, learning rate and seed correspond to the selected
manuscript run. A fixed independent physics monitor controls learning rate
reduction, checkpoint selection and early stopping. No FEM data are required.
"""

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Set before CUDA initialization.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = HERE.parents[1]
OUTPUT_ROOT = ROOT / '_local_runs' / 'thermal_vanilla'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PARENT))
from thermal_material import ThermalMaterial
from thermal_vanilla_datagen import Datagen
from thermal_vanilla_model import VanillaPINN
from thermal_vanilla_physics import Physics

## Training parameters
PROTOCOL = 'Thermal_Vanilla'
DEFAULT_SEED = 101
SEVEN_SEEDS = (101, 202, 303, 404, 505, 606, 707)
MONITOR_SEED = 20261117
WEIGHTS = {'pde': 5., 'initial': 1., 'bottom': 1., 'sides': 1., 'top': 1.}
GROUPS = tuple(WEIGHTS)
TRAIN_COUNTS = dict(n_coll=15000, n_coll_laser=3000, n_coll_laser_early=1000,
    n_coll_wake=2000, n_coll_cooling=3000, n_coll_cooling_early=2000,
    n_coll_cooling_mid=1500, n_ic=7000, n_ic_local=1500, n_bc=5000,
    n_top_laser=3000, n_top_laser_early=1000, n_top_wake=1000,
    n_top_cooling=1000, n_top_shutdown_before=500, n_top_shutdown_after=500)
MONITOR_COUNTS = dict(n_coll=5000, n_coll_laser=3000, n_coll_laser_early=500,
    n_coll_wake=500, n_coll_cooling=1000, n_coll_cooling_early=500,
    n_coll_cooling_mid=500, n_ic=3000, n_ic_local=500, n_bc=3000,
    n_top_laser=3000, n_top_laser_early=500, n_top_wake=500,
    n_top_cooling=500, n_top_shutdown_before=300, n_top_shutdown_after=300)
LC_MM = 1.5
TC_S = .15
TEMP_SCALE_K = 3000.
T_AMB = 298.
RESAMPLE_EVERY = 500
MONITOR_EVERY = 1000
MONITOR_CHUNK = 256
MAX_UPDATES = 100000
LR_MODE = 'plateau'
MIN_UPDATES = 3000
SCHEDULER = dict(factor=.5, patience=10, threshold=1e-3, min_lr=1e-6)
STOP_PATIENCE = 20
STOP_REL_GAIN = 1e-3
TRAIN_DTYPE = torch.float32



## File and reproducibility utilities

def log(*items):
    print(*items, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def source_hashes():
    paths = [HERE / x for x in ('thermal_vanilla_train.py', 'thermal_vanilla_model.py', 'thermal_vanilla_physics.py', 'thermal_vanilla_datagen.py')]
    paths += [PARENT / 'thermal_material.py', PARENT / 'material.csv']
    return {str(p.relative_to(PARENT)): sha256(p) for p in paths}


def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
    os.replace(tmp, path)


def atomic_torch(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def save_table(path, rows):
    path = Path(path)
    if not rows:
        return
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def reseed(seed):
    random.seed(int(seed)); np.random.seed(int(seed)); torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_float32_matmul_precision('highest')
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


## Model and physics

@dataclass(frozen=True)
class Candidate:
    width: int = 64
    depth: int = 5
    lr: float = 2e-3
    @property
    def layers(self):
        return [4] + [self.width] * self.depth + [1]
    @property
    def key(self):
        return f'W{self.width}_D{self.depth}_LR{self.lr:.0e}'


def make_model(candidate, device):
    net = VanillaPINN(
        layers=candidate.layers,
        xmin=0., xmax=40./LC_MM, ymin=0., ymax=8./LC_MM,
        zmin=0., zmax=4./LC_MM, tmin=0., tmax=12./TC_S,
        final_act=torch.nn.Softplus(beta=5.)).to(device)
    with torch.no_grad():
        net.linears[-1].bias.fill_(-1.)
    return net


def make_physics(device):
    material = ThermalMaterial(rho0=7950.0, T_ref=T_AMB).to(device)
    phys = Physics(material=material, lc=1.5e-3, tc=TC_S, Tc=TEMP_SCALE_K,
        Tamb=T_AMB, h=20., emissivity=.3, sigma=5.670374419e-8,
        power=500., absorptivity=.4, radius=1.5e-3, xstart=5e-3,
        ystart=4e-3, xvel=10e-3, yvel=0., laser_stop=3.,
        xmin=0., xmax=40e-3, ymin=0., ymax=8e-3).to(device)
    return phys


## Collocation and independent monitor

def raw_sha(raw):
    digest = hashlib.sha256()
    for name, value in zip(('initial','pde','bottom','sides','top'), raw):
        digest.update(name.encode('ascii'))
        digest.update(str(tuple(value.shape)).encode('ascii'))
        digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def point_sets(raw, device):
    scales = torch.tensor([LC_MM,LC_MM,LC_MM,TC_S],dtype=TRAIN_DTYPE)
    values = dict(zip(('initial','pde','bottom','sides','top'),raw))
    return {k:(v/scales).to(device).contiguous() for k,v in values.items()}


def make_datagen(seed, counts):
    return Datagen(seed=int(seed), method='LHS', dtype=TRAIN_DTYPE, **counts)


def create_cloud(generator, device):
    raw = generator.sample_all_points()
    return point_sets(raw, device), raw_sha(raw)


def monitor_components(model, physics, points, chunk_size=MONITOR_CHUNK):
    was_train = model.training; model.eval()
    out = {}
    try:
        for name in GROUPS:
            ssq = 0.
            Xfull = points[name]
            for x in Xfull.split(chunk_size):
                if name == 'pde':
                    r = physics.pde_residual(model, x, create_graph=False)
                elif name == 'sides':
                    r = physics.side_residual(model, x, create_graph=False)
                elif name == 'top':
                    r = physics.top_residual(model, x, create_graph=False)
                else:
                    with torch.no_grad():
                        r = (physics.initial_residual(model,x) if name == 'initial'
                             else physics.bottom_residual(model,x))
                ssq += float(r.detach().double().square().sum().item())
            out[name] = ssq / len(Xfull)
    finally:
        model.train(was_train)
    total = sum(WEIGHTS[k]*out[k] for k in GROUPS)
    return out,float(total)


## Training and checkpoint recovery

def guarded_manifest(run_dir, manifest):
    run_dir.mkdir(parents=True,exist_ok=True)
    path = run_dir / 'manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise RuntimeError(f'Source/config changed: resume refused for {run_dir}')
    else:
        if list(run_dir.iterdir()):
            raise RuntimeError(f'Nonempty run directory lacks manifest: {run_dir}')
        atomic_json(path, manifest)


def train(run_dir, candidate, seed, device, physics, hashes, *,
          train_counts=TRAIN_COUNTS, monitor_counts=MONITOR_COUNTS,
          max_updates=MAX_UPDATES, monitor_every=MONITOR_EVERY,
          resample_every=RESAMPLE_EVERY, min_updates=MIN_UPDATES,
          stop_patience=STOP_PATIENCE, verbose=True, smoke=False):
    """Resume exactly at last completed monitor checkpoint; best selection uses monitor only."""
    lr_mode = LR_MODE
    if monitor_every % resample_every != 0:
        raise ValueError('For exact restart, monitor_every must be divisible by resample_every')
    manifest = dict(protocol=PROTOCOL, source_hashes=hashes,
        seed=int(seed), architecture=candidate.layers, initial_lr=float(candidate.lr),
        optimizer='Adam', learning_rate_policy=lr_mode,
        scheduler=SCHEDULER,
        initial_bias=-1., output='Softplus(beta=5)', loss_weights=WEIGHTS,
        train_counts=train_counts, monitor_counts=monitor_counts,
        fixed_monitor_seed=MONITOR_SEED, max_updates=max_updates,
        monitor_every=monitor_every, resample_every=resample_every,
        min_updates=min_updates, stop_patience=stop_patience,
        selection='lowest fixed independent weighted physics monitor',
        fem_data_used_for_training=False, smoke=smoke)
    guarded_manifest(run_dir, manifest)
    completed_run = run_dir / 'training_summary.json'
    if completed_run.exists():
        if not (run_dir/'best_model.pt').exists():
            raise RuntimeError('Training summary exists but best checkpoint is missing')
        return json.loads(completed_run.read_text())
    reseed(seed)
    model = make_model(candidate, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=candidate.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,
        mode='min', factor=SCHEDULER['factor'], patience=SCHEDULER['patience'],
        threshold=SCHEDULER['threshold'], threshold_mode='rel',
        min_lr=SCHEDULER['min_lr'])
    generator = make_datagen(seed, train_counts)
    monitor_gen = make_datagen(MONITOR_SEED, monitor_counts)
    monitor_points, monitor_hash = create_cloud(monitor_gen, device)
    # Start each seeded sampling stream from its first point cloud.
    points, cloud_hash = create_cloud(generator,device)
    start_epoch = 0
    best_epoch = 0
    best_value = math.inf
    significant_best = math.inf
    stale_checks = 0
    previous_wall = 0.
    monitor_rows = []
    cloud_rows = []
    ## Restore a previous run
    latest = run_dir / 'latest_state.pt'
    if latest.exists():
        checkpoint = torch.load(latest,map_location='cpu',weights_only=False)
        start_epoch=int(checkpoint['epoch'])
        if checkpoint.get('lr_mode') != lr_mode:
            raise RuntimeError('Checkpoint learning-rate mode disagrees with run config')
        if start_epoch % monitor_every:
            raise RuntimeError('Interrupted checkpoint is not at a monitor boundary')
        nclouds=1+(max(start_epoch,1)-1)//resample_every
        # Seeded resampling must be reproduced to preserve the exact training cloud.
        cloud_rows=[]
        for idx in range(nclouds):
            if idx:
                points, cloud_hash = create_cloud(generator,device)
            cloud_rows.append(dict(cloud_index=idx, first_epoch=1+idx*resample_every,
                                   sha256=cloud_hash))
        if cloud_hash != checkpoint['cloud_hash'] or monitor_hash != checkpoint['monitor_hash']:
            raise RuntimeError('Data stream mismatch on resume')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        # The optimizer state is normally already stored on target GPU by load_state_dict.
        scheduler.load_state_dict(checkpoint['scheduler'])
        best_epoch = int(checkpoint['best_epoch'])
        best_value = float(checkpoint['best_monitor'])
        significant_best=float(checkpoint['best_significant'])
        stale_checks=int(checkpoint['stale_checks'])
        previous_wall=float(checkpoint['training_seconds'])
        monitor_rows=checkpoint['monitor_rows']
        log(f'RESUME {candidate.key} seed={seed} from update {start_epoch}')
    else:
        cloud_rows=[dict(cloud_index=0,first_epoch=1,sha256=cloud_hash)]
        initial_components,initial_monitor=monitor_components(model,physics,monitor_points)
        if not math.isfinite(initial_monitor):
            raise FloatingPointError('Nonfinite monitor before training')
        best_value=significant_best=initial_monitor
        monitor_rows=[dict(epoch=0,train_weighted=math.nan,monitor_weighted=initial_monitor,
            **{'monitor_'+name:initial_components[name] for name in GROUPS},
            learning_rate_before=candidate.lr,learning_rate_after=candidate.lr)]
        atomic_torch(run_dir/'best_model.pt',dict(model_state_dict={k:v.detach().cpu().clone()
            for k,v in model.state_dict().items()},best_epoch=0,
            best_monitor_total=initial_monitor, monitor_hash=monitor_hash,
            architecture=candidate.layers,seed=seed))
    total_samples=sum(len(x) for x in points.values())
    if not smoke and total_samples!=73000:
        raise AssertionError(f'Unexpected training cloud count: {total_samples}')
    total_mon=sum(len(x) for x in monitor_points.values())
    if verbose:
        log(f'{candidate.key} seed={seed} points(train,monitor)=({total_samples},{total_mon}) '
            f'params={sum(p.numel() for p in model.parameters())} device={device} '
            f'lr_mode={lr_mode} max_updates={max_updates}')
    ## Adam training
    t0=time.perf_counter()
    last_epoch=start_epoch
    reason='max_updates'
    try:
        for epoch in range(start_epoch+1,max_updates+1):
            if epoch>1 and (epoch-1)%resample_every==0:
                points,cloud_hash=create_cloud(generator,device)
                cloud_rows.append(dict(cloud_index=len(cloud_rows),first_epoch=epoch,
                                       sha256=cloud_hash))
            optimizer.zero_grad(set_to_none=True)
            components=physics.loss_components(model,points['pde'],points['initial'],
                                              points['bottom'],points['sides'],points['top'])
            loss=physics.weighted_loss(components,WEIGHTS)
            if not bool(torch.isfinite(loss).item()):
                reason='nonfinite_training_loss'
                raise FloatingPointError(f'Nonfinite training loss at update {epoch}')
            loss.backward()
            optimizer.step()
            last_epoch=epoch
            if epoch%monitor_every==0:
                mon,score=monitor_components(model,physics,monitor_points)
                if not math.isfinite(score):
                    reason='nonfinite_monitor'
                    raise FloatingPointError(f'Nonfinite monitor at update {epoch}')
                lr_before=float(optimizer.param_groups[0]['lr'])
                scheduler.step(score)
                lr_after=float(optimizer.param_groups[0]['lr'])
                row=dict(epoch=epoch,train_weighted=float(loss.detach().item()),
                         monitor_weighted=score,
                         **{'monitor_'+name:mon[name] for name in GROUPS},
                         learning_rate_before=lr_before,learning_rate_after=lr_after)
                monitor_rows.append(row)
                if score < best_value:
                    best_value=score
                    best_epoch=epoch
                    atomic_torch(run_dir/'best_model.pt',dict(
                        model_state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                        best_epoch=epoch,best_monitor_total=score,monitor_components=mon,
                        monitor_hash=monitor_hash,architecture=candidate.layers,seed=seed))
                if score < significant_best*(1.-STOP_REL_GAIN):
                    significant_best=score
                    stale_checks=0
                else:
                    stale_checks+=1
                cumulative=previous_wall + time.perf_counter()-t0
                atomic_torch(latest,dict(epoch=epoch,
                    model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    lr_mode=lr_mode,
                    cloud_hash=cloud_hash,monitor_hash=monitor_hash,
                    best_epoch=best_epoch,best_monitor=best_value,
                    best_significant=significant_best,stale_checks=stale_checks,
                    training_seconds=cumulative,monitor_rows=monitor_rows))
                save_table(run_dir/'monitor_trajectory.csv',monitor_rows)
                save_table(run_dir/'collocation_refresh_log.csv',cloud_rows)
                if verbose:
                    log(f'{candidate.key}: {epoch:6d} train={row["train_weighted"]:.3e} '
                        f'monitor={score:.3e} best={best_value:.3e} '
                        f'LR {lr_before:.1e}->{lr_after:.1e}')
                if epoch>=min_updates and stale_checks>=stop_patience:
                    reason='independent_monitor_early_stop'
                    break
    except KeyboardInterrupt:
        log('Interrupted. Last complete independent-monitor checkpoint is resumable.')
        raise
    ## Save final model and training records
    wall=previous_wall+time.perf_counter()-t0
    # If interrupted at a non-monitor boundary, resume discards that partial work.
    atomic_torch(run_dir/'final_model.pt',dict(
        model_state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
        completed_updates=last_epoch,reason=reason))
    save_table(run_dir/'monitor_trajectory.csv',monitor_rows)
    save_table(run_dir/'collocation_refresh_log.csv',cloud_rows)
    meta=dict(completed_updates=last_epoch,selected_epoch=best_epoch,
        selected_monitor_weighted=best_value,
        training_seconds=wall,reason=reason,parameter_count=sum(p.numel() for p in model.parameters()),
        fixed_monitor_sha256=monitor_hash,train_points=total_samples,
        learning_rate_policy=lr_mode,max_updates=max_updates,
        scheduler_reductions=sum(
            (float(row['learning_rate_after']) < float(row['learning_rate_before']))
            for row in monitor_rows),
        monitor_points=total_mon,initial_lr=candidate.lr,
        last_lr=float(optimizer.param_groups[0]['lr']))
    atomic_json(run_dir/'training_summary.json',meta)
    del model, optimizer,points,monitor_points
    gc.collect()
    if device.type=='cuda': torch.cuda.empty_cache()
    return meta

## Command-line interface

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    device = torch.device(args.device)
    candidate = Candidate()
    run_dir = OUTPUT_ROOT / f'seed_{args.seed}'
    physics = make_physics(device)
    train(run_dir, candidate, args.seed, device, physics, source_hashes())


if __name__ == '__main__':
    main()
