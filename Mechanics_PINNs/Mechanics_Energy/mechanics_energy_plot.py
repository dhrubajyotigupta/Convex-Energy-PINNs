"""Plot independent monitor energies and 3D displacement of the saved model."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch

from mechanics_energy_verify import BEST_RUN, SavedModel, stage_name, train

DPI = 600


## Basic training and displacement plots

def save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', path)


def monitor_plot(run_dir, output):
    with (run_dir / 'increment_metrics.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    stages = np.arange(1, len(rows) + 1)
    start = np.array([float(r['monitor_start_J']) for r in rows])
    best = np.array([float(r['monitor_best_J']) for r in rows])
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.plot(stages, start, label='Before optimization', lw=1)
    ax.plot(stages, best, label='Selected network', lw=1)
    ax.axvline(381, color='0.5', ls='--', lw=0.8)
    ax.set(xlabel='Mechanical increment', ylabel='Monitor potential (J)')
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    save(fig, output / 'monitor_potential.png')


def probe_plot(saved, output):
    # Three points on the top centerline; the same coordinates at every stage.
    probes = np.array([[0.01, 0.004, 0.004], [0.02, 0.004, 0.004], [0.03, 0.004, 0.004]])
    stages = np.arange(402)
    u = np.stack([saved.displacement(probes, int(s)) for s in stages]) * 1e6
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    for j, x in enumerate(probes[:, 0]):
        ax.plot(stages, u[:, j, 2], label=f'x = {x * 1000:g} mm', lw=1)
    ax.axvline(381, color='0.5', ls='--', lw=0.8)
    ax.set(xlabel='Mechanical increment', ylabel='Vertical displacement (um)')
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    save(fig, output / 'probe_displacement.png')


## Three-dimensional displacement snapshots

def surface_grid():
    # Quadrilateral faces on the six surfaces of the original rectangular domain.
    dims = train.DIMS
    counts = (81, 17, 9)
    vertices = []
    for axis in range(3):
        i, j = [k for k in range(3) if k != axis]
        a, b = np.meshgrid(np.linspace(0, dims[i], counts[i]),
                           np.linspace(0, dims[j], counts[j]), indexing='ij')
        for side in (0., dims[axis]):
            xyz = np.zeros((*a.shape, 3))
            xyz[..., axis], xyz[..., i], xyz[..., j] = side, a, b
            faces = np.stack((xyz[:-1, :-1], xyz[1:, :-1],
                              xyz[1:, 1:], xyz[:-1, 1:]), axis=2)
            vertices.append(faces.reshape(-1, 4, 3))
    return np.concatenate(vertices)


def snapshot_plot(saved, stage, scale, output):
    xyz = surface_grid()
    u = saved.displacement(xyz.reshape(-1, 3), stage).reshape(xyz.shape)
    magnitude = np.linalg.norm(u, axis=-1).mean(axis=1) * 1e6
    deformed = (xyz + scale * u) * 1000
    undeformed = xyz * 1000
    norm = colors.Normalize(vmin=0, vmax=max(float(magnitude.max()), 1e-12))
    cmap = plt.get_cmap('viridis')
    fig = plt.figure(figsize=(8, 4.2))
    ax = fig.add_subplot(111, projection='3d')
    collection = Poly3DCollection(deformed, facecolors=cmap(norm(magnitude)),
                                  edgecolors='none', linewidths=0)
    ax.add_collection3d(collection)
    # Dashed outline of the undeformed domain.
    dims = train.DIMS * 1000
    for axis in range(3):
        i, j = [k for k in range(3) if k != axis]
        for a in (0., dims[i]):
            for b in (0., dims[j]):
                p = np.zeros((2, 3))
                p[:, axis] = [0., dims[axis]]
                p[:, i], p[:, j] = a, b
                ax.plot(*p.T, color='0.45', ls='--', lw=0.6)
    bounds = np.concatenate((deformed.reshape(-1, 3), undeformed.reshape(-1, 3)))
    lo, hi = bounds.min(axis=0), bounds.max(axis=0)
    span = hi - lo
    pad = 0.04 * max(span)
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_zlim(lo[2] - pad, hi[2] + pad)
    ax.set_box_aspect(span + 2 * pad)
    ax.view_init(elev=24, azim=-63)
    ax.set(xlabel='x (mm)', ylabel='y (mm)', zlabel='z (mm)')
    if stage <= 380:
        title = f'Clamped, t = {saved.times[stage]:g} s'
    elif stage == 381:
        title = 'Ambient closure, clamped'
    else:
        title = f'Clamp release {(stage - 381) * 5}%'
    ax.set_title(f'{title} (deformation scale {scale:g}x)')
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                 shrink=0.65, pad=0.08, label='Displacement magnitude (um)')
    save(fig, output / f'displacement_{stage_name(stage)}.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=BEST_RUN)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--scale', type=float, default=20., help='Visual deformation magnification')
    parser.add_argument('--stages', type=int, nargs='+', default=[240, 381, 401],
                        help='Snapshot stages (0-401)')
    args = parser.parse_args()
    if args.scale < 0 or any(not 0 <= s <= 401 for s in args.stages):
        parser.error('Scale must be nonnegative and stages must be between 0 and 401')
    torch.set_num_threads(1)
    saved = SavedModel(args.run_dir, args.device)
    output = train.LOCAL_RUNS / 'plots' / ('best_run' if args.run_dir.resolve() == BEST_RUN.resolve() else args.run_dir.name)
    output.mkdir(parents=True, exist_ok=True)
    monitor_plot(args.run_dir, output)
    probe_plot(saved, output)
    for stage in args.stages:
        snapshot_plot(saved, stage, args.scale, output)


if __name__ == '__main__':
    main()
