"""Plot saved MCR convergence and displacement fields without history replay."""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch

import mcr_refinement as mcr
from mcr_verify import load_coefficients

sys.path.insert(0, str(mcr.ENERGY_DIR))
from mechanics_energy_verify import SavedModel
from mechanics_energy_plot import surface_grid


## Convergence plots

def save(fig, path):
    fig.savefig(path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', path)


def convergence_plots(run_dir, output):
    with (run_dir / 'MCR_newton.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    it = [int(r['iteration']) for r in rows]
    for key, label, filename in (
        ('potential_mJ', 'Incremental potential (mJ)', 'mcr_potential.png'),
        ('residual_N', 'Projected residual (N)', 'mcr_residual.png'),
    ):
        fig, ax = plt.subplots(figsize=(6.5, 3.5))
        ax.plot(it, [float(r[key]) for r in rows], marker='o', ms=3, lw=1)
        if key == 'residual_N':
            ax.set_yscale('log')
            ax.axhline(float(rows[0]['tolerance_N']), color='0.5', ls='--', label='Tolerance')
            ax.legend(frameon=False)
        ax.set(xlabel='MCR iteration', ylabel=label)
        ax.grid(alpha=.2)
        save(fig, output / filename)


## Displacement plots

def snapshot(xyz, u, field, scale, title, label, path):
    magnitude = np.linalg.norm(field, axis=-1).mean(axis=1)*1e6
    deformed = (xyz+scale*u)*1000
    undeformed = xyz*1000
    norm = colors.Normalize(0, max(float(magnitude.max()), 1e-12))
    cmap = plt.get_cmap('viridis')
    fig = plt.figure(figsize=(8, 4.2))
    ax = fig.add_subplot(111, projection='3d')
    ax.add_collection3d(Poly3DCollection(deformed, facecolors=cmap(norm(magnitude)), edgecolors='none'))
    dims = mcr.DIMS*1000
    for axis in range(3):
        i, j = [k for k in range(3) if k != axis]
        for a in (0., dims[i]):
            for b in (0., dims[j]):
                p = np.zeros((2,3))
                p[:,axis], p[:,i], p[:,j] = [0.,dims[axis]], a, b
                ax.plot(*p.T, color='0.45', ls='--', lw=.6)
    bounds = np.concatenate((deformed.reshape(-1,3), undeformed.reshape(-1,3)))
    lo, hi = bounds.min(0), bounds.max(0)
    pad = .04*max(hi-lo)
    ax.set_xlim(lo[0]-pad, hi[0]+pad)
    ax.set_ylim(lo[1]-pad, hi[1]+pad)
    ax.set_zlim(lo[2]-pad, hi[2]+pad)
    ax.set_box_aspect(hi-lo+2*pad)
    ax.view_init(elev=24, azim=-63)
    ax.set(xlabel='x (mm)', ylabel='y (mm)', zlabel='z (mm)', title=f'{title} (deformation scale {scale:g}x)')
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=.65, pad=.08, label=label)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=mcr.BEST_RUN)
    parser.add_argument('--energy-run', type=Path, default=mcr.BEST_ENERGY)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--scale', type=float, default=20.)
    args = parser.parse_args()
    if args.scale < 0:
        parser.error('Scale must be nonnegative')
    torch.set_num_threads(1)
    output = mcr.LOCAL_RUNS / 'plots' / ('best_run' if args.run_dir.resolve() == mcr.BEST_RUN.resolve() else args.run_dir.name)
    output.mkdir(parents=True, exist_ok=True)
    S, _, _ = mcr.make_space()
    a, _, _ = load_coefficients(args.run_dir, S)
    saved = SavedModel(args.energy_run, args.device)
    xyz = surface_grid()
    points = xyz.reshape(-1,3)
    base = saved.displacement(points, 401).reshape(xyz.shape)
    correction = S.at(a, points, need_strain=False)[0].reshape(xyz.shape)
    u = base+correction
    convergence_plots(args.run_dir, output)
    snapshot(xyz, u, u, args.scale, 'MCR refined displacement', 'Displacement magnitude (um)', output/'mcr_displacement.png')
    snapshot(xyz, u, correction, args.scale, 'MCR displacement correction', 'Correction magnitude (um)', output/'mcr_correction.png')


if __name__ == '__main__':
    main()
