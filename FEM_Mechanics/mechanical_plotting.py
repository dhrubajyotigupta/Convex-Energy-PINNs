"""Visualization of saved mechanical FEM results.

Generates transient displacement snapshots, released deformation, residual
von Mises stress, symmetry comparisons and solver timing plots. No FEM
simulations are performed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, cm

## 1. Plotting settings
ROOT = Path(__file__).resolve().parent
RUN = 'P2_80_I1_FULL'
TIMES = (0.5, 2.5, 4.5, 6.0, 12.0)
DPI = 600


def configure_style():
    plt.rcParams.update({
        'font.family': 'DejaVu Serif', 'font.size': 10,
        'axes.labelsize': 10, 'axes.titlesize': 12,
        'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white'
    })


def save_figure(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'[SAVE] {path}', flush=True)


## 2. Read the mechanical displacement fields

def structured_indices(xyz):
    # Recover the structured P2 nodal grid from the saved coordinates.
    indices = []
    shape = []
    for axis in range(3):
        knots, ids = np.unique(np.round(xyz[:, axis], 12), return_inverse=True)
        shape.append(len(knots))
        indices.append(ids)

    grid = np.full(shape, -1, dtype=int)
    grid[tuple(indices)] = np.arange(len(xyz))
    if grid.size != len(xyz) or np.any(grid < 0):
        raise RuntimeError('Incomplete structured P2 nodal grid')
    return grid


def read_displacement_snapshots(folder, xyz):
    # Select exact saved time levels, rather than interpolate in time.
    snapshots = {}
    for path in sorted((folder / 'history_snapshots').glob('level_*.h5')):
        with h5py.File(path, 'r') as h:
            t = float(h.attrs['time_s'])
            for target in TIMES:
                if np.isclose(t, target, rtol=0, atol=1e-9):
                    if target in snapshots:
                        raise RuntimeError(f'Duplicate snapshot at {target:g} s')
                    coords = h['displacement_dof_xyz_m'][:]
                    if coords.shape != xyz.shape or not np.allclose(
                            coords, xyz, rtol=0, atol=1e-12):
                        raise RuntimeError(f'Nodal coordinates differ: {path}')
                    snapshots[target] = h['u_dof_m'][:].reshape(-1, 3)
    missing = [t for t in TIMES if t not in snapshots]
    if missing:
        raise RuntimeError(f'Missing displacement snapshots: {missing}')
    return snapshots


## 3. Transient and released deformation

def draw_surfaces(ax, xyz, u, grid, norm, cmap, scale=0.0):
    # Coordinates in mm and displacement magnitude in micrometers.
    pos = (xyz + scale * u) * 1e3
    mag = np.linalg.norm(u, axis=1) * 1e6

    # Draw the top, front and end surfaces using the native P2 nodes.
    for ids in (grid[:, :, -1], grid[:, 0, :], grid[0, :, :]):
        p = pos[ids]
        values = mag[ids]
        # Average the four nodal magnitudes for each displayed surface patch.
        face_values = (values[:-1, :-1] + values[1:, :-1]
                       + values[:-1, 1:] + values[1:, 1:]) / 4
        ax.plot_surface(p[:, :, 0], p[:, :, 1], p[:, :, 2],
                        facecolors=cmap(norm(face_values)), rstride=1, cstride=1,
                        linewidth=0, antialiased=False, shade=False)

    ax.set_box_aspect((40, 18, 8))
    ax.view_init(elev=27, azim=-120)
    ax.set_proj_type('ortho')
    # Include both the original substrate and the displayed deformation.
    bounds = np.vstack((xyz * 1e3, pos))
    ax.set_xlim(bounds[:, 0].min(), bounds[:, 0].max())
    ax.set_ylim(bounds[:, 1].min(), bounds[:, 1].max())
    ax.set_zlim(bounds[:, 2].min(), bounds[:, 2].max())
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.grid(False)


def plot_displacement_snapshots(xyz, snapshots, grid, out):
    # Use the same displacement color scale at every time.
    vmax = max(np.linalg.norm(u, axis=1).max() for u in snapshots.values()) * 1e6
    norm = colors.Normalize(0, max(vmax, 1e-12))
    cmap = plt.get_cmap('turbo')
    fig = plt.figure(figsize=(20, 4.5))
    for i, t in enumerate(TIMES):
        ax = fig.add_subplot(1, len(TIMES), i + 1, projection='3d')
        draw_surfaces(ax, xyz, snapshots[t], grid, norm, cmap)
        ax.set_title(f't = {t:g} s')

    fig.subplots_adjust(left=.02, right=.90, wspace=.12)
    cax = fig.add_axes([.93, .22, .012, .57])
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                 label='Displacement magnitude (um)')
    save_figure(fig, out / 'FEM_displacement_snapshots.png')


def plot_released_deformation(xyz, u, grid, out, scale):
    vmax = np.linalg.norm(u, axis=1).max() * 1e6
    norm = colors.Normalize(0, max(vmax, 1e-12))
    cmap = plt.get_cmap('turbo')
    fig = plt.figure(figsize=(8, 4.5))
    ax = fig.add_subplot(111, projection='3d')
    draw_surfaces(ax, xyz, u, grid, norm, cmap, scale=scale)
    ax.set_title(f'Released deformation (scale factor = {scale:g})')
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                 shrink=.7, pad=.12, label='Displacement magnitude (um)')
    save_figure(fig, out / 'FEM_released_deformation.png')


## 4. Residual stress at native quadrature points

def plot_residual_stress(qxyz, stress, out):
    # Kelvin shear components already include the sqrt(2) factors.
    # The Euclidean norm of the deviatoric Kelvin vector gives s:s.
    dev = stress.copy()
    dev[:, :3] -= stress[:, :3].mean(axis=1, keepdims=True)
    von_mises = np.sqrt(1.5 * np.sum(dev**2, axis=1)) / 1e6  # MPa

    # Use the native quadrature layer nearest the longitudinal midplane.
    # This avoids extrapolating discontinuous stresses to the surface nodes.
    y = np.round(qxyz[:, 1], 12)
    layers = np.unique(y)
    midplane = 0.004
    layer = layers[np.argmin(np.abs(layers - midplane))]
    mask = y == layer
    q = qxyz[mask] * 1e3

    fig, ax = plt.subplots(figsize=(10, 3.2), layout='constrained')
    p = ax.scatter(q[:, 0], q[:, 2], c=von_mises[mask], s=4,
                   cmap='turbo', vmin=0, vmax=max(von_mises[mask].max(), 1e-12),
                   linewidths=0)
    ax.set_aspect('equal')
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 4)
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Z (mm)')
    ax.set_title(f'Residual stress at quadrature points, y = {layer * 1e3:.4f} mm')
    fig.colorbar(p, ax=ax, label='von Mises stress (MPa)')
    save_figure(fig, out / 'FEM_residual_stress.png')


def plot_fields(folder, out, scale):
    # All fields are read from the primary full-domain mechanical reference.
    with h5py.File(folder / 'final_fields.h5', 'r') as h:
        xyz = h['displacement_dof_xyz_m'][:]
        u = h['displacement_released_m'][:].reshape(-1, 3)
        qxyz = h['quadrature_xyz_m'][:]
        stress = h['stress_released_kelvin_Pa'][:]

    grid = structured_indices(xyz)
    snapshots = read_displacement_snapshots(folder, xyz)
    plot_displacement_snapshots(xyz, snapshots, grid, out)
    plot_released_deformation(xyz, u, grid, out, scale)
    plot_residual_stress(qxyz, stress, out)


## 5. Symmetry and computational time plots

def plot_symmetry(data_dir, out):
    disp = pd.read_csv(data_dir / 'displacement_3D_exact_dof_comparison.csv')
    final = pd.read_csv(data_dir / 'final_3D_quadrature_comparison.csv')
    final = final.set_index('field').loc[['stress', 'plastic_strain', 'kappa']]

    fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    axs[0].plot(disp['state'], disp['aligned_relative_RMS_percent'],
                'o-', color='#165e83')
    axs[0].tick_params(axis='x', rotation=45)
    axs[0].set_ylabel('Relative RMS difference (%)')
    axs[0].set_title('Half/full displacement comparison')
    axs[0].grid(alpha=.2)

    bars = axs[1].bar(['Stress', 'Plastic strain', 'Kappa'],
                      final['relative_RMS_percent'], color='#165e83')
    axs[1].bar_label(bars, fmt='%.3g%%', padding=3)
    axs[1].set_ylabel('Weighted relative RMS difference (%)')
    axs[1].set_title('Released quadrature fields')
    axs[1].margins(y=.2)
    save_figure(fig, out / 'FEM_symmetry_comparison.png')


def plot_computational_time(data_dir, out):
    summary = pd.read_csv(data_dir / 'run_summary.csv')
    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    # Report observed solver times, not estimated full-domain equivalents.
    bars = ax.bar(summary['run'], summary['solver_wall_h_excluding_setup'],
                  color='#165e83')
    ax.bar_label(bars, fmt='%.2f', padding=3)
    ax.set_ylabel('Solver time excluding setup (h)')
    ax.set_title('Mechanical FEM computational time')
    ax.tick_params(axis='x', rotation=20)
    ax.margins(y=.15)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    save_figure(fig, out / 'FEM_computational_time.png')


## 6. Main plotting routine

def main():
    parser = argparse.ArgumentParser(description='Visualization of mechanical FEM results')
    parser.add_argument('--base', type=Path,
                        default=ROOT.parent / '_local_runs/mechanical_fem',
                        help='Directory containing mechanical FEM simulation results')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'postprocessing',
                        help='Directory containing supplementary CSV files')
    parser.add_argument('--out', type=Path,
                        default=ROOT.parent / '_local_runs/mechanical_fem/figures')
    parser.add_argument('--deformation-scale', type=float, default=10.0)
    parser.add_argument('--no-snapshots', action='store_true',
                        help='Skip all field plots and use only supplementary CSV files')
    parser.add_argument('--no-summary-plots', action='store_true')
    args = parser.parse_args()
    if not np.isfinite(args.deformation_scale) or args.deformation_scale < 0:
        parser.error('Deformation scale must be finite and nonnegative')

    args.out.mkdir(parents=True, exist_ok=True)
    configure_style()

    if not args.no_snapshots:
        plot_fields(args.base / RUN, args.out, args.deformation_scale)
    if not args.no_summary_plots:
        plot_symmetry(args.data_dir, args.out)
        plot_computational_time(args.data_dir, args.out)

    print(f'Figure outputs saved in {args.out}', flush=True)


if __name__ == '__main__':
    main()
