"""Generate standalone thermal predictions from the released best checkpoint."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import torch

from thermal_vanilla_train import HERE, OUTPUT_ROOT, DEFAULT_SEED, make_physics, reseed
from thermal_vanilla_verify import (CHECKPOINT, load_model, predict_temperature,
                    temperature_snapshots)

DPI = 600


def plot_thermal_cycles(model, physics, output):
    """Temperature histories at fixed top-surface and subsurface probes."""
    times = np.linspace(0, 12, 1201)
    probes = [(10, 4, 4), (20, 4, 4), (30, 4, 4), (20, 4, 2)]
    history = [times]
    names = ['time_s']
    fig, ax = plt.subplots(figsize=(7, 4))
    for x, y, z in probes:
        points = np.column_stack((np.tile([x, y, z], (len(times), 1)), times))
        T = predict_temperature(model, physics, points)
        history.append(T)
        names.append(f'T_x{x}_y{y}_z{z}_K')
        ax.plot(times, T, label=f'x = {x}, z = {z} mm',
                linestyle='--' if z == 2 else '-')
    ax.axvline(physics.laser_stop, color='0.4', linestyle=':', label='Laser off')
    ax.set(xlabel='Time (s)', ylabel='Temperature (K)', xlim=(0, 12),
           title='Thermal cycles along the scan path (y = 4 mm)')
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(output / 'thermal_cycles.png', dpi=DPI)
    plt.close(fig)
    np.savetxt(output / 'thermal_cycles.csv', np.column_stack(history),
               delimiter=',', header=','.join(names), comments='')


def plot_longitudinal_section(model, physics, output):
    """Temperature through the thickness along the laser scan centerline."""
    t, y = 1.5, 4.
    x, z = np.meshgrid(np.linspace(0, 40, 401), np.linspace(0, 4, 81))
    points = np.column_stack((x.ravel(), np.full(x.size, y), z.ravel(),
                              np.full(x.size, t)))
    T = predict_temperature(model, physics, points).reshape(x.shape)
    fig, ax = plt.subplots(figsize=(8, 2.2))
    image = ax.pcolormesh(x, z, T, shading='auto')
    ax.set(xlabel='x (mm)', ylabel='z (mm)', xlim=(0, 40), ylim=(0, 4),
           title='Longitudinal section (y = 4 mm, t = 1.5 s)')
    ax.set_aspect('equal')
    cax = make_axes_locatable(ax).append_axes('right', size='2.5%', pad=0.15)
    fig.colorbar(image, cax=cax, label='Temperature (K)', ticks=MaxNLocator(3))
    fig.tight_layout()
    fig.savefig(output / 'longitudinal_temperature.png', dpi=DPI)
    plt.close(fig)


def plot_temperature_snapshots(model, physics, output):
    """Plot the three visible faces of the substrate at five time instances."""
    snapshots = list(temperature_snapshots(model, physics))
    # Use one scale for every panel, spanning all predicted temperatures.
    vmin = min(298., min(float(T.min()) for _, _, _, _, T in snapshots))
    vmax = max(float(T.max()) for _, _, _, _, T in snapshots)
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap('turbo')
    fig = plt.figure(figsize=(18, 3.2), layout='constrained')
    grid = fig.add_gridspec(1, len(snapshots) + 1,
                            width_ratios=[1] * len(snapshots) + [0.045])

    for i, (t, x, y, z, T) in enumerate(snapshots):
        ax = fig.add_subplot(grid[0, i], projection='3d')
        # Top, front and left faces, consistent with the viewing direction.
        for face in (np.s_[:, :, -1], np.s_[:, 0, :], np.s_[0, :, :]):
            values = T[face]
            colors = cmap(norm(0.25 * (values[:-1, :-1] + values[1:, :-1]
                                      + values[:-1, 1:] + values[1:, 1:])))
            ax.plot_surface(x[face], y[face], z[face], facecolors=colors,
                            rstride=1, cstride=1, shade=False,
                            linewidth=0, antialiased=False)
        ax.set(xlim=(0, 40), ylim=(0, 8), zlim=(0, 4),
               xticks=[0, 20, 40], yticks=[8], zticks=[4],
               title=fr'$t = {t:.1f}$ s')
        ax.set_box_aspect((40, 8, 4), zoom=0.87)
        ax.set_proj_type('ortho')
        ax.view_init(elev=28, azim=-125)
        ax.grid(False)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_visible(False)
        ax.tick_params(labelsize=7, pad=0)
        ax.text2D(0.54, 0.29, 'X (mm)', transform=ax.transAxes,
                  fontsize=8, ha='center')
        ax.text2D(0.12, 0.24, 'Y (mm)', transform=ax.transAxes,
                  fontsize=8, ha='center')
        ax.text2D(0.005, 0.44, 'Z (mm)', transform=ax.transAxes,
                  fontsize=8, rotation=90, va='center')

    cax = fig.add_subplot(grid[0, -1])
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                 label='Temperature (K)', ticks=MaxNLocator(6))
    fig.savefig(output / 'temperature_snapshots.png', dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    reseed(DEFAULT_SEED)
    model, _ = load_model(args.checkpoint, device)
    physics = make_physics(device)
    output = OUTPUT_ROOT / 'plots'
    output.mkdir(parents=True, exist_ok=True)
    plot_thermal_cycles(model, physics, output)
    plot_longitudinal_section(model, physics, output)
    plot_temperature_snapshots(model, physics, output)
    print(f'Plots and probe histories saved to {output}')


if __name__ == '__main__':
    main()
