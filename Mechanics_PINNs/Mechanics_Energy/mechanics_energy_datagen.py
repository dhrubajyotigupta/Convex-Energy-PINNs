"""Spatial quadrature and independent monitoring points for the Mechanical Energy PINN.
The domain is divided into three volume regions with different sampling densities. Quadrature weights are determined by the physical volume of each region.
Boundary points are used for independent traction and displacement checks. All coordinates are in meters."""
from __future__ import annotations
import numpy as np

## Domain and sampling regions
DIMS = np.array([0.040, 0.008, 0.004], dtype=float)
VOLUME_M3 = float(np.prod(DIMS))
HOT_LO = np.array([0.003, 0.002, 0.0035])
HOT_HI = np.array([0.037, 0.006, 0.0040])
MID_LO = np.array([0.003, 0.0015, 0.0025])
MID_HI = np.array([0.037, 0.0065, 0.0035])
VOLS = ('vol_outside', 'vol_hot', 'vol_mid')
TOPS = ('top_outside', 'top_hot')
SIDES = ('xmin', 'xmax', 'ymin', 'ymax')
FACES = (*TOPS, *SIDES)
NORMALS = {'top_outside': (2, 1), 'top_hot': (2, 1),
           'xmin': (0, -1), 'xmax': (0, 1),
           'ymin': (1, -1), 'ymax': (1, 1)}

## Base sampling counts
DEFAULT_COUNTS = dict(vol_outside=1200, vol_hot=1600, vol_mid=800,
                      top_outside=500, top_hot=800,
                      xmin=180, xmax=180, ymin=180, ymax=180, bottom=128)
MONITOR_COUNTS = dict(vol_outside=400, vol_hot=400, vol_mid=240,
                      top_outside=200, top_hot=240,
                      xmin=100, xmax=100, ymin=100, ymax=100, bottom=64)

## Spatial sampling
def _inside(x, lo, hi):
    return np.all((x >= lo) & (x <= hi), axis=-1)


def _uniform(n, lo, hi, rng):
    return lo + (hi - lo) * rng.random((n, 3))


def _outside(n, rng):
    parts, total = [], 0
    while total < n:
        candidates = _uniform(max(64, int((n-total)*1.4)), np.zeros(3), DIMS, rng)
        good = candidates[~(_inside(candidates, HOT_LO, HOT_HI) |
                            _inside(candidates, MID_LO, MID_HI))]
        if len(good):
            accepted = good[:n-total]
            parts.append(accepted)
            total += len(accepted)
    return np.concatenate(parts)


def _boundary(n, axis, value, rng, lo=None, hi=None):
    lo = np.zeros(3) if lo is None else np.asarray(lo, dtype=float)
    hi = DIMS.copy() if hi is None else np.asarray(hi, dtype=float)
    x = _uniform(n, lo, hi, rng)
    x[:, axis] = value
    return x


def _top_other(n, rng):
    parts, total = [], 0
    while total < n:
        candidates = _boundary(max(64, int((n-total)*1.9)), 2, DIMS[2], rng)
        good = candidates[~_inside(candidates, HOT_LO, HOT_HI)]
        if len(good):
            accepted = good[:n-total]
            parts.append(accepted)
            total += len(accepted)
    return np.concatenate(parts)

## Quadrature and monitoring points
def generate_points(seed=42, counts=None):
    """Generate fixed spatial points and physical volume and area fractions.
    Volume points are used for energy integration. Boundary points are used for independent diagnostics."""
    cfg = dict(DEFAULT_COUNTS)
    if counts is not None:
        cfg.update(counts)
    if set(cfg) != set(DEFAULT_COUNTS) or any(int(v) < 1 for v in cfg.values()):
        raise ValueError('Every required family must have a positive number of points')
    names = list(DEFAULT_COUNTS)
    streams = np.random.SeedSequence(int(seed)).spawn(len(names))
    rng = dict(zip(names, [np.random.default_rng(s) for s in streams]))
    xyz = {
        'vol_outside': _outside(cfg['vol_outside'], rng['vol_outside']),
        'vol_hot': _uniform(cfg['vol_hot'], HOT_LO, HOT_HI, rng['vol_hot']),
        'vol_mid': _uniform(cfg['vol_mid'], MID_LO, MID_HI, rng['vol_mid']),
        'top_outside': _top_other(cfg['top_outside'], rng['top_outside']),
        'top_hot': _boundary(cfg['top_hot'], 2, DIMS[2], rng['top_hot'], HOT_LO, HOT_HI),
        'xmin': _boundary(cfg['xmin'], 0, 0., rng['xmin']),
        'xmax': _boundary(cfg['xmax'], 0, DIMS[0], rng['xmax']),
        'ymin': _boundary(cfg['ymin'], 1, 0., rng['ymin']),
        'ymax': _boundary(cfg['ymax'], 1, DIMS[1], rng['ymax']),
        'bottom': _boundary(cfg['bottom'], 2, 0., rng['bottom']),
    }
    hotvol = np.prod(HOT_HI-HOT_LO) / VOLUME_M3
    midvol = np.prod(MID_HI-MID_LO) / VOLUME_M3
    hotarea = np.prod((HOT_HI-HOT_LO)[:2]) / np.prod(DIMS[:2])
    sidearea = {k: (DIMS[1]*DIMS[2] if k.startswith('x') else DIMS[0]*DIMS[2])
                for k in SIDES}
    surface = sum(sidearea.values())
    masses = {'vol_hot': float(hotvol), 'vol_mid': float(midvol),
              'vol_outside': float(1.-hotvol-midvol),
              'top_hot': float(hotarea), 'top_outside': float(1.-hotarea),
              **{k: float(v/surface) for k,v in sidearea.items()}}
    assert abs(sum(masses[k] for k in VOLS) - 1.) < 1e-12
    return xyz, masses

def uniform_volume(n, seed):
    return np.random.default_rng(int(seed)).random((int(n), 3)) * DIMS
