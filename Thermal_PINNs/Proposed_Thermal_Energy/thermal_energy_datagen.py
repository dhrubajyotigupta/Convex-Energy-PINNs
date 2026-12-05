"""Spatial quadrature for the time-marching thermal energy PINN.

The volume and top surface are partitioned into two disjoint regions: a laser-affected region and its geometric complement.
Scrambled Sobol points are sampled independently in each region, with quadrature weights proportional to the corresponding geometric measure.

During cooling, the laser-affected region covers the entire scanned track.
Laser work is integrated separately using Gauss-Legendre quadrature over a source-following window. Its weights are normalizedb by the full top surface area.

Coordinates are nondimensionalized using the characteristic length.
Training quadrature is resampled through draw_id, while independent training and monitoring streams use disjoint Sobol seed namespaces.
"""
from __future__ import annotations
import numpy as np
import torch
from numpy.polynomial.legendre import leggauss


class Datagen:
    def __init__(self, *, seed=42, stream_id=0, lc_mm=1.5,
                 n_vol_hot=6000, n_vol_bg=6000,
                 n_top_hot=3000, n_top_bg=3000,
                 n_side=2000, n_bottom=1500,
                 laser_quad_order=16, laser_time_quad_order=4,
                 radius_mm=1.5, hot_xy_radius_factor=2.,
                 hot_depth_radius_factor=2., laser_window_mm=6.,
                 xmin=0., xmax=40., ymin=0., ymax=8., zmin=0., zmax=4.,
                 laser_start_x=5., laser_start_y=4., laser_speed=10.,
                 laser_stop=3.):
        self.seed = int(seed)
        # Explicit disjoint seed namespaces. 0 = training, 1 = monitor.
        # For all slab indices, draws, tags and base seeds, the two streams
        # cannot share a SobolEngine integer seed (training even, monitor odd).
        self.stream_id = int(stream_id)
        if self.stream_id not in (0, 1):
            raise ValueError('stream_id must be 0 (training) or 1 (monitor).')
        self.lc_mm = float(lc_mm)
        self.n_vol_hot = int(n_vol_hot)
        self.n_vol_bg = int(n_vol_bg)
        self.n_top_hot = int(n_top_hot)
        self.n_top_bg = int(n_top_bg)
        self.n_side = int(n_side)
        self.n_bottom = int(n_bottom)
        self.laser_quad_order = int(laser_quad_order)
        self.laser_time_quad_order = int(laser_time_quad_order)
        self.r = float(radius_mm)
        self.hot_xy_radius_factor = float(hot_xy_radius_factor)
        self.hot_depth_radius_factor = float(hot_depth_radius_factor)
        self.laser_window_mm = float(laser_window_mm)
        self.start_x, self.start_y = float(laser_start_x), float(laser_start_y)
        self.speed, self.stop = float(laser_speed), float(laser_stop)
        self.bounds = np.array([[xmin, xmax], [ymin, ymax], [zmin, zmax]], dtype=np.float64)
        if np.any(self.bounds[:, 1] <= self.bounds[:, 0]):
            raise ValueError('Each domain bound must have positive extent.')
        if any(n < 1 for n in (self.n_vol_hot, self.n_vol_bg,
                              self.n_top_hot, self.n_top_bg, self.n_side)):
            raise ValueError('All training quadrature counts must be >=1.')
        if self.n_bottom < 0 or self.laser_quad_order < 2:
            raise ValueError('Invalid bottom sample count or Gauss quadrature order.')
        if self.laser_time_quad_order != 4:
            raise ValueError('Laser time integration requires four-point Gauss quadrature.')
        self.V = float(np.prod(self.bounds[:, 1] - self.bounds[:, 0]))
        self.Atop = float(np.prod(self.bounds[:2, 1] - self.bounds[:2, 0]))
        self._gauss_x, self._gauss_w = leggauss(self.laser_quad_order)

    @staticmethod
    def _area(box):
        return float(np.prod(box[:, 1] - box[:, 0]))

    def _seed(self, step_index, draw_id, tag):
        # Every training seed is even and every monitor seed is odd.
        # This is an exact domain separation, not a probabilistic hash.
        # The modulo bounds the final SobolEngine seed to [0, 2**31-2].
        step_index, draw_id, tag = int(step_index), int(draw_id), int(tag)
        if step_index < 0 or draw_id < 0 or tag < 0:
            raise ValueError('Slab, draw, and quadrature tag must be nonnegative.')
        base = (self.seed + 10007*step_index + 1000003*draw_id
                + 137*tag) % 1073741823
        return int(2*base + self.stream_id)

    @staticmethod
    def _unit_sobol(n, dim, seed):
        engine = torch.quasirandom.SobolEngine(dimension=dim, scramble=True,
                                               seed=seed)
        return engine.draw(int(n)).cpu().numpy().astype(np.float64)

    def _sobol_box(self, n, box, seed):
        if n == 0:
            return np.empty((0, len(box)), dtype=np.float64)
        u = self._unit_sobol(n, len(box), seed)
        return box[:, 0] + u*(box[:, 1]-box[:, 0])

    def _sobol_complement(self, n, bounds, excluded, seed):
        """Uniform Sobol rejection samples on full-domain minus hot box."""
        engine = torch.quasirandom.SobolEngine(
            dimension=len(bounds), scramble=True, seed=seed)
        lo, widths = bounds[:, 0], bounds[:, 1]-bounds[:, 0]
        accepted, count = [], 0
        while count < n:
            need = n-count
            # Consecutive draws from ONE engine (no sequence restart).
            proposals = engine.draw(max(1024, int(np.ceil(1.35*need))))
            x = lo + proposals.numpy().astype(np.float64)*widths
            keep = ~np.all((x >= excluded[:, 0]) & (x <= excluded[:, 1]), axis=1)
            chosen = x[keep][:need]
            if len(chosen):
                accepted.append(chosen)
                count += len(chosen)
        return np.concatenate(accepted, axis=0)

    def _hot_box(self, t0, t1):
        pad = self.hot_xy_radius_factor * self.r
        y0 = max(self.bounds[1, 0], self.start_y-pad)
        y1 = min(self.bounds[1, 1], self.start_y+pad)
        if t0 < self.stop:
            # Include both beam endpoint locations within this slab.
            t_end = min(t1, self.stop)
            x0, x1 = self.start_x+self.speed*t0, self.start_x+self.speed*t_end
            xa = max(self.bounds[0, 0], min(x0, x1)-pad)
            xb = min(self.bounds[0, 1], max(x0, x1)+pad)
            zlo = max(self.bounds[2, 0],
                      self.bounds[2, 1]-self.hot_depth_radius_factor*self.r)
        else:
            # During cooling, keep the ENTIRE scanned track in the hot stratum.
            xa = max(self.bounds[0, 0], self.start_x-pad)
            xb = min(self.bounds[0, 1], self.start_x+self.speed*self.stop+pad)
            zlo = self.bounds[2, 0]
        return np.array([[xa, xb], [y0, y1],
                         [zlo, self.bounds[2, 1]]], dtype=np.float64)

    def _strata(self, bounds, hot, nhot, nbg, seed_hot, seed_bg):
        total = self._area(bounds)
        hot_area = self._area(hot)
        if not (0 < hot_area < total):
            raise ValueError(f'Invalid hot region fraction {hot_area/total:g}.')
        hot_points = self._sobol_box(nhot, hot, seed_hot)
        bg_points = self._sobol_complement(nbg, bounds, hot, seed_bg)
        hot_frac = hot_area/total
        weight = np.concatenate((
            np.full((nhot, 1), hot_frac/nhot, dtype=np.float64),
            np.full((nbg, 1), (1-hot_frac)/nbg, dtype=np.float64)))
        return np.concatenate((hot_points, bg_points), axis=0), weight

    def _laser_gauss(self, t0, t1):
        if t0 >= self.stop:
            return np.empty((0, 3)), np.empty((0, 1))
        t_end = min(t1, self.stop)
        xa, xb = self.start_x+self.speed*t0, self.start_x+self.speed*t_end
        half = .5*self.laser_window_mm
        box = np.array([
            [max(self.bounds[0,0], min(xa, xb)-half),
             min(self.bounds[0,1], max(xa, xb)+half)],
            [max(self.bounds[1,0], self.start_y-half),
             min(self.bounds[1,1], self.start_y+half)],
        ], dtype=np.float64)
        xi, wi = self._gauss_x, self._gauss_w
        x = .5*(box[0, 1]-box[0, 0])*xi+.5*sum(box[0])
        y = .5*(box[1, 1]-box[1, 0])*xi+.5*sum(box[1])
        wx = .5*(box[0, 1]-box[0, 0])*wi
        wy = .5*(box[1, 1]-box[1, 0])*wi
        X, Y = np.meshgrid(x, y, indexing='ij')
        W = np.outer(wx, wy).reshape(-1, 1)/self.Atop
        return np.column_stack([X.ravel(), Y.ravel(),
                                np.full(X.size, self.bounds[2,1])]), W

    def sample_step(self, step_index, t0, t1, *, draw_id=0,
                    dtype=torch.float32, device='cpu'):
        if not t0 < t1:
            raise ValueError('Slab must satisfy t0 < t1.')
        hot = self._hot_box(t0, t1)
        vol, vw = self._strata(self.bounds, hot,
                               self.n_vol_hot, self.n_vol_bg,
                               self._seed(step_index, draw_id, 1),
                               self._seed(step_index, draw_id, 2))
        topxy, tw = self._strata(self.bounds[:2], hot[:2],
                                 self.n_top_hot, self.n_top_bg,
                                 self._seed(step_index, draw_id, 3),
                                 self._seed(step_index, draw_id, 4))
        top = np.column_stack((topxy, np.full(len(topxy), self.bounds[2,1])))
        sides = {}
        for tag, (name, axis, value) in enumerate((
                ('x0', 0, self.bounds[0,0]), ('x1', 0, self.bounds[0,1]),
                ('y0', 1, self.bounds[1,0]), ('y1', 1, self.bounds[1,1]))):
            other = [i for i in range(3) if i != axis]
            positions = np.empty((self.n_side, 3), dtype=np.float64)
            positions[:, other] = self._sobol_box(
                self.n_side, self.bounds[other],
                self._seed(step_index, draw_id, 10+tag))
            positions[:, axis] = value
            sides[name] = positions
        laser_x, laser_w = self._laser_gauss(t0, t1)

        def pack(pts, weights=None):
            out = {'x': torch.as_tensor(pts/self.lc_mm, dtype=dtype, device=device)}
            if weights is not None:
                out['w'] = torch.as_tensor(weights, dtype=dtype, device=device)
            return out

        bottom = None
        if self.n_bottom:
            xy = self._sobol_box(self.n_bottom, self.bounds[:2],
                                 self._seed(step_index, draw_id, 30))
            bottom_x = np.column_stack((xy, np.full(len(xy), self.bounds[2,0])))
            bottom = pack(bottom_x, np.full((self.n_bottom, 1), 1./self.n_bottom))
        result = {'volume': pack(vol, vw), 'top': pack(top, tw),
                  'sides': {k: pack(v) for k,v in sides.items()},
                  'laser': pack(laser_x, laser_w), 'bottom': bottom}
        if not np.isclose(float(result['volume']['w'].sum()), 1., atol=2e-6):
            raise AssertionError('Volume quadrature does not integrate 1.')
        if not np.isclose(float(result['top']['w'].sum()), 1., atol=2e-6):
            raise AssertionError('Top quadrature does not integrate 1.')
        return result