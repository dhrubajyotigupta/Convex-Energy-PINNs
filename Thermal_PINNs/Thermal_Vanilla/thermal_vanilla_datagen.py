"""Collocation-point generation for the strong-form Vanilla thermal PINN.

The domain is [0, 40] x [0, 8] x [0, 4] mm over 0-12 s.
The laser follows (5 + 10*t, 4) mm and is active for t < 3 s.

Latin hypercube sampling is used throughout the domain, with additional points near the moving laser, thermal wake, startup and cooling regions.
Additional top boundary points resolve the laser shutdown.

All returned coordinates are in millimeters and seconds.
The point sets are unweighted collocation samples.
"""

import numpy as np
import torch


class Datagen:
    """Generate interior, initial and boundary collocation points.
    Point counts are specified per sampling call, with n_bc referring to the count per boundary face. Independent seeded random streams are maintained for the five point families.
    Training-specific point counts are supplied by train.py.
    """

    def __init__(
        self,
        x_min=0.0, x_max=40.0,
        y_min=0.0, y_max=8.0,
        z_min=0.0, z_max=4.0,
        t_min=0.0, t_max=12.0,
        xstart=5.0, ystart=4.0,
        xvel=10.0, yvel=0.0,
        laser_stop=3.0,
        beam_radius=1.5,
        n_coll=4_500,                # Global 0-12 s PDE LHS
        n_coll_laser=2_200,          # Moving laser PDE points (0-3 s)
        n_coll_laser_early=500,      # Additional laser PDE points (0-0.5 s)
        n_coll_wake=1_600,           # Already scanned track while laser is on
        n_coll_cooling=900,         # Entire 3-12 s cooling track
        n_coll_cooling_early=1_500, # 3-3.5 s cooling track
        n_coll_cooling_mid=800,     # 3.5-5 s cooling track
        n_bc=600,                   # Per EACH of six boundary faces
        n_ic=1_200,                # Global initial-condition samples
        n_ic_local=1_500,          # Extra initial points near (5,4,4) mm
        n_top_laser=1_800,         # Laser-on top boundary
        n_top_laser_early=400,     # Startup top boundary
        n_top_wake=900,            # Trailing wake on top during scanning
        n_top_cooling=600,         # General cooling-track top boundary
        n_top_shutdown_before=300, # 2.85-3 s top laser-on samples
        n_top_shutdown_after=300,  # 3-3.15 s top laser-off samples
        early_time_end=0.5,
        cooling_early_end=3.5,
        cooling_mid_end=5.0,
        shutdown_half_window_s=0.15,
        laser_window_radii=2.0,
        laser_pde_depth=2.0,
        ic_local_depth=2.0,
        wake_x_half_width=1.5,
        seed=42,
        method="LHS",
        dtype=None):

        ## Geometry and process parameters
        self.xmin, self.xmax = float(x_min), float(x_max)
        self.ymin, self.ymax = float(y_min), float(y_max)
        self.zmin, self.zmax = float(z_min), float(z_max)
        self.tmin, self.tmax = float(t_min), float(t_max)
        self.xstart, self.ystart = float(xstart), float(ystart)
        self.xvel, self.yvel = float(xvel), float(yvel)
        self.laser_stop = float(laser_stop)
        self.beam_radius = float(beam_radius)
        self.early_time_end = float(early_time_end)
        self.cooling_early_end = float(cooling_early_end)
        self.cooling_mid_end = float(cooling_mid_end)
        self.shutdown_half_window_s = float(shutdown_half_window_s)
        self.ic_local_depth = float(ic_local_depth)
        self.wake_x_half_width = float(wake_x_half_width)

        # Laser enrichment near the top and cooling enrichment over the full depth.
        self.laser_half_width = float(laser_window_radii) * self.beam_radius

        # Laser enrichment near the top and cooling enrichment over the full depth.
        self.laser_pde_depth = float(laser_pde_depth)
        self.cooling_pde_depth = self.zmax - self.zmin

        ## Collocation point counts
        self.ncoll = int(n_coll)
        self.ncoll_laser = int(n_coll_laser)
        self.ncoll_laser_early = int(n_coll_laser_early)
        self.ncoll_wake = int(n_coll_wake)
        self.ncoll_cooling = int(n_coll_cooling)
        self.ncoll_cooling_early = int(n_coll_cooling_early)
        self.ncoll_cooling_mid = int(n_coll_cooling_mid)
        self.nbc = int(n_bc)
        self.nic = int(n_ic)
        self.nic_local = int(n_ic_local)
        self.ntop_laser = int(n_top_laser)
        self.ntop_laser_early = int(n_top_laser_early)
        self.ntop_wake = int(n_top_wake)
        self.ntop_cooling = int(n_top_cooling)
        self.ntop_shutdown_before = int(n_top_shutdown_before)
        self.ntop_shutdown_after = int(n_top_shutdown_after)

        self.method = method.upper()
        self.dtype = torch.get_default_dtype() if dtype is None else dtype

        ## Parameter checks
        if not (self.xmin < self.xmax and self.ymin < self.ymax
                and self.zmin < self.zmax and self.tmin < self.laser_stop < self.tmax):
            raise ValueError("Require positive spatial dimensions and tmin < laser_stop < tmax.")
        if not (self.tmin < self.early_time_end <= self.laser_stop):
            raise ValueError("early_time_end must be in (tmin, laser_stop].")
        if self.beam_radius <= 0 or self.laser_half_width <= 0:
            raise ValueError("Beam radius and laser window must be positive.")
        if not (0 < self.laser_pde_depth <= self.zmax - self.zmin):
            raise ValueError("laser_pde_depth must be within the substrate thickness.")
        if not (self.laser_stop < self.cooling_early_end < self.cooling_mid_end <= self.tmax):
            raise ValueError("Require laser_stop < cooling_early_end < cooling_mid_end <= tmax.")
        if not (0.0 < self.shutdown_half_window_s <= min(
                self.laser_stop - self.tmin, self.tmax - self.laser_stop)):
            raise ValueError("Invalid shutdown_half_window_s.")
        if not (0.0 < self.ic_local_depth <= self.zmax - self.zmin):
            raise ValueError("ic_local_depth must fit within the substrate.")
        if self.wake_x_half_width <= 0:
            raise ValueError("wake_x_half_width must be positive.")
        if self.method not in ("LHS", "RANDOM"):
            raise ValueError("method must be 'LHS' or 'random'.")
        if self.dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64.")
        if any(n < 0 for n in (
            self.ncoll, self.ncoll_laser, self.ncoll_laser_early,
            self.ncoll_wake, self.ncoll_cooling, self.ncoll_cooling_early,
            self.ncoll_cooling_mid, self.nbc, self.nic, self.nic_local,
            self.ntop_laser, self.ntop_laser_early, self.ntop_wake,
            self.ntop_cooling, self.ntop_shutdown_before,
            self.ntop_shutdown_after)):
            raise ValueError("All point counts must be nonnegative.")

        # Keep enriched time samples on the correct side of laser shutdown
        # after floating-point conversion.
        time_dtype = np.float32 if self.dtype == torch.float32 else np.float64
        cutoff = time_dtype(self.laser_stop)
        self._last_on_time = float(np.nextafter(cutoff, time_dtype(-np.inf)))
        self._first_off_time = float(np.nextafter(cutoff, time_dtype(np.inf)))

        # Verify the prescribed trajectory remains on the substrate for the
        # entire laser-on interval. Its endpoints suffice for a linear scan.
        x0, y0 = self._laser_position(self.tmin)
        x1, y1 = self._laser_position(self.laser_stop)
        if not (self.xmin <= x0 <= self.xmax and self.xmin <= x1 <= self.xmax
                and self.ymin <= y0 <= self.ymax and self.ymin <= y1 <= self.ymax):
            raise ValueError("The moving laser center must remain within the x-y domain.")

        ## Independent random streams
        # Repeated sampling advances each seeded stream independently.
        seeds = np.random.SeedSequence(seed).spawn(5)
        names = ("pde", "initial", "bottom", "sides", "top")
        self._rng = {
            name: np.random.default_rng(stream_seed)
            for name, stream_seed in zip(names, seeds)}

        # Full-domain bounds in [x, y, z, t] order.
        self._lo = np.array([self.xmin, self.ymin, self.zmin, self.tmin])
        self._hi = np.array([self.xmax, self.ymax, self.zmax, self.tmax])

    ## Sampling utilities
    def _unit_samples(self, n, d, rng):
        """Generate Latin hypercube or random samples in the unit cube."""
        u = rng.random((n, d))
        if self.method == "LHS" and n:
            for j in range(d):
                u[:, j] = (rng.permutation(n) + u[:, j]) / n
        return u

    def _as_tensor(self, points):
        """Make a contiguous CPU tensor; gradients are enabled by physics.py."""
        numpy_dtype = np.float32 if self.dtype == torch.float32 else np.float64
        return torch.from_numpy(np.ascontiguousarray(points, dtype=numpy_dtype))

    def _box_points(self, n, rng, t0, t1, fixed_axis=None, fixed_value=None):
        """Sample a box in space-time, optionally fixing one face coordinate.

        fixed_axis is 0, 1, or 2 for x-, y-, or z-normal faces. The remaining
        dimensions are sampled independently, including physical time.
        """
        points = np.empty((n, 4), dtype=np.float64)
        if n == 0:
            return points

        lo, hi = self._lo.copy(), self._hi.copy()
        lo[3], hi[3] = t0, t1
        free = [i for i in range(4) if i != fixed_axis]
        u = self._unit_samples(n, len(free), rng)
        points[:, free] = lo[free] + u * (hi[free] - lo[free])

        if fixed_axis is not None:
            points[:, fixed_axis] = fixed_value
        return points

    def _global_points(self, n, rng, fixed_axis=None, fixed_value=None):
        """Sample the full space-time domain without temporal enrichment."""
        return self._box_points(n, rng, self.tmin, self.tmax, fixed_axis, fixed_value)

    def _laser_position(self, time):
        """Laser-center position in mm; call only during the active stage."""
        return self.xstart + self.xvel * time, self.ystart + self.yvel * time

    def _near_center(self, center, lower, upper, u, half_width=None):
        """Sample within a local window intersected with the domain bounds."""
        hw = self.laser_half_width if half_width is None else half_width
        left = np.maximum(center - hw, lower)
        right = np.minimum(center + hw, upper)
        return left + (right - left) * u

    def _hot_region(self, n, rng, top, stage, early=False, cooling_window=None):
        """Sample near the moving laser or the previously heated track.
        During cooling, additional samples are concentrated near shutdown and the end of the scan. Interior samples are biased toward the top surface."""
        if n == 0:
            return np.empty((0, 4), dtype=np.float64)

        if stage == "on":
            # Three random coordinates: local x, local y, time. PDE points
            # need one additional coordinate for depth below the top face.
            u = self._unit_samples(n, 3 if top else 4, rng)
            t_end = min(self.early_time_end, self._last_on_time) if early else self._last_on_time
            t = self.tmin + (t_end - self.tmin) * u[:, -1]
            xc, yc = self._laser_position(t)
            x = self._near_center(xc, self.xmin, self.xmax, u[:, 0])
            y = self._near_center(yc, self.ymin, self.ymax, u[:, 1])
            depth = self.laser_pde_depth

        elif stage == "cooling":
            # One extra random coordinate chooses a position along the old
            # track. '1-(1-u)**2' keeps coverage of the full track while
            # placing more centers near its last (usually hottest) section.
            u = self._unit_samples(n, 4 if top else 5, rng)
            # For the narrow early/mid windows, LHS retains temporal coverage
            # throughout that window. For the full cooling window, u**2 puts
            # extra density near shutdown while retaining coverage to 12 s.
            t0, t1 = cooling_window or (self._first_off_time, self.tmax)
            t0 = max(t0, self._first_off_time)
            q = u[:, -1] if cooling_window is not None else u[:, -1] ** 2
            t = t0 + (t1 - t0) * q
            track_fraction = 1.0 - (1.0 - u[:, 0]) ** 2
            x0, y0 = self._laser_position(self.tmin)
            x1, y1 = self._laser_position(self.laser_stop)
            xc = x0 + (x1 - x0) * track_fraction
            yc = y0 + (y1 - y0) * track_fraction
            x = self._near_center(xc, self.xmin, self.xmax, u[:, 1])
            y = self._near_center(yc, self.ymin, self.ymax, u[:, 2])
            depth = self.cooling_pde_depth

        else:
            raise ValueError("stage must be 'on' or 'cooling'.")

        points = np.empty((n, 4), dtype=np.float64)
        points[:, 0], points[:, 1], points[:, 3] = x, y, t

        if top:
            points[:, 2] = self.zmax
        else:
            # The square biases the sample towards the top face. A tiny
            # offset keeps float32 PDE coordinates *strictly inside* the
            # domain instead of rounding very shallow points to z = zmax.
            depth_fraction = 0.01 + 0.99 * u[:, -2]
            points[:, 2] = self.zmax - depth * depth_fraction ** 2

        return points

    ## Local sampling enrichment
    def _initial_hotspot(self, n, rng):
        """Generate additional initial points near the laser starting position."""
        points = np.empty((n, 4), dtype=np.float64)
        if n == 0:
            return points
        u = self._unit_samples(n, 3, rng)
        points[:, 0] = self._near_center(
            self.xstart, self.xmin, self.xmax, u[:, 0])
        points[:, 1] = self._near_center(
            self.ystart, self.ymin, self.ymax, u[:, 1])
        points[:, 2] = self.zmax - self.ic_local_depth * u[:, 2] ** 2
        points[:, 3] = self.tmin
        return points

    def _trailing_wake(self, n, rng, top):
        """Sample the previously scanned region behind the moving laser.
        Interior points span the full thickness with a bias toward the top.
        """
        points = np.empty((n, 4), dtype=np.float64)
        if n == 0:
            return points
        u = self._unit_samples(n, 4 if top else 5, rng)
        t = self.tmin + (self._last_on_time - self.tmin) * u[:, 0]
        xc, yc = self._laser_position(t)
        trail_fraction = u[:, 1]
        center_x = self.xstart + trail_fraction * (xc - self.xstart)
        # Restrict x to the scanned part of the track (no sampling ahead).
        # Intersect BEFORE sampling so no points pile up on a clipped edge.
        xleft = np.maximum(center_x - self.wake_x_half_width, self.xmin)
        xright = np.minimum(center_x + self.wake_x_half_width, xc)
        points[:, 0] = xleft + (xright - xleft) * u[:, 2]
        points[:, 1] = self._near_center(
            yc, self.ymin, self.ymax, u[:, 3]
        )
        points[:, 2] = (
            self.zmax if top else
            self.zmax - (self.zmax - self.zmin) * (0.01 + 0.99 * u[:, 4]) ** 2)
        points[:, 3] = t
        return points

    def _shutdown_top(self, n, rng, before):
        """Sample top boundary points immediately before or after laser shutdown."""
        points = np.empty((n, 4), dtype=np.float64)
        if n == 0:
            return points
        u = self._unit_samples(n, 3, rng)
        if before:
            t0 = self.laser_stop - self.shutdown_half_window_s
            t1 = self._last_on_time
        else:
            t0 = self._first_off_time
            t1 = self.laser_stop + self.shutdown_half_window_s
        t = t0 + (t1 - t0) * u[:, 2]
        xcenter, ycenter = self._laser_position(self.laser_stop)
        points[:, 0] = self._near_center(
            xcenter, self.xmin, self.xmax, u[:, 0])
        points[:, 1] = self._near_center(
            ycenter, self.ymin, self.ymax, u[:, 1])
        points[:, 2] = self.zmax
        points[:, 3] = t
        return points

    ## Collocation point generation
    def sample_collocation_points(self):
        """Generate interior PDE points with local space-time enrichment."""
        rng = self._rng["pde"]
        points = np.concatenate((
            self._global_points(self.ncoll, rng),
            self._hot_region(self.ncoll_laser, rng, False, "on"),
            self._hot_region(self.ncoll_laser_early, rng, False, "on", early=True),
            self._trailing_wake(self.ncoll_wake, rng, False),
            self._hot_region(self.ncoll_cooling, rng, False, "cooling"),
            self._hot_region(self.ncoll_cooling_early, rng, False, "cooling",
                             cooling_window=(self.laser_stop, self.cooling_early_end)),
            self._hot_region(self.ncoll_cooling_mid, rng, False, "cooling",
                             cooling_window=(self.cooling_early_end, self.cooling_mid_end))), axis=0)
        return self._as_tensor(points)

    def sample_initial_points(self):
        """Initial condition: global LHS + local LHS at the laser start."""
        rng = self._rng["initial"]
        global_ic = np.empty((self.nic, 4), dtype=np.float64)
        u = self._unit_samples(self.nic, 3, rng)
        global_ic[:, :3] = self._lo[:3] + u * (self._hi[:3] - self._lo[:3])
        global_ic[:, 3] = self.tmin
        points = np.concatenate((global_ic, self._initial_hotspot(
            self.nic_local, rng
        )), axis=0)
        return self._as_tensor(points)

    def sample_bottom_boundary_points(self):
        """Bottom Dirichlet face: z = zmin, full 0-12 s LHS."""
        rng = self._rng["bottom"]
        points = self._global_points(self.nbc, rng, fixed_axis=2,
                                   fixed_value=self.zmin)
        return self._as_tensor(points)

    def sample_side_boundary_points(self):
        """Sample the four lateral faces in the order xmin, xmax, ymin, ymax. Each face contains n_bc points."""
        rng = self._rng["sides"]
        faces = (
            (0, self.xmin), (0, self.xmax),
            (1, self.ymin), (1, self.ymax),
        )
        points = np.concatenate(
            [self._global_points(self.nbc, rng, axis, value)
             for axis, value in faces],
            axis=0)
        return self._as_tensor(points)

    def sample_top_boundary_points(self):
        """Generate global and locally enriched top boundary points."""
        rng = self._rng["top"]
        points = np.concatenate((
            self._global_points(self.nbc, rng, fixed_axis=2,
                              fixed_value=self.zmax),
            self._hot_region(self.ntop_laser, rng, True, "on"),
            self._hot_region(self.ntop_laser_early, rng, True, "on", early=True),
            self._trailing_wake(self.ntop_wake, rng, True),
            self._hot_region(self.ntop_cooling, rng, True, "cooling"),
            self._shutdown_top(self.ntop_shutdown_before, rng, before=True),
            self._shutdown_top(self.ntop_shutdown_after, rng, before=False)), axis=0)
        return self._as_tensor(points)

    def sample_all_points(self):
        """Return initial, interior, bottom, lateral and top point sets.Each returned tensor has shape (N, 4) and contains physical coordinates [x_mm, y_mm, z_mm, t_s]."""
        return (
            self.sample_initial_points(),
            self.sample_collocation_points(),
            self.sample_bottom_boundary_points(),
            self.sample_side_boundary_points(),
            self.sample_top_boundary_points())
