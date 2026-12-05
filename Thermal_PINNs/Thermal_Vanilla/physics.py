"""Strong-form physics and residual losses for the Vanilla thermal PINN.

The governing equation is the transient heat equation with temperature-dependent thermal conductivity and specific heat capacity. The boundary conditions include
a moving Gaussian laser flux, convection, radiation and prescribed bottom temperature.

Inputs: X_star = [x/lc, y/lc, z/lc, t/tc].
Network output: theta = (T - Tamb)/Tc.

Physical quantities are expressed in SI units. All training residuals are
dimensionless and evaluated using mean squared errors.
"""

import math

import torch
from torch import nn


class Physics(nn.Module):
    """Nonlinear thermal governing equation and its five residual loss components.
    lc, tc and Tc are the characteristic length, time and temperature scales.
    Tamb is the ambient, initial and prescribed bottom temperature.

    All process parameters are expressed in SI units.
    """

    def __init__(
        self,
        material,
        *,
        lc=1.5e-3,
        tc=0.15,
        Tc=3000.0,
        Tamb=298.0,
        h=20.0,
        emissivity=0.3,
        sigma=5.670374419e-8,
        power=500.0,
        absorptivity=0.4,
        radius=1.5e-3,
        xstart=5.0e-3,
        ystart=4.0e-3,
        xvel=10.0e-3,
        yvel=0.0,
        laser_stop=3.0,
        xmin=0.0,
        xmax=40.0e-3,
        ymin=0.0,
        ymax=8.0e-3):
        super().__init__()

        ## Physical parameters
        self.material = material
        self.lc, self.tc, self.Tc = float(lc), float(tc), float(Tc)
        self.Tamb = float(Tamb)
        self.h, self.emissivity, self.sigma = float(h), float(emissivity), float(sigma)
        self.power, self.absorptivity = float(power), float(absorptivity)
        self.radius = float(radius)
        self.xstart, self.ystart = float(xstart), float(ystart)
        self.xvel, self.yvel = float(xvel), float(yvel)
        self.laser_stop = float(laser_stop)
        self.xmin, self.xmax = float(xmin), float(xmax)
        self.ymin, self.ymax = float(ymin), float(ymax)

        ## Parameter checks
        if min(self.lc, self.tc, self.Tc, self.radius) <= 0:
            raise ValueError("lc, tc, Tc, and laser radius must be positive.")
        if self.Tamb <= 0 or self.h < 0 or self.sigma < 0:
            raise ValueError("Invalid ambient temperature, h, or sigma.")
        if not (0 <= self.emissivity <= 1 and 0 <= self.absorptivity <= 1):
            raise ValueError("Emissivity and absorptivity must lie in [0, 1].")
        if self.power < 0 or self.laser_stop <= 0:
            raise ValueError("Invalid laser power or shutdown time.")
        if not (self.xmin < self.xmax and self.ymin < self.ymax):
            raise ValueError("Invalid side-face bounds.")

        ## Reference properties and nondimensionalization
        # Evaluate reference material properties at ambient temperature.
        reference = material.T_knots.new_tensor(self.Tamb)
        self.rho = float(material.rho0.item())
        self.k_ref = float(material.k(reference).item())
        self.cp_ref = float(material.cp(reference).item())

        # Reference scales for PDE and boundary flux residuals.
        self.pde_scale = self.rho * self.cp_ref * self.Tc / self.tc
        self.flux_scale = self.k_ref * self.Tc / self.lc

        # Reference Fourier and Biot numbers.
        self.Fo = self.k_ref * self.tc / (self.rho * self.cp_ref * self.lc**2)
        self.Bi = self.h * self.lc / self.k_ref

        ## Dimensionless geometry and laser parameters
        self.radius_star = self.radius / self.lc
        self.xstart_star = self.xstart / self.lc
        self.ystart_star = self.ystart / self.lc
        self.xvel_star = self.xvel * self.tc / self.lc
        self.yvel_star = self.yvel * self.tc / self.lc
        self.laser_stop_star = self.laser_stop / self.tc
        self.xmin_star = self.xmin / self.lc
        self.xmax_star = self.xmax / self.lc
        self.ymin_star = self.ymin / self.lc
        self.ymax_star = self.ymax / self.lc
        self.q0 = 2.0 * self.absorptivity * self.power / (math.pi * self.radius**2)

    ## Temperature and heat fluxes
    def temperature(self, model, X_star):
        """Convert the network prediction to temperature in Kelvin."""
        return self.Tamb + self.Tc * model(X_star)

    def laser_position(self, t_star):
        """Return the dimensionless laser center at the given time."""
        return (self.xstart_star + self.xvel_star * t_star,
                self.ystart_star + self.yvel_star * t_star)

    def laser_flux(self, X_star):
        """Instantaneous absorbed Gaussian heat flux [W/m^2].

        The laser is active for 0 <= t < laser_stop.
        """
        x, y, t = X_star[..., 0:1], X_star[..., 1:2], X_star[..., 3:4]
        xc, yc = self.laser_position(t)
        r2_star = (x - xc).square() + (y - yc).square()
        gaussian = self.q0 * torch.exp(-2.0 * r2_star / self.radius_star**2)
        return torch.where((t >= 0) & (t < self.laser_stop_star), gaussian, 0.0)

    def surface_losses(self, T):
        """Outward convection and radiation fluxes [W/m^2].

        Radiation is evaluated in factored form to reduce cancellation
        errors near ambient temperature.
        """
        dT = T - self.Tamb
        convection = self.h * dT
        radiation = (self.emissivity * self.sigma * dT
                     * (T + self.Tamb) * (T.square() + self.Tamb**2))
        return convection, radiation

    def laser_power(self, t_star):
        """Integrate the Gaussian laser flux analytically over the finite top surface.

        Used for power normalization and shutdown diagnostics.
        """
        ref = self.material.T_knots
        t = torch.as_tensor(t_star, dtype=ref.dtype, device=ref.device)
        xc = self.xstart + self.xvel * self.tc * t
        yc = self.ystart + self.yvel * self.tc * t
        c = math.sqrt(2.0) / self.radius
        fx = 0.5 * (torch.erf(c * (self.xmax - xc)) -
                    torch.erf(c * (self.xmin - xc)))
        fy = 0.5 * (torch.erf(c * (self.ymax - yc)) -
                    torch.erf(c * (self.ymin - yc)))
        p = self.absorptivity * self.power * fx * fy
        return torch.where((t >= 0) & (t < self.laser_stop_star), p, 0.0)

    ## Governing equation
    def pde_terms(self, model, X_star, create_graph=True):
        """Evaluate the dimensionless strong-form PDE and its individual terms.

        R = (cp/cp_ref)*theta_t - Fo*(k/k_ref)*laplace(theta)
            - Fo*(Tc/k_ref)*(dk/dT)*|grad(theta)|^2.

        Spatial and temporal derivatives are taken with respect to
        dimensionless coordinates. create_graph=True retains gradients
        for network training.
        """
        with torch.enable_grad():
            X = X_star.detach().requires_grad_(True)
            theta = model(X)
            T = self.Tamb + self.Tc * theta

            # First spatial and temporal derivatives.
            grad = torch.autograd.grad(
                theta, X, grad_outputs=torch.ones_like(theta),
                create_graph=True,
            )[0]
            grad_space = grad[:, :3]
            theta_t = grad[:, 3:4]

            # Spatial Laplacian from the diagonal second derivatives.
            laplace_theta = 0.0
            for j in range(3):
                first_j = grad[:, j:j+1]
                if not first_j.requires_grad:
                    # Constant first derivatives have zero second derivatives.
                    continue
                second = torch.autograd.grad(
                    first_j, X,
                    grad_outputs=torch.ones_like(first_j),
                    create_graph=create_graph,
                    retain_graph=(create_graph or j < 2),
                    allow_unused=True)[0]
                if second is not None:
                    laplace_theta = laplace_theta + second[:, j:j+1]
            # Evaluate temperature-dependent material properties.
            k, cp, dk_dT = self.material.k_cp_dk_dT(T)
            # Dimensionless storage, diffusion and conductivity-gradient terms.
            storage = (cp / self.cp_ref) * theta_t
            diffusion = self.Fo * (k / self.k_ref) * laplace_theta
            variable_k = (self.Fo * self.Tc / self.k_ref * dk_dT
                          * grad_space.square().sum(dim=1, keepdim=True))
            residual = storage - diffusion - variable_k

        return {
            "storage": storage,
            "diffusion": diffusion,
            "variable_k": variable_k,
            "residual": residual,
            "T_K": T}

    def pde_residual(self, model, X_star, create_graph=True):
        """Evaluate the dimensionless PDE residual at each interior point."""
        return self.pde_terms(model, X_star, create_graph)["residual"]

    def pde_loss(self, model, X_star):
        """One ordinary MSE over ALL PDE points, including enriched points."""
        return self.pde_residual(model, X_star).square().mean()

    ## Initial and bottom boundary conditions
    def initial_residual(self, model, X_star):
        """Dimensionless T(x,y,z,0) - Tamb residual divided by Tc."""
        return model(X_star)

    def initial_loss(self, model, X_star):
        return self.initial_residual(model, X_star).square().mean()

    def bottom_residual(self, model, X_star):
        """Dimensionless T(x,y,0,t) - Tamb residual divided by Tc."""
        return model(X_star)

    def bottom_loss(self, model, X_star):
        return self.bottom_residual(model, X_star).square().mean()

    ## Top boundary condition
    def top_fluxes(self, model, X_star, create_graph=True):
        """Evaluate the top surface heat fluxes and residual [W/m^2].

        The outward normal is +z, and the boundary equation is
        -k(T)*T_z = q_convection + q_radiation - q_laser.

        Only the z derivative is required.
        """
        with torch.enable_grad():
            z = X_star[:, 2:3].detach().requires_grad_(True)
            X = torch.cat((X_star[:, :2].detach(), z,
                           X_star[:, 3:4].detach()), dim=1)
            theta = model(X)
            T = self.Tamb + self.Tc * theta
            dtheta_dz = torch.autograd.grad(
                theta, z, grad_outputs=torch.ones_like(theta),
                create_graph=create_graph,
            )[0]
            k = self.material.k(T)
            outward = -k * (self.Tc / self.lc) * dtheta_dz
            convection, radiation = self.surface_losses(T)
            laser = self.laser_flux(X)
            residual = outward - convection - radiation + laser

        return {
            "conduction_out": outward,
            "convection_out": convection,
            "radiation_out": radiation,
            "laser_in": laser,
            "residual": residual,
            "T_K": T}

    def top_residual(self, model, X_star, create_graph=True):
        """Top boundary residual divided by k_ref*Tc/lc."""
        return self.top_fluxes(model, X_star, create_graph)["residual"] / self.flux_scale

    def top_loss(self, model, X_star):
        return self.top_residual(model, X_star).square().mean()

    ## Lateral boundary conditions
    def side_fluxes(self, model, X_star, create_graph=True):
        """Evaluate the lateral surface heat fluxes and residual [W/m^2].

        The outward normals are determined from the face coordinates.
        The boundary equation is -k(T)*grad(T).n = q_convection + q_radiation.
        """
        with torch.enable_grad():
            X = X_star.detach().requires_grad_(True)
            theta = model(X)
            T = self.Tamb + self.Tc * theta
            grad = torch.autograd.grad(
                theta, X, grad_outputs=torch.ones_like(theta),
                create_graph=create_graph)[0]

            # Identify boundary faces with a floating-point tolerance.
            tol = 1.0e-5
            nx = ((X[:, 0:1] - self.xmax_star).abs() < tol).to(X.dtype) - \
                 ((X[:, 0:1] - self.xmin_star).abs() < tol).to(X.dtype)
            ny = ((X[:, 1:2] - self.ymax_star).abs() < tol).to(X.dtype) - \
                 ((X[:, 1:2] - self.ymin_star).abs() < tol).to(X.dtype)

            normal_derivative = nx * grad[:, 0:1] + ny * grad[:, 1:2]
            outward = -(self.Tc / self.lc) * self.material.k(T) * normal_derivative
            convection, radiation = self.surface_losses(T)
            residual = outward - convection - radiation

        return {
            "conduction_out": outward,
            "convection_out": convection,
            "radiation_out": radiation,
            "residual": residual,
            "T_K": T,
        }

    def side_residual(self, model, X_star, create_graph=True):
        """Four-side boundary residual divided by k_ref*Tc/lc."""
        return self.side_fluxes(model, X_star, create_graph)["residual"] / self.flux_scale

    def side_loss(self, model, X_star):
        return self.side_residual(model, X_star).square().mean()

    def validate_side_points(self, X_star):
        """Check that each lateral point belongs to exactly one boundary face.

        Returns the point count on each of the four lateral faces.
        """
        tol = 1.0e-5
        masks = torch.cat((
            (X_star[:, 0:1] - self.xmin_star).abs() < tol,
            (X_star[:, 0:1] - self.xmax_star).abs() < tol,
            (X_star[:, 1:2] - self.ymin_star).abs() < tol,
            (X_star[:, 1:2] - self.ymax_star).abs() < tol,
        ), dim=1)
        if not bool((masks.sum(dim=1) == 1).all()):
            raise ValueError("Every side point must belong to exactly one lateral face.")
        return dict(zip(("xmin", "xmax", "ymin", "ymax"),
                        [int(v) for v in masks.sum(dim=0).tolist()]))

    ## Loss formulation
    def loss_components(self, model, X_pde, X_initial, X_bottom, X_sides, X_top):
        """Evaluate the five individual mean squared residual losses."""
        return {
            "pde": self.pde_loss(model, X_pde),
            "initial": self.initial_loss(model, X_initial),
            "bottom": self.bottom_loss(model, X_bottom),
            "sides": self.side_loss(model, X_sides),
            "top": self.top_loss(model, X_top),
        }

    @staticmethod
    def weighted_loss(losses, weights=None):
        """Combine the residual losses using prescribed weights.
        All weights default to unity when not specified.
        """
        weights = {} if weights is None else weights
        return sum(float(weights.get(name, 1.0)) * value
                   for name, value in losses.items())

    ## Numerical diagnostics
    def residual_statistics(self, model, X_star, kind, batch_size=512):
        """Evaluate RMS, mean absolute and maximum absolute residuals in batches.
        Returns both dimensionless and physical residual statistics.
        """
        residual_fn = {
            "pde": self.pde_residual,
            "initial": self.initial_residual,
            "bottom": self.bottom_residual,
            "sides": self.side_residual,
            "top": self.top_residual}
        if kind not in residual_fn:
            raise ValueError(f"Unknown residual kind: {kind}")
        if batch_size <= 0 or len(X_star) == 0:
            raise ValueError("Require a positive batch size and a nonempty point set.")

        scale = (self.pde_scale if kind == "pde" else
                 self.flux_scale if kind in ("top", "sides") else self.Tc)
        units = "W/m^3" if kind == "pde" else "W/m^2" if kind in ("top", "sides") else "K"

        total_n, ssq, sum_abs, max_abs = 0, 0.0, 0.0, 0.0
        device = next(model.parameters()).device
        for X in X_star.split(batch_size):
            X = X.to(device)
            if kind in ("initial", "bottom"):
                with torch.no_grad():
                    r = residual_fn[kind](model, X)
            else:
                r = residual_fn[kind](model, X, create_graph=False)
            a = r.detach().abs().to(torch.float64)
            total_n += a.numel()
            ssq += a.square().sum().item()
            sum_abs += a.sum().item()
            max_abs = max(max_abs, a.max().item())

        rms = math.sqrt(ssq / total_n)
        return {
            "n": total_n,
            "rms_nd": rms,
            "mae_nd": sum_abs / total_n,
            "max_abs_nd": max_abs,
            "rms_physical": rms * scale,
            "mae_physical": sum_abs / total_n * scale,
            "max_abs_physical": max_abs * scale,
            "physical_unit": units}

    def subset_statistics(self, model, X_star, kind, *, time_range_s=None,
                          side_face=None, batch_size=512):
        """Evaluate residual statistics over a specified time interval or lateral face.
        Returns None if the selected subset is empty.
        """
        mask = torch.ones(len(X_star), dtype=torch.bool, device=X_star.device)
        if time_range_s is not None:
            start, stop = map(float, time_range_s)
            if start >= stop:
                raise ValueError("time_range_s must satisfy start < stop.")
            times_s = X_star[:, 3] * self.tc
            mask &= (times_s >= start) & (times_s < stop)

        if side_face is not None:
            if kind != "sides":
                raise ValueError("side_face is only valid for kind='sides'.")
            bounds = {
                "xmin": (0, self.xmin_star), "xmax": (0, self.xmax_star),
                "ymin": (1, self.ymin_star), "ymax": (1, self.ymax_star),
            }
            if side_face not in bounds:
                raise ValueError(f"Unknown face '{side_face}'.")
            axis, value = bounds[side_face]
            mask &= (X_star[:, axis] - value).abs() < 1e-5

        subset = X_star[mask]
        return (self.residual_statistics(model, subset, kind, batch_size)
                if len(subset) else None)

    def temperature_statistics(self, model, X_star, batch_size=8192):
        """Evaluate temperature extrema and material table extrapolation fractions.
        Temperatures below the first table knot are expected near ambient. Predicted temperatures are not modified."""
        if batch_size <= 0 or len(X_star) == 0:
            raise ValueError("Require a positive batch size and nonempty points.")
        device = next(model.parameters()).device
        lo = float(self.material.T_knots[0].item())
        hi = float(self.material.T_knots[-1].item())
        tmin, tmax = math.inf, -math.inf
        below_ambient, below_table, above_table, below_zero, n = 0, 0, 0, 0, 0
        with torch.no_grad():
            for X in X_star.split(batch_size):
                T = self.temperature(model, X.to(device))
                n += T.numel()
                tmin = min(tmin, T.min().item())
                tmax = max(tmax, T.max().item())
                below_ambient += int((T < self.Tamb).sum().item())
                below_table += int((T < lo).sum().item())
                above_table += int((T > hi).sum().item())
                below_zero += int((T <= 0).sum().item())
        return {
            "n": n,
            "T_min_K": tmin,
            "T_max_K": tmax,
            "fraction_below_ambient": below_ambient / n,
            "fraction_below_first_knot": below_table / n,
            "fraction_above_last_knot": above_table / n,
            "fraction_nonpositive_kelvin": below_zero / n}

    def pde_term_statistics(self, model, X_star, batch_size=512):
        """Evaluate RMS values of the individual PDE terms in W/m^3."""
        if batch_size <= 0 or len(X_star) == 0:
            raise ValueError("Require a positive batch size and nonempty points.")
        device = next(model.parameters()).device
        names = ("storage", "diffusion", "variable_k", "residual")
        sums = {name: 0.0 for name in names}
        n = 0
        for X in X_star.split(batch_size):
            terms = self.pde_terms(model, X.to(device), create_graph=False)
            for name in names:
                values = terms[name].detach().double()
                sums[name] += values.square().sum().item()
            n += len(X)
        return {name + "_rms_W_m3": math.sqrt(sums[name] / n) * self.pde_scale
                for name in names}

    def diagnostics(self, model, *, pde=None, initial=None, bottom=None,
                    sides=None, top=None, batch_size=512):
        """Evaluate residual statistics for the supplied collocation point sets."""
        sets = dict(pde=pde, initial=initial, bottom=bottom,
                    sides=sides, top=top)
        return {
            name: self.residual_statistics(model, X, name, batch_size)
            for name, X in sets.items() if X is not None}

    # Alternative loss method names.
    calc_PDE_loss = pde_loss
    calc_initial_loss = initial_loss
    calc_bottom_loss = bottom_loss
    calc_top_loss = top_loss
    calc_side_loss = side_loss