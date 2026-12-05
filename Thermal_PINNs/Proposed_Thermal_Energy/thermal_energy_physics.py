"""Incremental Ritz formulation for nonlinear transient heat conduction.

The backward-Euler governing equation is
    [H(T_new) - H(T_prev)] / dt - div[k(T_new) grad(T_new)] = 0,
where H is the volumetric sensible enthalpy.

The energy functional is constructed using the Kirchhoff transformation. Note: the neural network predicts temperature directly.
Temperature integrals are evaluated analytically for piecewise-linear material properties.

Spatial integrals use weighted Sobol quadrature, with separate Gauss-Legendre quadrature for laser work.
Training requires first-order spatial derivatives; strong-form residuals are evaluated independently for learning rate scheduling.
"""

import math
import numpy as np
import torch
from torch import nn


class Physics(nn.Module):
    def __init__(self, material, *, lc=1.5e-3, Tc=3000., Tamb=298.,
                 h=20., emissivity=.3, sigma=5.670374419e-8,
                 power=500., absorptivity=.4, radius=1.5e-3,
                 xstart=.005, ystart=.004, xvel=.01, yvel=0.,
                 laser_stop=3., Lx=.04, Ly=.008, Lz=.004,
                 potential_quad_order=3):
        super().__init__()
        self.material = material
        self.lc, self.Tc, self.Tamb = float(lc), float(Tc), float(Tamb)
        self.h, self.eps, self.sigma = float(h), float(emissivity), float(sigma)
        self.power, self.absorptivity = float(power), float(absorptivity)
        self.radius = float(radius)
        self.xstart, self.ystart = float(xstart), float(ystart)
        self.xvel, self.yvel, self.laser_stop = float(xvel), float(yvel), float(laser_stop)
        self.Lx, self.Ly, self.Lz = float(Lx), float(Ly), float(Lz)
        if potential_quad_order != 3:
            raise ValueError('potential_quad_order must be 3 for interface compatibility; '
                            'temperature integrals are evaluated analytically.')
        # Reference conductivity evaluated at ambient temperature.
        ref = material.T_knots.new_tensor(self.Tamb)
        self.k_ref = float(material.k(ref).item())
        # Surface-to-volume ratios for normalized boundary energy integrals.
        self.area_over_volume = {
            'top': 1 / self.Lz, 'x0': 1 / self.Lx, 'x1': 1 / self.Lx,
            'y0': 1 / self.Ly, 'y1': 1 / self.Ly}
        # Peak absorbed Gaussian laser flux and boundary energy scaling.
        self.q0 = 2 * self.absorptivity * self.power / (math.pi * self.radius**2)
        self.potential_surface_scale = self.lc**2 / (self.k_ref * self.Tc)
        # Four-point Gauss-Legendre rule for time-averaged laser flux.
        # Weights sum to one because a temporal average is required.
        nodes, weights = np.polynomial.legendre.leggauss(4)
        self._laser_time_nodes = tuple(float(x) for x in nodes)
        self._laser_time_weights = tuple(float(w/2) for w in weights)

        self._initialize_primitives()


    ## Analytical temperature primitives
    def _initialize_primitives(self):
        """Precompute polynomial coefficients for exact temperature integration.
        F(T) = integral of k(s) from Tamb to T.
        B(T) = integral of q_loss(s)*k(s) from Tamb to T.
        Conductivity and specific heat are piecewise linear between material knots and constant beyond the tabulated temperature range.
        """
        mat = self.material
        knots = mat.T_knots.detach().cpu().numpy().astype(np.float64)
        kvals = mat.k_knots.detach().cpu().numpy().astype(np.float64)
        cpvals = mat.cp_knots.detach().cpu().numpy().astype(np.float64)
        ks = mat.k_slopes.detach().cpu().numpy().astype(np.float64)
        cs = mat.cp_slopes.detach().cpu().numpy().astype(np.float64)
        cp_int = mat.cp_integral_knots.detach().cpu().numpy().astype(np.float64)
        ref_int = float(mat.reference_integral.detach().cpu().item())
        rho = float(mat.rho0.detach().cpu().item())
        # Construct piecewise-linear property segments, including constant
        # extensions below and above the tabulated temperature range.
        m = len(knots)
        anchors = np.r_[knots[0], knots[:-1], knots[-1]]
        k0 = np.r_[kvals[0], kvals[:-1], kvals[-1]]
        k1 = np.r_[0., ks, 0.]
        c0 = np.r_[cpvals[0], cpvals[:-1], cpvals[-1]]
        c1 = np.r_[0., cs, 0.]
        # Volumetric sensible enthalpy at each segment anchor.
        H0 = rho * (np.r_[cp_int[0], cp_int[:-1], cp_int[-1]] - ref_int)
        S = len(anchors)  # m + 1: two external plus m-1 interior

        # The surface heat loss is quartic in temperature and conductivity is piecewise linear.
        # Their product B'(T) = q_loss(T)*k(T) is therefore a polynomial of degree at most five within each material segment.
        bcoef = np.empty((S, 6), dtype=np.float64)
        for j in range(S):
            a = anchors[j]
            diff = a - self.Tamb
            q = np.array([
                self.h * diff + self.eps*self.sigma*diff*(a+self.Tamb)*(a*a+self.Tamb**2),
                self.h + 4*self.eps*self.sigma*a**3,
                6*self.eps*self.sigma*a**2,
                4*self.eps*self.sigma*a,
                self.eps*self.sigma,
            ], dtype=np.float64)
            bcoef[j, 0] = q[0]*k0[j]
            for p in range(1, 5):
                bcoef[j, p] = q[p]*k0[j] + q[p-1]*k1[j]
            bcoef[j, 5] = q[4]*k1[j]
        # Store *antiderivative* coefficients, in ascending power order.
        b_int = bcoef / np.arange(1, 7, dtype=np.float64)[None, :]

        def local_f(j, delta):
            return k0[j]*delta + .5*k1[j]*delta**2

        def local_b(j, delta):
            return delta * np.polynomial.polynomial.polyval(delta, b_int[j])

        # Primitive values at each tabulated knot, starting from first knot.
        F_knots = np.zeros(m, dtype=np.float64)
        B_knots = np.zeros(m, dtype=np.float64)
        for j in range(m-1):
            d = knots[j+1]-knots[j]
            F_knots[j+1] = F_knots[j] + local_f(j+1, d)
            B_knots[j+1] = B_knots[j] + local_b(j+1, d)
        F_at_anchor = np.r_[0., F_knots[:-1], F_knots[-1]]
        B_at_anchor = np.r_[0., B_knots[:-1], B_knots[-1]]

        # Shift both primitives so that F(Tamb) = B(Tamb) = 0.
        # The ambient reference may lie outside the tabulated material range.
        if self.Tamb < knots[0]:
            j_ref = 0
        elif self.Tamb >= knots[-1]:
            j_ref = S-1
        else:
            j_ref = int(np.searchsorted(knots, self.Tamb, side='right'))
        dref = self.Tamb - anchors[j_ref]
        Fref = F_at_anchor[j_ref] + local_f(j_ref, dref)
        Bref = B_at_anchor[j_ref] + local_b(j_ref, dref)
        F_at_anchor -= Fref
        B_at_anchor -= Bref
        # Store fixed polynomial coefficients as non-trainable buffers so they follow the physics module across computational devices.
        dtype = mat.T_knots.dtype
        for name, data in (
            ('_anchors', anchors), ('_k0', k0), ('_k1', k1),
            ('_cp0', c0), ('_cp1', c1), ('_H0', H0),
            ('_F_at_anchor', F_at_anchor), ('_B_at_anchor', B_at_anchor),
            ('_B_poly', b_int), ('_knots', knots),
            ('_segment_min', np.r_[-np.inf, knots]),
            ('_segment_max', np.r_[knots, np.inf]),
        ):
            self.register_buffer(name, torch.as_tensor(data, dtype=dtype))
        self._rho = rho
        self._primitive_scale = 1.0 / (self.k_ref * self.Tc)

    ## Temperature and boundary fluxes
    def temperature(self, model, X_star):
        """Recover physical temperature in kelvin from the network output."""
        return self.Tamb + self.Tc*model(X_star)

    def laser_flux(self, X_star, time_s):
        """Evaluate the absorbed moving Gaussian laser flux in W/m^2."""
        x, y = X_star[:, 0:1]*self.lc, X_star[:, 1:2]*self.lc
        xc = self.xstart + self.xvel*time_s
        yc = self.ystart + self.yvel*time_s
        q = self.q0*torch.exp(-2*((x-xc)**2+(y-yc)**2)/self.radius**2)
        # Laser heating is active only during the prescribed scan interval.
        return q if 0. <= time_s < self.laser_stop else torch.zeros_like(q)

    def averaged_laser_flux(self, X_star, t0, t1):
        """Evaluate the time-averaged laser flux using four-point Gauss quadrature."""
        mid, half = .5*(t0+t1), .5*(t1-t0)
        return sum(w*self.laser_flux(X_star, mid+half*n)
                   for w,n in zip(self._laser_time_weights, self._laser_time_nodes))

    def surface_flux_loss(self, T):
        """Evaluate outward convection and radiation heat losses in W/m^2."""
        dT = T - self.Tamb
        # Factorized radiation term avoids subtracting nearly equal fourth powers.
        return self.h*dT + self.eps*self.sigma*dT*(T+self.Tamb)*(T.square()+self.Tamb**2)

    ## Analytical energy integrals
    def _surface_primitives(self, T, *, need_k=False):
        """Evaluate B(T)/(k_ref*Tc) and optionally F(T)/(k_ref*Tc).
        The segment-local antiderivatives are evaluated analytically usingHorner's method and the precomputed continuous primitive values.
        """
        idx = torch.searchsorted(self._knots, T.contiguous(), right=True)
        d = T - self._anchors[idx]
        coeff = self._B_poly[idx]  # (..., 6), ascending powers (d^1..d^6)
        # Horner form for the segment-local antiderivative.
        local = coeff[..., 5]
        for p in range(4, -1, -1):
            local = coeff[..., p] + d*local
        B = self._B_at_anchor[idx] + d*local
        if need_k:
            F = self._F_at_anchor[idx] + d*(self._k0[idx] + .5*self._k1[idx]*d)
            return B*self._primitive_scale, F*self._primitive_scale
        return B*self._primitive_scale

    def _storage_integral(self, T, Tprev, Hprev):
        """Evaluate the analytical storage integral from Tprev to T.
        integral [(H(s) - Hprev)*k(s)/(k_ref*Tc)] ds
        The integral is split across overlapping material segments.
        A separate same-segment expression avoids cancellation for small temperature changes.
        """
        # Determine integration limits and orientation for heating or cooling.
        lower = torch.minimum(T, Tprev)
        upper = torch.maximum(T, Tprev)
        sign = torch.where(T >= Tprev, 1., -1.)
        a = torch.maximum(lower, self._segment_min.view(1, -1))
        b = torch.minimum(upper, self._segment_max.view(1, -1))
        width = (b-a).clamp_min(0.)
        # Compute the overlap of the integration interval with each material segment.
        a = torch.where(width > 0., a, self._anchors.view(1, -1))
        da = a - self._anchors.view(1, -1)
        # Evaluate local conductivity, specific heat and enthalpy at the lower integration limit of each overlapping segment.
        k = self._k0.view(1, -1) + self._k1.view(1, -1)*da
        cp = self._cp0.view(1, -1) + self._cp1.view(1, -1)*da
        H = self._H0.view(1, -1) + self._rho*(
            self._cp0.view(1, -1)*da + .5*self._cp1.view(1, -1)*da.square())
        k_slope = self._k1.view(1, -1)
        H_slope = self._rho*cp
        H_quad = .5*self._rho*self._cp1.view(1, -1)
        offset = H - Hprev
        # Enthalpy is quadratic and conductivity is linear within each segment.
        # Their product gives a cubic storage integrand in v = s - a: (offset + H_slope*v + H_quad*v**2)*(k + k_slope*v).
        c0 = offset*k
        c1 = offset*k_slope + H_slope*k
        c2 = H_slope*k_slope + H_quad*k
        c3 = H_quad*k_slope
        # Integrate the cubic polynomial and sum all segment contributions.
        primitive = width*(c0 + width*(.5*c1 + width*(c2/3. + .25*c3*width)))
        general = sign*primitive.sum(dim=1, keepdim=True)

        # For temperatures within the same material segment, expand directly about Tprev to avoid cancellation in the enthalpy difference.
        idx0 = torch.searchsorted(self._knots, Tprev.contiguous(), right=True)
        idx1 = torch.searchsorted(self._knots, T.contiguous(), right=True)
        dd = T-Tprev
        da0 = Tprev-self._anchors[idx0]
        kval = self._k0[idx0] + self._k1[idx0]*da0
        cpval = self._cp0[idx0] + self._cp1[idx0]*da0
        kp = self._k1[idx0]
        Hp = self._rho*cpval
        Hpp2 = .5*self._rho*self._cp1[idx0]
        stable = dd.square()*(.5*Hp*kval + dd*((Hp*kp+Hpp2*kval)/3.
                                                + .25*Hpp2*kp*dd))
        # Select the stable same-segment or general multi-segment integral.
        integral = torch.where(idx0 == idx1, stable, general)
        return integral*self._primitive_scale

    ## Incremental state preparation
    def prepare_step(self, samples, prev_model, t0, t1):
        """Prepare fixed previous-step fields and quadrature data for a time slab.
        Previous temperatures and enthalpies remain fixed during optimization of the current temperature field."""
        if 'laser' not in samples:
            raise ValueError('A separate laser quadrature group is required.')
        out = {'volume': dict(samples['volume']), 'top': dict(samples['top']),
               'laser': dict(samples['laser']), 'sides': samples['sides']}
        # The previous thermal state and prescribed heat source are fixed data.
        with torch.no_grad():
            xv = out['volume']['x']
            # Use the ambient initial condition for the first time increment.
            Tn = (torch.full((len(xv), 1), self.Tamb, dtype=xv.dtype, device=xv.device)
                  if prev_model is None else self.temperature(prev_model, xv))
            out['volume']['theta_prev'] = (Tn-self.Tamb)/self.Tc
            out['volume']['Hprev'] = self.material.H(Tn)
            # Top Sobol points integrate convection and radiation in the energy.
            # The strong-form monitor also requires the averaged laser flux here.
            out['top']['q_laser'] = self.averaged_laser_flux(out['top']['x'], t0, t1)
            # Separate Gauss-Legendre quadrature for laser work.
            out['laser']['q_laser'] = self.averaged_laser_flux(out['laser']['x'], t0, t1)
            # Combine lateral surfaces with weights equal to face area divided by domain volume and the number of points on that face.
            side_x, side_w = [], []
            for name, face in out['sides'].items():
                n = len(face['x'])
                side_x.append(face['x'])
                side_w.append(torch.full((n, 1), self.area_over_volume[name]/n,
                                         dtype=xv.dtype, device=xv.device))
            out['side_x'] = torch.cat(side_x, dim=0)
            out['side_w'] = torch.cat(side_w, dim=0)
        return out

    ## Incremental Thermal energy functional
    def energy(self, model, prepared, dt, *, return_parts=False):
        """Evaluate the dimensionless incremental Ritz energy.

        The functional consists of conduction, thermal storage, surface heat-loss potentials and external laser work.
        Spatial integrals are normalized by domain volume.
        The bottom Dirichlet condition is enforced directly by the network.
        """
        vol, top = prepared['volume'], prepared['top']
        with torch.enable_grad():
            # Conduction energy in the dimensionless Kirchhoff variable.
            xv = vol['x'].detach().requires_grad_(True)
            theta = model(xv)
            T = self.Tamb + self.Tc*theta
            grad_theta = torch.autograd.grad(
                theta, xv, grad_outputs=torch.ones_like(theta), create_graph=True)[0]
            # Chain rule: grad_star(psi) = (k(T)/k_ref)*grad_star(theta).
            grad_psi = (self.material.k(T)/self.k_ref)*grad_theta
            e_grad = .5*(vol['w']*grad_psi.square().sum(dim=1, keepdim=True)).sum()
            # Incremental storage potential relative to the fixed previous temperature.
            # Backward-Euler time scaling is applied to the analytical integral.
            Tn = self.Tamb+self.Tc*vol['theta_prev']
            storage = (self.lc**2/(dt*self.k_ref*self.Tc)
                       * self._storage_integral(T, Tn, vol['Hprev']))
            e_storage = (vol['w']*storage).sum()
            # Natural boundary potential for top-surface convection and radiation.
            Ttop = self.temperature(model, top['x'])
            Btop = self._surface_primitives(Ttop)
            e_top_cool = (top['w']*Btop).sum()
            # External laser work enters negatively and is integrated separately.
            laser = prepared['laser']
            if len(laser['x']):
                Tlaser = self.temperature(model, laser['x'])
                _, Flaser = self._surface_primitives(Tlaser, need_k=True)
                # Laser quadrature weights are normalized by the full top surface area.
                # The work term uses the ambient-referenced Kirchhoff variable.
                e_top_laser = -(laser['w']*laser['q_laser']*Flaser).sum()
            else:
                e_top_laser = e_top_cool.new_zeros(())
            # Convert the top boundary contribution to dimensionless volume energy.
            scale = self.potential_surface_scale
            e_top = scale*self.area_over_volume['top']*(e_top_cool+e_top_laser)
            # Convection and radiation potentials on the four lateral surfaces.
            Tside = self.temperature(model, prepared['side_x'])
            Bside = self._surface_primitives(Tside)
            e_sides = scale*(prepared['side_w']*Bside).sum()
            # Total incremental Ritz functional minimized by the thermal network.
            total = e_grad + e_storage + e_top + e_sides
        if not return_parts:
            return total
        return total, {
            'gradient': e_grad.detach(), 'storage': e_storage.detach(),
            'top_cooling': (scale*self.area_over_volume['top']*e_top_cool).detach(),
            'laser_work': (scale*self.area_over_volume['top']*e_top_laser).detach(),
            'side_cooling': e_sides.detach()}

    ## Independent strong-form residual monitor
    def monitor_residual_loss(self, model, prepared, dt, *, chunk_size=256,
                              top_weight=2.0):
        """Evaluate dimensionless backward-Euler PDE and boundary residuals.
        The monitor is used for learning rate scheduling, while checkpoint selection uses the independent Ritz energy.
        Residual MSEs use all monitor points without energy quadrature weights.
        Chunking limits memory usage without changing the evaluated point set.
        """
        if dt <= 0:
            raise ValueError('Monitor step size dt must be positive.')
        if chunk_size < 1:
            raise ValueError('chunk_size must be a positive integer.')
        if top_weight < 0:
            raise ValueError('top_weight must be nonnegative.')

        cp_ref = float(self.material.cp(
            self.material.T_knots.new_tensor(self.Tamb)).item())
        rho = float(self.material.rho0.item())
        # Same reference time as Vanilla, chosen at lc / scan speed = 0.15 s.
        tc_ref = self.lc / self.xvel if self.xvel > 0 else 0.15
        pde_scale = rho * cp_ref * self.Tc / tc_ref
        flux_scale = self.k_ref * self.Tc / self.lc
        volume = prepared['volume']
        top = prepared['top']

        def _pde_chunk(x, Hprev):
            with torch.enable_grad():
                X = x.detach().requires_grad_(True)
                theta = model(X)
                T = self.Tamb + self.Tc * theta
                dtheta = torch.autograd.grad(
                    theta, X, torch.ones_like(theta), create_graph=True
                )[0]
                lap = torch.zeros_like(theta)
                for axis in range(3):
                    second = torch.autograd.grad(
                        dtheta[:, axis:axis+1], X,
                        grad_outputs=torch.ones_like(theta),
                        create_graph=False, retain_graph=(axis < 2),
                    )[0][:, axis:axis+1]
                    lap = lap + second
                k, _, dk = self.material.k_cp_dk_dT(T)
                gradient_squared = dtheta.square().sum(dim=1, keepdim=True)
                div_flux = (self.Tc / self.lc**2) * (
                    k * lap + self.Tc * dk * gradient_squared
                )
                residual = ((self.material.H(T) - Hprev) / dt - div_flux) / pde_scale
                return residual.detach().square().sum()

        def _surface_chunk(x, qlaser, normal_axis, normal_sign):
            with torch.enable_grad():
                X = x.detach().requires_grad_(True)
                theta = model(X)
                T = self.Tamb + self.Tc * theta
                dtheta = torch.autograd.grad(
                    theta, X, torch.ones_like(theta), create_graph=False
                )[0]
                k = self.material.k(T)
                q_out = -(k * self.Tc / self.lc) * (
                    normal_sign * dtheta[:, normal_axis:normal_axis+1]
                )
                r = (q_out - self.surface_flux_loss(T))
                if qlaser is not None:
                    r = r + qlaser
                return (r / flux_scale).detach().square().sum()

        # Evaluate all monitor points in chunks while retaining input differentiation.
        def _sum_chunks(data, operation, *, laser=None, axis=None, sign=None):
            count = int(len(data))
            if not count:
                raise ValueError('Monitor contains an empty residual group.')
            sse = data.new_zeros(())
            for a in range(0, count, int(chunk_size)):
                b = min(a + int(chunk_size), count)
                if axis is None:
                    sse = sse + operation(data[a:b], laser[a:b])
                else:
                    flux = None if laser is None else laser[a:b]
                    sse = sse + operation(data[a:b], flux, axis, sign)
            return sse, count

        pde_sum, npde = _sum_chunks(
            volume['x'], _pde_chunk, laser=volume['Hprev'])
        top_sum, ntop = _sum_chunks(
            top['x'], _surface_chunk, laser=top['q_laser'], axis=2, sign=+1.)

        normals = {'x0': (0, -1.), 'x1': (0, +1.),
                   'y0': (1, -1.), 'y1': (1, +1.)}
        sides_sum = volume['x'].new_zeros(())
        nsides = 0
        for face, (axis, sign) in normals.items():
            s, n = _sum_chunks(
                prepared['sides'][face]['x'], _surface_chunk,
                axis=axis, sign=sign)
            sides_sum += s
            nsides += n

        pde = (pde_sum / npde).item()
        top_mse = (top_sum / ntop).item()
        sides = (sides_sum / nsides).item()
        total = pde + top_weight * top_mse + sides
        return float(total), {'pde': pde, 'top': top_mse, 'sides': sides}
