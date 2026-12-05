"""Shared SS316L thermal properties for the Vanilla and Thermal Energy PINNs.

Thermal conductivity and specific heat capacity are evaluated using piecewise-linear interpolation with constant extrapolation beyond the tabulated temperature range.
Sensible enthalpy is integrated analytically from the reference temperature.

All quantities are expressed in SI units, with temperature in Kelvin.
"""

import csv
from pathlib import Path

import torch
from torch import nn


class ThermalMaterial(nn.Module):
    """Differentiable temperature-dependent thermal properties with CPU and GPU support."""

    def __init__(self, csv_path=None, rho0=7950.0, T_ref=298.0):
        super().__init__()
        # Load the shared material table.
        if csv_path is None:
            csv_path = Path(__file__).resolve().with_name("material.csv")

        with open(csv_path, newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))

        if len(rows) < 2:
            raise ValueError("material.csv must contain at least two rows.")

        try:
            temperatures = [float(r["T_K"]) for r in rows]
            conductivities = [float(r["k_W_m_K"]) for r in rows]
            heat_capacities = [float(r["cp_J_kg_K"]) for r in rows]
        except (KeyError, ValueError) as exc:
            raise ValueError("Invalid material.csv columns or entries.") from exc

        if any(b <= a for a, b in zip(temperatures, temperatures[1:])):
            raise ValueError("Material temperatures must increase strictly.")
        if any(v <= 0 for v in conductivities + heat_capacities):
            raise ValueError("k and cp must be positive everywhere in the table.")
        if rho0 <= 0:
            raise ValueError("rho0 must be positive.")
        ## Material properties
        dtype = torch.get_default_dtype()
        dtype = torch.get_default_dtype()
        T_knots = torch.tensor(temperatures, dtype=dtype)
        k_knots = torch.tensor(conductivities, dtype=dtype)
        cp_knots = torch.tensor(heat_capacities, dtype=dtype)

        # Precompute slopes for exact piecewise-linear interpolation. These
        # tensors move with .to(device) because they are registered buffers.
        dT = T_knots[1:] - T_knots[:-1]
        k_slopes = (k_knots[1:] - k_knots[:-1]) / dT
        cp_slopes = (cp_knots[1:] - cp_knots[:-1]) / dT

        ## Sensible enthalpy
        # Integrate cp(T) from the first tabulated temperature.
        segment_integrals = 0.5 * (cp_knots[:-1] + cp_knots[1:]) * dT
        cp_integral_knots = torch.cat((
            torch.zeros(1, dtype=dtype),
            torch.cumsum(segment_integrals, dim=0)))

        # Ambient/reference temperature is 298 K, while the first material
        # knot is 298.15 K. Thus the reference integral is -0.15*470 J/kg.
        # Compute it generically, including references inside/above the table.
        ref = float(T_ref)
        ref_tensor = torch.tensor(ref, dtype=dtype)
        if ref <= temperatures[0]:
            reference_integral = (ref_tensor - T_knots[0]) * cp_knots[0]
        elif ref >= temperatures[-1]:
            reference_integral = (
                cp_integral_knots[-1]
                + (ref_tensor - T_knots[-1]) * cp_knots[-1]
            )
        else:
            import bisect
            i = bisect.bisect_right(temperatures, ref) - 1
            delta = ref_tensor - T_knots[i]
            reference_integral = (
                cp_integral_knots[i]
                + cp_knots[i] * delta
                + 0.5 * cp_slopes[i] * delta * delta)

        for name, value in (
            ("T_knots", T_knots),
            ("k_knots", k_knots),
            ("cp_knots", cp_knots),
            ("k_slopes", k_slopes),
            ("cp_slopes", cp_slopes),
            ("cp_integral_knots", cp_integral_knots),
            ("reference_integral", reference_integral),
            ("rho0", torch.tensor(rho0, dtype=dtype)),
            ("T_ref", torch.tensor(T_ref, dtype=dtype))):
            self.register_buffer(name, value)

    ## Property evaluation
    def _segment(self, T):
        """Return the interpolation segment index and local temperature difference."""
        # Clip only for property evaluation, not the predicted temperature.
        T_clip = T.clamp(self.T_knots[0], self.T_knots[-1])
        i = torch.searchsorted(self.T_knots, T_clip.contiguous(), right=True)
        i = (i - 1).clamp_(0, self.T_knots.numel() - 2)
        delta = T_clip - self.T_knots[i]
        return i, delta

    def k_cp_dk_dT(self, T):
        """Evaluate k, cp, dk/dT together (one interval lookup)."""
        i, delta = self._segment(T)
        k = self.k_knots[i] + self.k_slopes[i] * delta
        cp = self.cp_knots[i] + self.cp_slopes[i] * delta
        # At the upper table knot, select the constant right branch.
        # This makes autograd through k/cp consistent with their plateau
        # extrapolation (torch.clamp alone uses a different kink convention).
        k = torch.where(T >= self.T_knots[-1], self.k_knots[-1], k)
        cp = torch.where(T >= self.T_knots[-1], self.cp_knots[-1], cp)

        # Derivative is zero on both constant-extrapolation branches. At an
        # internal knot the right-hand slope is chosen by searchsorted.
        inside = (T >= self.T_knots[0]) & (T < self.T_knots[-1])
        dk_dT = torch.where(inside, self.k_slopes[i], 0.0)
        return k, cp, dk_dT

    def k(self, T):
        """Thermal conductivity [W/(m K)]."""
        i, delta = self._segment(T)
        k = self.k_knots[i] + self.k_slopes[i] * delta
        return torch.where(T >= self.T_knots[-1], self.k_knots[-1], k)

    def cp(self, T):
        """Specific heat capacity [J/(kg K)]."""
        i, delta = self._segment(T)
        cp = self.cp_knots[i] + self.cp_slopes[i] * delta
        return torch.where(T >= self.T_knots[-1], self.cp_knots[-1], cp)

    def dk_dT(self, T):
        """Piecewise conductivity slope [W/(m K^2)], zero outside knots."""
        i, _ = self._segment(T)
        inside = (T >= self.T_knots[0]) & (T < self.T_knots[-1])
        return torch.where(inside, self.k_slopes[i], 0.0)

    ## Enthalpy evaluation
    def h(self, T):
        """Specific sensible enthalpy relative to T_ref [J/kg]."""
        i, delta = self._segment(T)
        integral = (
            self.cp_integral_knots[i]
            + self.cp_knots[i] * delta
            + 0.5 * self.cp_slopes[i] * delta.square()
        )

        # Outside the table, continue the primitive linearly with the
        # corresponding constant endpoint cp. Choose a single branch via
        # torch.where so the derivative at a table endpoint equals cp, not
        # twice cp (which can happen if clamped terms are simply added).
        below = self.cp_knots[0] * (T - self.T_knots[0])
        above = (
            self.cp_integral_knots[-1]
            + self.cp_knots[-1] * (T - self.T_knots[-1])
        )
        primitive = torch.where(
            T < self.T_knots[0], below,
            torch.where(T > self.T_knots[-1], above, integral),
        )
        return primitive - self.reference_integral

    def H(self, T):
        """Volumetric sensible enthalpy, H(T) = rho0*h(T) [J/m^3]."""
        return self.rho0 * self.h(T)

    def dH_dT(self, T):
        """Derivative of volumetric enthalpy, rho0*cp(T) [J/(m^3 K)]."""
        return self.rho0 * self.cp(T)

## Material verification
if __name__ == "__main__":
    # Set double precision before initializing the material properties..
    torch.set_default_dtype(torch.float64)
    material = ThermalMaterial()
    T = torch.tensor([298.0, 298.15, 1675.0, 1708.0, 1800.0],
                     dtype=torch.float64)
    print("T [K]        :", T.tolist())
    print("k [W/(m K)]  :", material.k(T).tolist())
    print("cp [J/(kg K)]:", material.cp(T).tolist())
    print("h [J/kg]     :", material.h(T).tolist())
    print("H [J/m^3]    :", material.H(T).tolist())
    assert abs(material.h(T)[0].item()) < 1e-10
    assert abs(material.h(T)[2].item() - 839587.7) < 1e-6
    assert abs(material.h(T)[3].item() - 865344.2) < 1e-6
    print("Material checks passed.")