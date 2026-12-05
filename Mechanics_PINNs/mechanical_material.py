"""Differentiable SS316L material properties for the mechanical PINNs.

The material tables are shared with FEM_Mechanics and loaded as PyTorch tensors for CPU or GPU evaluation. The implementation includes temperature-
dependent elasticity, thermal expansion and isotropic plastic hardening.

Temperature is in K, stress and elastic moduli are in Pa, and energy density is in J/m^3.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from torch import nn


class MechanicalMaterial(nn.Module):
    """FEM-consistent, differentiable PyTorch mechanical properties."""

    def __init__(self, dtype=None):
        super().__init__()

        # Load the shared mechanical material properties.
        source = (Path(__file__).resolve().parent.parent / "FEM_Mechanics"
                  / "material" / "ss316l_properties.py")
        if not source.is_file():
            raise FileNotFoundError(f"FEM mechanical material not found: {source}")

        spec = spec_from_file_location("study_b_ss316l_fem_properties", source)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load FEM mechanical material: {source}")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        fem = module.SS316LProperties()

        dtype = torch.get_default_dtype() if dtype is None else dtype
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64")

        # Store the material tables as non-trainable tensors.
        arrays = {
            "E_temp_C": fem.elastic_temperature_C,
            "E_table_Pa": fem.elastic_modulus_pa,
            "alpha_table": fem.alpha_secant_per_K,
            "flow_temp_C": fem.flow_temperature_C,
            "plastic_strain_knots": module.PLASTIC_STRAIN_KNOTS,
            "flow_table_Pa": fem._flow_grid_pa,
            "flow_slopes_Pa": fem._flow_slopes_pa,
            "flow_integrals": fem._flow_integral_j_m3,
        }
        for name, values in arrays.items():
            self.register_buffer(name, torch.as_tensor(values, dtype=dtype).clone())

        self.nu = float(fem.nu)
        self.T_initial = float(fem.t_initial_K)
        self.T_cutoff = float(fem.t_cutoff_K)
        self.T_alpha_ref = float(module.T_REF_K)
        self.register_buffer(
            "alpha_initial",
            torch.tensor(fem.alpha_secant(fem.t_initial_K), dtype=dtype),
        )

    @staticmethod
    def _interval(knots, x):
        """Right-hand segment at interior knots; clamp interpolation to endpoints."""
        index = torch.searchsorted(knots, x.contiguous(), right=True) - 1
        index = index.clamp(0, knots.numel() - 2)
        weight = ((x - knots[index]) / (knots[index + 1] - knots[index]))
        return index, weight.clamp(0.0, 1.0)

    def effective_temperature(self, T):
        """Apply the effective-solid temperature cutoff for mechanics."""
        return T.clamp(max=self.T_cutoff)

    def youngs_modulus(self, T):
        """Temperature-dependent Young's modulus E(T) [Pa]."""
        t = self.effective_temperature(T) - 273.15
        i, w = self._interval(self.E_temp_C, t)
        return self.E_table_Pa[i] + w * (self.E_table_Pa[i + 1] - self.E_table_Pa[i])

    def alpha_secant(self, T):
        """20 C-referenced secant thermal expansion coefficient [1/K]."""
        t = self.effective_temperature(T) - 273.15
        i, w = self._interval(self.E_temp_C, t)
        return self.alpha_table[i] + w * (self.alpha_table[i + 1] - self.alpha_table[i])

    def thermal_strain(self, T):
        """Isotropic scalar thermal strain, zero at the initial 298 K state."""
        teff = self.effective_temperature(T)
        return (self.alpha_secant(teff) * (teff - self.T_alpha_ref)
                - self.alpha_initial * (self.T_initial - self.T_alpha_ref))

    def elastic_moduli(self, T):
        """Return bulk modulus K and shear modulus G [Pa], as in FEM."""
        E = self.youngs_modulus(T)
        return E / (3.0 * (1.0 - 2.0 * self.nu)), E / (2.0 * (1.0 + self.nu))

    def _flow_indices(self, T, kappa):
        """Broadcast inputs and find temperature/plastic-strain table segments."""
        kappa = torch.as_tensor(kappa, dtype=T.dtype, device=T.device)
        t, k = torch.broadcast_tensors(self.effective_temperature(T) - 273.15,
                                       kappa)
        ti, tw = self._interval(self.flow_temp_C, t)
        kclip = k.clamp(max=float(self.plastic_strain_knots[-1]))
        ki, _ = self._interval(self.plastic_strain_knots, kclip)
        dk = kclip - self.plastic_strain_knots[ki]
        return k, ti, tw, ki, dk

    def yield_stress(self, T, kappa):
        """Tabulated J2 flow stress sigma_Y(T,kappa) [Pa]."""
        _, ti, tw, ki, dk = self._flow_indices(T, kappa)
        s0 = self.flow_table_Pa[ti, ki] + self.flow_slopes_Pa[ti, ki] * dk
        s1 = self.flow_table_Pa[ti + 1, ki] + self.flow_slopes_Pa[ti + 1, ki] * dk
        return (1.0 - tw) * s0 + tw * s1

    def hardening_slope(self, T, kappa):
        """Right derivative d(sigma_Y)/d(kappa) [Pa]; zero on final plateau."""
        k, ti, tw, ki, _ = self._flow_indices(T, kappa)
        h0 = self.flow_slopes_Pa[ti, ki]
        h1 = self.flow_slopes_Pa[ti + 1, ki]
        return torch.where(
            k >= self.plastic_strain_knots[-1],
            torch.zeros_like(k),
            (1.0 - tw) * h0 + tw * h1,
        )

    def flow_work(self, T, kappa):
        """Integral from 0 to kappa of sigma_Y(T,s) ds [J/m^3]."""
        k, ti, tw, ki, dk = self._flow_indices(T, kappa)

        def integral(row):
            val = (self.flow_integrals[row, ki]
                   + self.flow_table_Pa[row, ki] * dk
                   + 0.5 * self.flow_slopes_Pa[row, ki] * dk.square())
            return val + self.flow_table_Pa[row, -1] * (
                k - self.plastic_strain_knots[-1]).clamp(min=0.0)

        return (1.0 - tw) * integral(ti) + tw * integral(ti + 1)

    def plastic_work_increment(self, T, kappa_old, delta_gamma):
        """Stable integral of flow stress over a J2 plastic increment [J/m^3].

        Direct integration avoids subtracting two nearly equal accumulated
        energies. One temperature lookup handles all strain-table intervals.
        """
        k0 = torch.as_tensor(kappa_old, dtype=T.dtype, device=T.device)
        dg = torch.as_tensor(delta_gamma, dtype=T.dtype, device=T.device)
        T, k0, dg = torch.broadcast_tensors(T, k0, dg)
        k1 = k0 + dg

        ti, tw = self._interval(self.flow_temp_C,
                                self.effective_temperature(T) - 273.15)
        # Stress and slope on each tabulated plastic-strain interval.
        stress = ((1.0 - tw[..., None]) * self.flow_table_Pa[ti]
                  + tw[..., None] * self.flow_table_Pa[ti + 1])
        slope = ((1.0 - tw[..., None]) * self.flow_slopes_Pa[ti]
                 + tw[..., None] * self.flow_slopes_Pa[ti + 1])

        knots = self.plastic_strain_knots
        a = torch.maximum(k0[..., None], knots[:-1])
        b = torch.minimum(k1[..., None], knots[1:])
        width = (b - a).clamp(min=0.0)
        work = (width * (stress[..., :-1]
                         + slope * (a - knots[:-1] + 0.5 * width))).sum(-1)

        # Beyond the last plastic-strain knot the flow stress is constant.
        beyond = (k1 - torch.maximum(k0, knots[-1])).clamp(min=0.0)
        return work + stress[..., -1] * beyond

## Material verification
if __name__ == "__main__":
    # Check the ambient state, high-temperature cutoff and thermal strain gradient.
    m = MechanicalMaterial(dtype=torch.float64)
    T = torch.tensor([298.0, 1673.15, 1800.0],
                     dtype=torch.float64, requires_grad=True)
    assert abs(m.thermal_strain(T)[0].item()) < 1e-14
    assert abs(m.youngs_modulus(T)[1].item() - 2.0e9) < 1e-6
    assert abs(m.youngs_modulus(T)[2].item() - 2.0e9) < 1e-6
    assert abs(m.yield_stress(T, 0.0)[1].item() - 2.7e6) < 1e-5
    grad = torch.autograd.grad(m.thermal_strain(T).sum(), T)[0]
    assert torch.isfinite(grad).all()
    print("PASS: FEM-consistent mechanical material and PyTorch gradients")
