"""Differentiable J2 radial return with temperature-dependent hardening.

Stress and strain tensors use Kelvin notation, consistent with the FEM implementation.
The returned plastic state is provisional and is committed only after an accepted mechanical increment."""

from dataclasses import dataclass
import math
import torch

SQRT2 = math.sqrt(2.0)
SQRT32 = math.sqrt(1.5)

@dataclass
class J2State:
    stress: torch.Tensor           # (N,6), Pa, Kelvin order xx yy zz yz xz xy
    ep: torch.Tensor               # (N,6), updated plastic strain
    kappa: torch.Tensor            # (N,), updated equivalent plastic strain
    delta_gamma: torch.Tensor      # (N,), plastic increment
    f_trial: torch.Tensor          # (N,), Pa
    f_updated: torch.Tensor        # (N,), Pa
    plastic: torch.Tensor          # (N,), bool

## Radial return
def j2_return(strain, T, ep_old, kappa_old, material):
    """Compute stress and updated plastic state for a prescribed total strain.
    Temperature is in K, stress is in Pa, and strains are dimensionless.
    The previous plastic state remains fixed during optimization."""
    T = T.reshape(-1)
    kappa_old = kappa_old.reshape(-1)
    K, G = material.elastic_moduli(T)
    eps_th = material.thermal_strain(T)

    identity = strain.new_tensor((1., 1., 1., 0., 0., 0.))
    e_trial = strain - ep_old - eps_th[:, None] * identity
    tr = e_trial[:, :3].sum(dim=1)
    dev_e = e_trial - (tr / 3.0)[:, None] * identity
    s_trial = (2.0 * G)[:, None] * dev_e
    # Regularize the deviatoric stress norm near zero to keep higher spatial derivatives finite.
    # The regularization is negligible relative to the material flow stress.
    norm_epsilon = 1e-6 if strain.dtype == torch.float64 else 1.0
    q_trial = torch.sqrt(1.5 * s_trial.square().sum(dim=1)
                         + norm_epsilon**2) - norm_epsilon
    f_trial = q_trial - material.yield_stress(T, kappa_old)
    plastic = f_trial > 0.0

    # Invert 3G*kappa + sigma_Y(T,kappa) exactly on each linear branch.
    knots = material.plastic_strain_knots
    sigma_knots = material.yield_stress(T[:, None], knots[None, :])
    rhs = q_trial + 3.0 * G * kappa_old
    mapped = 3.0 * G[:, None] * knots[None, :] + sigma_knots
    idx = ((mapped <= rhs[:, None]).sum(dim=1) - 1).clamp(0, knots.numel() - 1)
    row = torch.arange(len(T), device=T.device)
    left_k = knots[idx]
    left_stress = sigma_knots[row, idx]
    next_idx = idx.clamp(max=knots.numel() - 2)
    H = ((sigma_knots[row, next_idx + 1] - sigma_knots[row, next_idx]) /
         (knots[next_idx + 1] - knots[next_idx]))
    H = torch.where(idx == knots.numel() - 1, 0.0, H)
    k_new_trial = left_k + (rhs - 3.0 * G * left_k - left_stress) / (3.0 * G + H)
    delta_gamma = torch.where(plastic, (k_new_trial - kappa_old).clamp_min(0.0),
                              torch.zeros_like(q_trial))

    # q_trial is exactly zero under hydrostatic loading; then dg is zero too.
    q_safe = torch.where(q_trial > 0, q_trial, torch.ones_like(q_trial))
    multiplier = 1.5 * delta_gamma / q_safe
    ep_new = ep_old + multiplier[:, None] * s_trial
    kappa_new = kappa_old + delta_gamma
    q_new = q_trial - 3.0 * G * delta_gamma
    stress = (K * tr)[:, None] * identity + (1.0 - 3.0 * G * delta_gamma / q_safe)[:, None] * s_trial
    f_updated = q_new - material.yield_stress(T, kappa_new)

    return J2State(stress, ep_new, kappa_new, delta_gamma,
                   f_trial, f_updated, plastic)

## Stress tensor operations
def kelvin_to_matrix(stress):
    """Convert Kelvin stress vectors (N,6) to symmetric 3x3 tensors (N,3,3)."""
    xx, yy, zz, yz, xz, xy = stress.unbind(dim=-1)
    return torch.stack((xx, xy / SQRT2, xz / SQRT2,
                        xy / SQRT2, yy, yz / SQRT2,
                        xz / SQRT2, yz / SQRT2, zz), dim=-1).reshape(-1, 3, 3)

def von_mises(stress):
    """Equivalent von Mises stress from Kelvin vector, in Pa."""
    dev = stress.clone()
    mean = stress[:, :3].mean(dim=1, keepdim=True)
    dev = torch.cat((stress[:, :3] - mean, stress[:, 3:]), dim=1)
    return SQRT32 * torch.linalg.vector_norm(dev, dim=1)
