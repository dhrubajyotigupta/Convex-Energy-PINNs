"""Small-strain associative J2 plasticity with temperature-dependent isotropic hardening.

Temperatures are in K, stresses and moduli in Pa, and energy densities in J/m^3.
Symmetric tensors use Kelvin notation: [xx, yy, zz, sqrt(2)*yz, sqrt(2)*xz, sqrt(2)*xy].

The constitutive update supports individual and batched material points.
Previous plastic history remains fixed during global Newton iterations and is
updated only after convergence.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from material.ss316l_properties import (PLASTIC_STRAIN_KNOTS,SS316LProperties,)

## Kelvin tensor representation
# Identity tensor and deviatoric projection in Kelvin notation
# Vector dot products correspond to tensor double contractions
KELVIN_IDENTITY = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
_KELVIN_IDENTITY_OUTER = np.outer(KELVIN_IDENTITY, KELVIN_IDENTITY)
_DEVIATORIC_PROJECTION = np.eye(6, dtype=np.float64) - _KELVIN_IDENTITY_OUTER / 3.0

## Constitutive state
@dataclass(frozen=True)
class J2Result:
    """Updated constitutive state without modification of the previous history.
    Stress and plastic strain have shape (..., 6), and the consistent tangent has shape (..., 6, 6). Scalar quantities have shape (...)."""
    stress: np.ndarray
    plastic_strain: np.ndarray
    kappa: np.ndarray
    delta_gamma: np.ndarray
    trial_yield_function: np.ndarray
    updated_yield_function: np.ndarray
    is_plastic: np.ndarray
    tangent: np.ndarray | None
    incremental_energy: np.ndarray | None
    plastic_work: np.ndarray | None
    plastic_dissipation: np.ndarray | None
    hardening_energy_increment: np.ndarray | None

## Material-point utilities
def _validate_state(strain, temperature_K, plastic_strain_old, kappa_old):
    """Validate material-point inputs and broadcast them to a common shape."""
    eps = np.asarray(strain, dtype=np.float64)
    ep = np.asarray(plastic_strain_old, dtype=np.float64)
    T = np.asarray(temperature_K, dtype=np.float64)
    kap = np.asarray(kappa_old, dtype=np.float64)
    if eps.ndim < 1 or eps.shape[-1] != 6:
        raise ValueError("strain_kelvin must have last dimension 6")
    if ep.ndim < 1 or ep.shape[-1] != 6:
        raise ValueError("plastic_strain_old_kelvin must have last dimension 6")
    if not all(np.all(np.isfinite(z)) for z in (eps, ep, T, kap)):
        raise ValueError("strain, temperature and history must be finite")
    if np.any(T < 0.0):
        raise ValueError("temperature_K must be nonnegative (kelvin)")
    if np.any(kap < 0.0):
        raise ValueError("kappa_old must be nonnegative")
    shape = np.broadcast_shapes(eps.shape[:-1], ep.shape[:-1], T.shape, kap.shape)
    eps = np.broadcast_to(eps, shape + (6,))
    ep = np.broadcast_to(ep, shape + (6,))
    T = np.broadcast_to(T, shape)
    kap = np.broadcast_to(kap, shape)
    # J2 plastic strain must be deviatoric (zero trace)
    if np.any(np.abs(np.sum(ep[..., :3], axis=-1)) > 1.0e-10):
        raise ValueError("Old J2 plastic strain must be deviatoric (zero trace)")
    return eps, T, ep, kap, shape

## Analytical return mapping
def _solve_piecewise_linear_return(q_tr, G, temperature_K, kappa_old, material):
    """Solve q_tr - 3*G*dg = sigma_Y(T, kappa_old + dg).
    The piecewise linear function g(kappa) = 3*G*kappa + sigma_Y(T, kappa)
    is strictly increasing and can be inverted analytically on each segment.
    Inputs are one-dimensional arrays of plastic material points.
    """
    knots = PLASTIC_STRAIN_KNOTS
    T = np.asarray(temperature_K, dtype=np.float64).reshape(-1)
    q = np.asarray(q_tr, dtype=np.float64).reshape(-1)
    g = np.asarray(G, dtype=np.float64).reshape(-1)
    k0 = np.asarray(kappa_old, dtype=np.float64).reshape(-1)
    if q.size == 0:
        return np.empty(0), np.empty(0)

    # Evaluate the flow stress at all plastic strain knots
    sigma_at_knots = material.yield_stress(T[:, None], knots[None, :])
    mapped = 3.0 * g[:, None] * knots[None, :] + sigma_at_knots
    rhs = q + 3.0 * g * k0

    # Select the right-hand interval at a knot, including the final plateau
    seg = np.clip(np.sum(mapped <= rhs[:, None], axis=1) - 1, 0, len(knots) - 1)
    row = np.arange(q.size)
    k_left = knots[seg]
    sigma_left = sigma_at_knots[row, seg]
    seg_in_table = np.minimum(seg, len(knots) - 2)
    H_piece = (sigma_at_knots[row, seg_in_table + 1]
               - sigma_at_knots[row, seg_in_table]) / (
                   knots[seg_in_table + 1] - knots[seg_in_table])
    H_piece = np.where(seg >= len(knots) - 1, 0.0, H_piece)
    # Analytical inversion of the consistency equation on the selected segment
    k_new = k_left + (rhs - (3.0 * g * k_left + sigma_left)) / (3.0 * g + H_piece)
    dg = np.maximum(k_new - k0, 0.0)
    # Evaluate the hardening modulus at the updated plastic strain
    H_new = np.asarray(material.hardening_slope(T, k0 + dg))
    return dg, H_new

## Plastic work integration
def _flow_work_stable(material, temperature_K, kappa_old, delta_gamma):
    """Integrate flow stress over the plastic strain increment (J/m^3).
    Segment-wise integration avoids cancellation errors associated with subtracting two large cumulative work integrals."""
    T, k0, dg = np.broadcast_arrays(
        np.asarray(temperature_K, dtype=np.float64),
        np.asarray(kappa_old, dtype=np.float64),
        np.asarray(delta_gamma, dtype=np.float64),)
    k1 = k0 + dg
    work = np.zeros_like(k0)
    # Exact trapezoidal integration over intersected linear segments
    for left, right in zip(PLASTIC_STRAIN_KNOTS[:-1], PLASTIC_STRAIN_KNOTS[1:]):
        a = np.maximum(k0, left)
        b = np.minimum(k1, right)
        width = np.maximum(b - a, 0.0)
        if np.any(width > 0.0):
            sa = material.yield_stress(T, a)
            sb = material.yield_stress(T, b)
            work += 0.5 * (sa + sb) * width
    # Constant flow stress beyond the final plastic strain knot
    kmax = float(PLASTIC_STRAIN_KNOTS[-1])
    beyond = np.maximum(k1 - np.maximum(k0, kmax), 0.0)
    work += material.yield_stress(T, kmax) * beyond
    return work

## J2 constitutive update
def j2_update(
    strain_kelvin,
    temperature_K,
    plastic_strain_old_kelvin,
    kappa_old,
    material: SS316LProperties,
    *,
    compute_tangent: bool = True,
    compute_energy: bool = True,) -> J2Result:
    """Perform the J2 radial return with temperature-dependent isotropic hardening.
    Inputs are total strain, current temperature and previous plastic history.
    The returned state includes stress, plastic strain, accumulated plastic
    strain and, optionally, the consistent tangent and incremental energy.
    The previous converged history must remain fixed throughout each global
    Newton solve. The caller commits the updated history after convergence.
    """
    if material is None:
        raise ValueError("Pass the same SS316LProperties object used by the FEM solver")
    eps, T, ep0, k0, shape = _validate_state(
        strain_kelvin, temperature_K, plastic_strain_old_kelvin, kappa_old)
    # Temperature-dependent elastic moduli and thermal strain
    K, G = material.elastic_moduli(T)
    K = np.broadcast_to(np.asarray(K, dtype=np.float64), shape)
    G = np.broadcast_to(np.asarray(G, dtype=np.float64), shape)
    beta = np.broadcast_to(np.asarray(material.thermal_strain(T)), shape)
    # Elastic predictor using the previous plastic strain
    trial_elastic_strain = eps - ep0 - beta[..., None] * KELVIN_IDENTITY
    tr_e = np.sum(trial_elastic_strain[..., :3], axis=-1)
    dev_e = trial_elastic_strain - (tr_e / 3.0)[..., None] * KELVIN_IDENTITY
    # Trial deviatoric stress and von Mises equivalent stress
    s_tr = 2.0 * G[..., None] * dev_e
    q_tr = np.sqrt(1.5 * np.sum(s_tr * s_tr, axis=-1))
    # Trial yield function
    f_tr = q_tr - material.yield_stress(T, k0)
    # Plastic multiplier from the consistency condition
    plastic = f_tr > 0.0
    dg = np.zeros(shape, dtype=np.float64)
    H_new = np.zeros(shape, dtype=np.float64)
    if np.any(plastic):
        dgp, Hp = _solve_piecewise_linear_return(
            q_tr[plastic], G[plastic], T[plastic], k0[plastic], material
        )
        dg[plastic] = dgp
        H_new[plastic] = Hp
    # Update accumulated equivalent plastic strain
    k_new = k0 + dg
    # Radial return factor; hydrostatic states do not trigger J2 yielding
    ratio = np.divide(3.0 * G * dg, q_tr, out=np.zeros_like(dg), where=q_tr > 0.0)
    theta = 1.0 - ratio
    # Corrected stress with unchanged hydrostatic contribution
    stress = (K * tr_e)[..., None] * KELVIN_IDENTITY + theta[..., None] * s_tr
    # Plastic strain increment from the associative flow rule
    ep_new = ep0 + np.divide(
        (1.5 * dg)[..., None] * s_tr,
        q_tr[..., None],
        out=np.zeros(shape + (6,), dtype=np.float64),
        where=q_tr[..., None] > 0.0)
    # Updated equivalent stress and yield function
    q_new = q_tr - 3.0 * G * dg
    f_new = q_new - material.yield_stress(T, k_new)
    # Algorithmic tangent at fixed temperature and previous plastic history
    # One-sided derivatives are used at yield and hardening transitions
    tangent = None
    # Elastic stiffness tensor in Kelvin notation
    if compute_tangent:
        tangent = (K[..., None, None] * _KELVIN_IDENTITY_OUTER
                   + (2.0 * G)[..., None, None] * _DEVIATORIC_PROJECTION)
        # Consistent tangent for plastic material points
        if np.any(plastic):
            dev_norm = np.sqrt(np.sum(s_tr[plastic] ** 2, axis=-1))
            unit_s = s_tr[plastic] / dev_norm[:, None]
            theta_bar = 3.0 * G[plastic] / (3.0 * G[plastic] + H_new[plastic]) - (
                1.0 - theta[plastic]
            )
            tangent[plastic] = (
                K[plastic, None, None] * _KELVIN_IDENTITY_OUTER
                + (2.0 * G[plastic] * theta[plastic])[:, None, None]
                * _DEVIATORIC_PROJECTION
                - (2.0 * G[plastic] * theta_bar)[:, None, None]
                * (unit_s[..., :, None] * unit_s[..., None, :])
            )
    # Reduced incremental potential at fixed previous plastic history
    # This is not the complete temperature-dependent Helmholtz free energy
    energy = plastic_work = plastic_dissipation = hardening_inc = None
    if compute_energy:
        # Plastic work, dissipation and stored hardening energy increment
        plastic_work = _flow_work_stable(material, T, k0, dg)
        yield_initial = material.yield_stress(T, 0.0)
        plastic_dissipation = yield_initial * dg
        hardening_inc = plastic_work - plastic_dissipation
        # Volumetric elastic energy + deviatoric elastic energy + plastic work
        # W = 0.5*K*tr_e^2 + q_new^2/(6*G) + plastic_work
        energy = 0.5 * K * tr_e * tr_e + q_new * q_new / (6.0 * G) + plastic_work
    # Return the updated state without modifying the previous history
    return J2Result(
        stress=np.array(stress, copy=True),
        plastic_strain=np.array(ep_new, copy=True),
        kappa=np.array(k_new, copy=True),
        delta_gamma=np.array(dg, copy=True),
        trial_yield_function=np.array(f_tr, copy=True),
        updated_yield_function=np.array(f_new, copy=True),
        is_plastic=np.array(plastic, copy=True),
        tangent=np.array(tangent, copy=True) if tangent is not None else None,
        incremental_energy=np.array(energy, copy=True) if energy is not None else None,
        plastic_work=np.array(plastic_work, copy=True) if plastic_work is not None else None,
        plastic_dissipation=(np.array(plastic_dissipation, copy=True)
                             if plastic_dissipation is not None else None),
        hardening_energy_increment=(np.array(hardening_inc, copy=True)
                                    if hardening_inc is not None else None))