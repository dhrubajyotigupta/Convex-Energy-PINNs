"""Numerical verification of the thermomechanical FEM implementation.
Includes material-point constitutive checks, three-dimensional FEM patch tests, free thermal expansion, heating and cooling tests, clamp release, checkpoint
recovery, verification using the prescribed FEM7 temperature history, and supplementary analysis of completed FEM simulations.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
from material.ss316l_properties import SS316LProperties
from j2_plasticity import KELVIN_IDENTITY, j2_update
from mechanical_fem import FenicsMechanics, CampaignMechanics
from mechanical_fem import AMBIENT, LY, LZ, ROOT, RESULTS_DIR, CONFIGS
import tempfile
import hashlib
import math
import csv

## Material-point verification
def _check_close(name, x, y, *, rtol=1e-8, atol=1e-6):
    np.testing.assert_allclose(x, y, rtol=rtol, atol=atol, err_msg=name)

def run_material_point_checks() -> None:
    m = SS316LProperties()
    ep0 = np.zeros(6, dtype=np.float64)
    k0 = 0.0
    T0 = 298.0

    # 1. Initial stress-free state; no plasticity or dissipative work.
    z = j2_update(np.zeros(6), T0, ep0, k0, m)
    _check_close("stress-free initial state", z.stress, np.zeros(6), atol=1e-8)
    assert not bool(z.is_plastic)
    assert float(z.delta_gamma) == 0.0
    assert float(z.plastic_dissipation) == 0.0
    print("PASS 1: stress-free initial state")

    # 2. Free thermal expansion on the actual three-dimensional material law.
    Tf = 1200.0
    eps_free = m.thermal_strain(Tf) * KELVIN_IDENTITY
    free = j2_update(eps_free, Tf, ep0, 0.0, m)
    _check_close("free isotropic thermal expansion", free.stress, np.zeros(6), atol=1e-5)
    assert not bool(free.is_plastic)
    print("PASS 2: free 3D thermal expansion")

    # 3. J2 plasticity is insensitive to hydrostatic stress (not to temperature).
    hydro = j2_update(np.zeros(6), Tf, ep0, 0.0, m)
    assert not bool(hydro.is_plastic)
    assert abs(float(hydro.delta_gamma)) == 0.0
    _check_close("purely hydrostatic stress", hydro.stress[:3],
                 np.full(3, hydro.stress[0]), atol=1e-5)
    print("PASS 3: hydrostatic loading does not trigger J2 yielding")

    # 4. Full 3D pure shear stress produces expected von Mises normalization.
    _, G0 = m.elastic_moduli(T0)
    sigma0 = m.yield_stress(T0, 0.0)
    tau = 1.4 * sigma0 / np.sqrt(3.0)
    eps_shear = np.zeros(6)
    eps_shear[5] = np.sqrt(2.0) * tau / (2.0 * G0)  # Kelvin xy strain
    shear = j2_update(eps_shear, T0, ep0, 0.0, m)
    _check_close("trial J2 pure shear normalization",
                 shear.trial_yield_function + sigma0, np.sqrt(3.0) * tau,
                 rtol=2e-14)
    assert bool(shear.is_plastic)
    _check_close("plastic yield surface in shear", shear.updated_yield_function,
                 0.0, atol=2e-5)
    _check_close("plastic-strain increment norm",
                 np.sqrt(2.0 / 3.0) * np.linalg.norm(shear.plastic_strain - ep0),
                 shear.delta_gamma, rtol=1e-12)
    print("PASS 4: shear normalization, radial return, and flow direction")

    # 5. Temperature-dependent nonlinear hardening, nonnegative plastic work,
    #    updated yield consistency, and no mutation of previous-state input.
    old_ep = np.array([0.0006, -0.0003, -0.0003, 0.0, 0.0, 0.0])
    old_ep_saved = old_ep.copy()
    previous_k = 0.006
    T = 973.15  # 700 deg C, within NeT source curve range
    trial_eps = np.array([0.006, -0.0012, -0.0010, 0.0004, -0.0003, 0.0002])
    pl = j2_update(trial_eps, T, old_ep, previous_k, m)
    assert bool(pl.is_plastic)
    assert float(pl.delta_gamma) > 0.0
    assert float(pl.kappa) >= previous_k
    assert float(pl.plastic_dissipation) >= 0.0
    assert float(pl.hardening_energy_increment) >= -1e-5
    _check_close("yield consistency", pl.updated_yield_function, 0.0, atol=2e-4)
    _check_close("plastic strain traceless", np.sum(pl.plastic_strain[:3]), 0.0,
                 atol=1e-13)
    _check_close("history not mutated", old_ep, old_ep_saved, atol=0.0)
    assert previous_k == 0.006
    print("PASS 5: nonlinear hardening, yield consistency and dissipation")

    # 6. Derivatives of the CONDENSED incremental energy and returned stress.
    #    Do not perturb a point exactly on a yield or hardening breakpoint.
    h = 2.0e-7
    grad_w = np.empty(6)
    numerical_tangent = np.empty((6, 6))
    for i in range(6):
        shift = np.zeros(6)
        shift[i] = h
        plus = j2_update(trial_eps + shift, T, old_ep, previous_k, m,
                         compute_tangent=False, compute_energy=True)
        minus = j2_update(trial_eps - shift, T, old_ep, previous_k, m,
                          compute_tangent=False, compute_energy=True)
        grad_w[i] = (plus.incremental_energy - minus.incremental_energy) / (2*h)
        numerical_tangent[:, i] = (plus.stress - minus.stress) / (2*h)
    _check_close("dW/depsilon equals stress", grad_w, pl.stress,
                 rtol=6e-6, atol=30.0)
    _check_close("consistent tangent finite differences", numerical_tangent,
                 pl.tangent, rtol=6e-5, atol=8e3)
    _check_close("major tangent symmetry", pl.tangent, pl.tangent.T,
                 rtol=1e-12, atol=1e-5)
    print("PASS 6: incremental energy derivative and consistent tangent")

    # 7. The near-solidus effective solid has a perfectly-plastic flow curve.
    Th = 1699.0  # high end of the completed thermal reference
    eps_hot = np.array([0.015, -0.0075, -0.0075, 0.0, 0.0, 0.0])
    hot = j2_update(eps_hot, Th, ep0, 0.0, m)
    assert bool(hot.is_plastic)
    assert m.hardening_slope(Th, hot.kappa) == 0.0
    _check_close("perfect-plastic hot yield surface", hot.updated_yield_function,
                 0.0, atol=1e-5)
    print("PASS 7: near-solidus cutoff and perfect-plasticity branch")

    # 8. Vectorization matches individual 3D material-point updates.
    temperatures = np.array([298.0, 773.15, 973.15, 1699.0])
    strains = np.stack([
        np.zeros(6),
        np.array([0.003, -0.0015, -0.0015, 0, 0, 0]),
        trial_eps,
        eps_hot,
    ])
    old_history = np.stack([ep0, ep0, old_ep, ep0])
    old_kappa = np.array([0.0, 0.0, previous_k, 0.0])
    batched = j2_update(strains, temperatures, old_history, old_kappa, m)
    for j in range(len(temperatures)):
        single = j2_update(strains[j], temperatures[j], old_history[j],
                           old_kappa[j], m)
        _check_close(f"batched stress {j}", batched.stress[j], single.stress,
                     rtol=1e-13, atol=1e-5)
        _check_close(f"batched tangent {j}", batched.tangent[j], single.tangent,
                     rtol=1e-13, atol=1e-5)
        _check_close(f"batched energy {j}", batched.incremental_energy[j],
                     single.incremental_energy, rtol=1e-13, atol=1e-6)
    print("PASS 8: scalar/batched consistency")

    # 9. Randomized deterministic 3D states, including hot perfectly-plastic
    #    points and kappa values beyond the final source-table knot.
    rng = np.random.default_rng(20261115)
    n = 500
    Ts = rng.uniform(296.15, 1800.0, n)
    kolds = rng.uniform(0.0, 0.60, n)
    epolds = rng.normal(0, 0.002, (n, 6))
    epolds[:, :3] -= epolds[:, :3].mean(axis=1, keepdims=True)
    total = (rng.normal(0, 0.013, (n, 6))
             + m.thermal_strain(Ts)[:, None] * KELVIN_IDENTITY)
    rr = j2_update(total, Ts, epolds, kolds, m)
    assert np.all(rr.delta_gamma >= 0.0)
    assert np.all(rr.plastic_dissipation >= 0.0)
    assert np.all(rr.kappa >= kolds)
    assert np.max(np.abs(rr.plastic_strain[:, :3].sum(axis=1))) < 1e-13
    assert np.max(np.maximum(rr.updated_yield_function, 0.0)) < 1e-2
    np.testing.assert_allclose(rr.plastic_work,
        m.plastic_work_increment(Ts, kolds, rr.delta_gamma), rtol=1e-8,
        atol=1e-3)
    assert np.min(np.linalg.eigvalsh(rr.tangent)) > -1e-3
    print("PASS 9: randomized states, nonnegative dissipation, and tangent PSD")
    print("ALL MATERIAL-POINT J2 CHECKS PASSED")

## Free thermal expansion verification
def verify_free_expansion(thermal_dir=None):
    """Verify stress-free thermal expansion on small half and full P2 meshes."""
    mat = SS316LProperties()
    T = 650.0
    eth = mat.thermal_strain(T)

    for half in (True, False):
        with tempfile.TemporaryDirectory(prefix="free_expansion_3d_") as folder:
            model = FenicsMechanics(
                4, 4, 2,
                half=half,
                thermal_dir=thermal_dir,
                output_dir=Path(folder))

            # Analytical displacement satisfying symmetry and release gauges
            ref = np.array([0.0, LY / 2 if half else 0.0, 0.0])
            model.u.x.array[:] = (
                eth * (model.dof_coords - ref)).reshape(-1)
            model.T[:] = T

            # Evaluate stress, energy and equilibrium residual
            out, W = model._eval(tangent=True, energy=True)
            r = model._residual(model.release_bcs)
            residual = float(r.norm())
            r.destroy()

            # Check stress-free expansion and absence of plastic flow
            maxsig = float(np.max(np.abs(out.stress)))
            strain_scale = mat.youngs_modulus(T) * abs(eth)
            err = maxsig / max(strain_scale, 1.0)

            assert residual < 1e-6, (half, residual)
            assert err < 1e-9, (half, maxsig, err)
            assert np.max(np.abs(out.kappa)) < 1e-12
            assert np.max(np.abs(out.delta_gamma)) < 1e-12
            assert abs(W) < 1e-9, (half, W)

            print(
                f'PASS: 3D P2 free expansion {"HALF" if half else "FULL"} '
                f'at {T:g} K: max|sigma|={maxsig:.3e} Pa, '
                f'relative={err:.3e}, residual={residual:.3e} N, kappa=0',
                flush=True)

    print("ALL 3D FREE-EXPANSION PATCH CHECKS PASSED", flush=True)

## Solver verification
def smoke_half(thermal_dir=None, output_dir=None, *, newton_rtol=1e-8,
               newton_atol_N=1e-7, ksp_rtol=1e-9):
    """Check the P2 solver through heating, cooling and release on a small mesh."""
    model = FenicsMechanics(4, 4, 2, thermal_dir=thermal_dir,
                          output_dir=output_dir or RESULTS_DIR / "verification" / "fenicsx_step6_smoke",
                          newton_rtol=newton_rtol, newton_atol_N=newton_atol_N,
                          ksp_rtol=ksp_rtol)
    model.verify_kinematics_and_quadrature()
    center=np.array([0.014,LY/2,LZ])
    # Synthetic 3D material-field verification, same actual substrate geometry.
    xyz=model.q_xyz
    shaped=np.exp(-((xyz[:,0]-center[0])/.004)**2
                  -((xyz[:,1]-center[1])/.002)**2
                  -((xyz[:,2]-center[2])/.0016)**2)
    for t,amp in [(1.0,400.),(2.0,900.),(3.0,400.),(4.0,0.)]:
        r=model.solve_equilibrium(AMBIENT+amp*shaped,label=f"smoke_t{t}")
        print("Smoke:",t,r,flush=True)
    print("Smoke clamped closure:",model.solve_equilibrium(
        np.full_like(shaped,AMBIENT),label="smoke_298K"),flush=True)
    print("Smoke capture:",model._capture_clamped(),flush=True)
    for lam in np.linspace(.9,0.,10):
        r=model.solve_equilibrium(np.full_like(shaped,AMBIENT),
                                  force_scale=float(lam),release=True,
                                  label=f"smoke_rel_{lam:.2f}")
        model.release_dissipation_total += r["dissipation_increment_J"]
        print("Smoke release:",lam,r["residual_N"],flush=True)
    assert np.max(model.kappa)>=0
    assert np.isfinite(model._top_flatness())
    out,_=model._eval(tangent=False,energy=True)
    check=model._release_audit(out)
    if check['release_max_delta_kappa']<0 or check['gauge_reaction_norm_N']<0:
        raise RuntimeError('Invalid released-state diagnostics')
    print('SMOKE release audit:',json.dumps(check),flush=True)
    print("FENICSX 3D J2 + RELEASE SMOKE PASSED",flush=True)

def smoke_full(thermal_dir=None, output_dir=None):
    """Small full-domain test, independent from the production full mesh."""
    model = FenicsMechanics(
        4, 4, 2, half=False, thermal_dir=thermal_dir,
        output_dir=output_dir or RESULTS_DIR / "verification" / "fenicsx_full_domain_smoke")
    model.verify_kinematics_and_quadrature()
    xyz = model.q_xyz
    center = np.array([0.014, LY/2, LZ])
    envelope = np.exp(-((xyz[:, 0] - center[0]) / .004)**2
                      -((xyz[:, 1] - center[1]) / .002)**2
                      -((xyz[:, 2] - center[2]) / .0016)**2)
    for label, amp in (("heat1",400.), ("heat2",900.), ("cool1",400.), ("cool2",0.)):
        event = model.solve_equilibrium(AMBIENT + amp*envelope, label=label)
        print(f"FULL-DOMAIN SMOKE {label}: Newton={event['newton_iterations']} "
              f"residual={event['relative_residual']:.2e}", flush=True)
    model.solve_equilibrium(np.full_like(envelope,AMBIENT),label="close")
    print("FULL-DOMAIN SMOKE reaction:",model._capture_clamped(),flush=True)
    for frac in np.linspace(.9,0.,10):
        event = model.solve_equilibrium(np.full_like(envelope,AMBIENT),
                        force_scale=float(frac),release=True,label=f"release_{frac:.2f}")
        model.release_dissipation_total += event["dissipation_increment_J"]
        print(f"FULL-DOMAIN SMOKE release {frac:.2f}: "
              f"r={event['residual_N']:.2e}",flush=True)
    if not np.isfinite(model._top_flatness()):
        raise RuntimeError("Full-domain flatness nonfinite")
    out,_=model._eval(tangent=False,energy=True)
    print("FULL RELEASE AUDIT:",model._release_audit(out),flush=True)
    print("FULL-DOMAIN 3D J2 + RELEASE SMOKE PASSED",flush=True)

def smoke_campaign_io(thermal_dir=None):
    """Check history output, restart, and release audits on small half/full meshes."""
    for half in (True,False):
        with tempfile.TemporaryDirectory(prefix='studyB_campaign_smoke_') as td:
            # Use a small mesh, but the exact production subclass methods.
            model=CampaignMechanics.__new__(CampaignMechanics)
            FenicsMechanics.__init__(
                model,4,4,2,half=half,thermal_dir=thermal_dir,output_dir=Path(td))
            model.name='SMOKE_HALF' if half else 'SMOKE_FULL'
            model.stride=1
            model.metadata['name']=model.name
            model.snapshotdir=model.output/'history_snapshots'
            model.probe_backup=model.output/'probe_history_checkpoint_backup.h5'
            if not np.allclose(model.probe_targets[:,1],LY/2-.0002):
                raise RuntimeError('CAMPAIGN SMOKE: probe y-coordinates not physical-track aligned')
            model.verify_kinematics_and_quadrature()
            model._write_history_record(0,0.0,snapshot=True)
            model.checkpoint()
            xyz=model.q_xyz
            c=np.asarray([.014,LY/2,LZ])
            envelope=np.exp(-((xyz[:,0]-c[0])/.004)**2
                            -((xyz[:,1]-c[1])/.002)**2
                            -((xyz[:,2]-c[2])/.0016)**2)
            for lev,amp in enumerate((400.,900.,400.,0.),start=1):
                model.solve_equilibrium(AMBIENT+amp*envelope,
                                        label=f'campaign_smoke_{lev}')
                model.level=lev
                model._write_history_record(lev,float(lev))
                if lev%2==0:model.checkpoint()
            model.solve_equilibrium(np.full_like(envelope,AMBIENT),label='close_298')
            model._capture_clamped()
            model.stage='releasing'
            model.checkpoint()
            for frac in np.linspace(.9,0.,10):
                ev=model.solve_equilibrium(np.full_like(envelope,AMBIENT),
                        force_scale=float(frac),release=True,label=f'release_{frac:.2f}')
                model.release_dissipation_total+=ev['dissipation_increment_J']
                model.release_fraction=float(frac)
            model.stage='done'
            model.checkpoint()
            summary={'name':model.name,'loading_increment_count':4,
                     'released_bottom_constraints':True}
            model._save_final(summary)
            if summary.get('release_audit_passed') is not True:
                raise RuntimeError('CAMPAIGN SMOKE: release audit failed')
            snap=model.snapshotdir/'level_000.h5'
            if not snap.is_file() or not model.probe_backup.is_file():
                raise RuntimeError('CAMPAIGN SMOKE: snapshot/backup missing')
            with h5py.File(model.probepath,'r') as h:
                if not all(f'level_{i:03d}' in h for i in range(5)):
                    raise RuntimeError('CAMPAIGN SMOKE: missing probe records')
            # Verify restart and history trimming with unchanged source hashes.
            model.resume()
            with h5py.File(model.output/'final_fields.h5','r') as h:
                if 'stress_released_kelvin_Pa' not in h:
                    raise RuntimeError('CAMPAIGN SMOKE: no released stresses written')
            # Verify that a corrupt appendable probe file can be restored
            # from the checkpoint-aligned backup.
            model.probepath.write_bytes(b'CORRUPT-HDF5-TEST')
            model._trim_history_after_resume()
            with h5py.File(model.probepath,'r') as h:
                if f'level_{model.level:03d}' not in h:
                    raise RuntimeError('CAMPAIGN SMOKE: probe backup restoration failed')
            # Deliberately fail a physical audit: the final fields and summary
            # must still be saved, but the routine MUST raise nonzero.
            original=model._release_audit
            def fail_audit(_):
                raise RuntimeError('INTENTIONAL_AUDIT_FAILURE_TEST')
            model._release_audit=fail_audit
            try:
                try:
                    model._save_final(summary.copy())
                except RuntimeError as error:
                    if 'INTENTIONAL_AUDIT_FAILURE_TEST' not in str(error):
                        raise
                else:
                    raise RuntimeError('CAMPAIGN SMOKE: audit failure incorrectly accepted')
                if not (model.output/'final_fields.h5').exists():
                    raise RuntimeError('CAMPAIGN SMOKE: final fields lost on audit failure')
                saved=json.loads((model.output/'run_summary.json').read_text())
                if saved.get('release_audit_passed') is not False:
                    raise RuntimeError('CAMPAIGN SMOKE: failing audit not recorded')
            finally:
                model._release_audit=original
            print(f'PASS: campaign subclass IO + audit + restart + crash recovery '
                  f"{'HALF' if half else 'FULL'}",flush=True)
    print('FENICSX CAMPAIGN SUBCLASS SMOKE PASSED',flush=True)


def thermal_pilot(thermal_dir=None, output_dir=None, *, newton_rtol=1e-8,
                  newton_atol_N=1e-7, ksp_rtol=1e-9):
    """Solve the first four actual FEM7 increments on a small half-domain mesh."""
    model = FenicsMechanics(4, 4, 2, thermal_dir=thermal_dir,
                          output_dir=output_dir or RESULTS_DIR / "verification" / "fenicsx_step6_fem7_pilot",
                          newton_rtol=newton_rtol, newton_atol_N=newton_atol_N,
                          ksp_rtol=ksp_rtol)
    model.verify_kinematics_and_quadrature()
    for lev in range(1, 5):
        event = model.solve_equilibrium(model.reader.at_points(model.mapping, lev),
                                        label=f"pilot_FEM7_{lev}")
        model.level = lev
        print(json.dumps({"level": lev, "time_s": float(model.times[lev]), **event}), flush=True)
    print("FEM7 FEniCSx first-four-increments pilot complete (not a reference).", flush=True)

## Completed-run verification
def validate_run(name, run_dir=None, *, archived=False,
                 require_completed=True):
    """Check the integrity of saved mechanical FEM results."""

    if name not in CONFIGS:
        raise ValueError(f"Unknown supported run: {name}")

    count = 380 // CONFIGS[name][-1]
    path = (
        Path(run_dir).expanduser().resolve()
        if run_dir is not None
        else RESULTS_DIR / name
    )
    ck = path / "checkpoint.h5"
    if not ck.is_file():
        raise FileNotFoundError(ck)
    with h5py.File(ck,"r") as h:
        meta=json.loads(h.attrs["metadata"])
        stage=str(h.attrs["stage"])
        level=int(h.attrs["level"])
        lam=float(h.attrs["release_fraction"])
        if meta["name"]!=name:
            raise RuntimeError("Run identifier does not match checkpoint")
        if not np.isfinite(h["u"][:]).all():
            raise RuntimeError("Nonfinite checkpoint displacements")
        kapp=h["kappa"][:]
        if not np.isfinite(kapp).all() or np.min(kapp)<-1e-12:
            raise RuntimeError("Invalid accumulated plastic strain")
    # Verify current source identity for newly generated simulations
    if not archived:
        for filename, expected in meta["source_hashes"].items():
            source = ROOT / filename
            if not source.is_file():
                raise RuntimeError(f"Missing source: {filename}")

            actual = hashlib.sha256(source.read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError(
                    f"Checkpoint physics/source hash mismatch: {filename}")
    else:
        print(
            "ARCHIVED RUN: checking output consistency, "
            "not identity with current source files.",
            flush=True)
    found={"run":name,"stage":stage,"level":level,
           "release_fraction":lam,"max_kappa":float(np.max(kapp)),
           "expected_loading_increments":count}
    found["archived_run"] = archived
    found["current_source_hashes_verified"] = not archived
    if not require_completed:
        return found
    if stage != "done" or level != 380 or not math.isfinite(lam) or abs(lam) > 1e-10:
        raise RuntimeError(f"Incomplete final state: {found}")
    final=path/"final_fields.h5"
    summaryfile=path/"run_summary.json"
    if not summaryfile.is_file() or not final.is_file():
        raise RuntimeError("Missing final_fields.h5 or run_summary.json")
    summary=json.loads(summaryfile.read_text())
    if summary["name"]!=name or summary["loading_increment_count"]!=count:
        raise RuntimeError("Run summary name or increment count invalid")
    if summary.get("released_bottom_constraints") is not True:
        raise RuntimeError("Bottom support may not have been removed")
    if summary.get("rigid_modes_remaining") != 0:
        raise RuntimeError("Released stiffness retains an algebraic rigid mode")
    if summary.get("rigid_modes_removed_by_point_gauges") != (6 if name.endswith("_FULL") else 3):
        raise RuntimeError("Unexpected gauge count")
    if summary.get('release_audit_passed') is not True:
        raise RuntimeError('Release audit failed (final fields saved for diagnosis): '
                           + str(summary.get('release_audit_error','unknown')))
    for k in ("released_residual_N","released_yield_violation_post_return_Pa",
              "max_kappa_released","released_top_flatness_m",
              "release_max_delta_kappa","gauge_reaction_norm_N",
              "max_mean_stress_to_peak_kelvin_stress_ratio",
              "gauge_reaction_to_clamp_reaction_ratio",):
        if not math.isfinite(float(summary[k])):
            raise RuntimeError(f"Invalid final summary field {k}")
    # A post-return violation checks admissibility only, not correctness of
    # return mapping: the independent material-point tangent/energy tests do that.
    # Tolerance is stress-scaled near floating-point roundoff, never 2.1 kPa.
    # The registered intermediate history is essential for accuracy-evolution
    # claims, not optional decoration. Validate ALL specified snapshots.
    snapshot_levels=sorted(set(range(0,381,20)) | {240,380})
    for lev in snapshot_levels:
        snapshot=path/'history_snapshots'/f'level_{lev:03d}.h5'
        if not snapshot.exists():
            raise RuntimeError(f'Missing independent atomic snapshot {snapshot}')
        with h5py.File(snapshot,'r') as h:
            if int(h.attrs['level']) != lev or not all(
                k in h for k in ('u_dof_m','stress_kelvin_Pa',
                                 'plastic_strain_kelvin','kappa','quadrature_xyz_m')):
                raise RuntimeError(f'Incomplete or invalid snapshot: {snapshot}')
            if json.loads(h.attrs['metadata']) != meta:
                raise RuntimeError(f'Snapshot source fingerprint mismatch: {snapshot}')
    stride=380//count
    expected_probe_levels=range(0,381,stride)
    for probe in (path/'probe_history.h5',
                  path/'probe_history_checkpoint_backup.h5'):
        if not probe.is_file():
            raise RuntimeError(f'Missing probe history or backup: {probe}')
        with h5py.File(probe,'r') as h:
            if json.loads(h.attrs['metadata']) != meta:
                raise RuntimeError(f'Probe history source mismatch: {probe}')
            missing=[lev for lev in expected_probe_levels
                     if f'level_{lev:03d}' not in h]
            if missing:
                raise RuntimeError(f'Missing {len(missing)} registered probe levels '
                                   f'in {probe}, first={missing[0]}')
    if summary['gauge_reaction_to_clamp_reaction_ratio']>1.e-5:
        raise RuntimeError('Released artificial gauge reactions are not negligible')
    if summary['max_mean_stress_to_peak_kelvin_stress_ratio']>1.e-5:
        raise RuntimeError('Mean released stress check failed')
    with h5py.File(final, "r") as h:
        if json.loads(h.attrs["metadata"]) != meta:
            raise RuntimeError("Final-field source metadata mismatch")
        peak_stress = 0.0
        for start in range(0,len(h['stress_released_kelvin_Pa']),32768):
            v=h['stress_released_kelvin_Pa'][start:start+32768]
            peak_stress=max(peak_stress,float(np.max(np.abs(v))))
        yield_roundoff_tolerance_Pa=max(1.e-6, 1.e-9*peak_stress)
        if summary['released_yield_violation_post_return_Pa']>yield_roundoff_tolerance_Pa:
            raise RuntimeError('Post-return yield-function roundoff check failed: '
                               f"{summary['released_yield_violation_post_return_Pa']} Pa > "
                               f'{yield_roundoff_tolerance_Pa} Pa')
        expected=("displacement_dof_xyz_m","displacement_released_m",
                  "quadrature_xyz_m","quadrature_weights_m3",
                  "stress_released_kelvin_Pa","plastic_strain_released_kelvin",
                  "kappa_released","peak_temperature_quadrature_K")
        for k in expected:
            if k not in h:
                raise RuntimeError(f"Missing final field: {k}")
        if h["quadrature_xyz_m"].shape[0]!=h["stress_released_kelvin_Pa"].shape[0]:
            raise RuntimeError("Stress/quadrature length mismatch")
        if h["displacement_dof_xyz_m"].shape!=h["displacement_released_m"].shape:
            raise RuntimeError("Displacement coordinate/value length mismatch")
        # Read in chunks to avoid duplicating GB-scale arrays in RAM.
        for k in ("displacement_released_m","stress_released_kelvin_Pa",
                  "plastic_strain_released_kelvin","kappa_released"):
            d=h[k]
            for start in range(0,d.shape[0],32768):
                data=d[start:start+32768]
                if not np.all(np.isfinite(data)):
                    raise RuntimeError(f"Nonfinite {k} values")
    found.update({
        "post_return_yield_roundoff_tolerance_Pa":yield_roundoff_tolerance_Pa,
        "released_residual_N":float(summary["released_residual_N"]),
        "released_yield_violation_post_return_Pa":float(summary["released_yield_violation_post_return_Pa"]),
        "max_kappa_released":float(summary["max_kappa_released"]),
        "released_top_flatness_m":float(summary["released_top_flatness_m"]),
        "cutoff_activation_quadrature_screen_flag":bool(
            summary["cutoff_activation_quadrature_screen_flag"]),
        "cutoff_activation_volume_to_plastic_volume_ratio":float(
            summary["cutoff_activation_volume_to_plastic_volume_ratio"]),
    })
    return found

## Mechanical FEM run summary
def generate_run_summary(results_dir=None, output_dir=None):
    """Summarize the completed mechanical FEM simulations."""

    results_dir = Path(results_dir or RESULTS_DIR).expanduser().resolve()
    output_dir = Path(output_dir or RESULTS_DIR / "postprocessing").resolve()

    names = (
        "P2_80_I1",
        "P2_80_I1_FULL",
        "P2_120_I1",
        "P2_120_I2",
    )

    rows = []
    reference = None

    for name in names:
        folder = results_dir / name
        summary = json.loads((folder / "run_summary.json").read_text())

        # Check completion and consistency of the simulation provenance
        with h5py.File(folder / "checkpoint.h5", "r") as h:
            meta = json.loads(h.attrs["metadata"])

            if h.attrs["stage"] != "done" or int(h.attrs["level"]) != 380:
                raise RuntimeError(f"Incomplete simulation: {name}")

        if meta["name"] != name or summary["name"] != name:
            raise RuntimeError(f"Run identity mismatch: {name}")

        shared = (
            meta["thermal_fingerprint"],
            meta["source_hashes"],
            meta["dolfinx_version"],
            meta["basix_version"],
            meta["petsc_version"],
            meta["python_version"],
        )

        if reference is None:
            reference = shared
        elif shared != reference:
            raise RuntimeError(f"Cross-run provenance mismatch: {name}")

        if summary["release_audit_passed"] is not True:
            raise RuntimeError(f"Release verification failed: {name}")

        # Retain the latest event at each loading level after restarts
        events = {}

        with (folder / "events.jsonl").open() as f:
            for line in f:
                event = json.loads(line)
                if event.get("stage") == "loading":
                    events[int(event["level"])] = event

        stride = CONFIGS[name][-1]
        expected_levels = set(range(stride, 381, stride))

        if set(events) != expected_levels:
            raise RuntimeError(f"Incomplete loading history: {name}")

        if summary["loading_increment_count"] != len(events):
            raise RuntimeError(f"Loading increment count mismatch: {name}")

        # Mesh, solver performance and released-state diagnostics
        rows.append({
            "run": name,
            "domain": "half" if CONFIGS[name][3] else "full",
            "n_tetrahedra": summary["n_tetrahedra"],
            "n_mechanical_dofs": summary["n_mechanical_dofs"],
            "n_quadrature_points": summary["n_quadrature_points"],
            "loading_increments": len(events),
            "total_newton_iterations": sum(
                e["newton_iterations"] for e in events.values()),
            "total_ksp_iterations": sum(
                e["ksp_iterations"] for e in events.values()),
            "worst_loading_relative_residual": max(
                e["relative_residual"] for e in events.values()),
            "loading_wall_h": summary["loading_elapsed_s"] / 3600,
            "closing_wall_h": summary["closing_elapsed_s"] / 3600,
            "release_wall_h": summary["release_elapsed_s"] / 3600,
            "solver_wall_h_excluding_setup":
                summary["solver_elapsed_s_excluding_setup"] / 3600,
            "released_top_flatness_um":
                summary["released_top_flatness_m"] * 1e6,
            "released_max_kappa": summary["max_kappa_released"],
            "released_equilibrium_residual_N": summary["released_residual_N"],
            "yield_violation_Pa":
                summary["released_yield_violation_post_return_Pa"],
            "release_plastic_points":
                summary["release_plastic_quadrature_points"],
            "release_max_delta_kappa": summary["release_max_delta_kappa"],
            "release_plastic_dissipation_J":
                summary["release_total_plastic_dissipation_J"],
            "mean_stress_relative":
                summary["max_mean_stress_to_peak_kelvin_stress_ratio"],
            "gauge_reaction_relative":
                summary["gauge_reaction_to_clamp_reaction_ratio"],
            "elastic_release_identity_relative_error":
                summary.get("elastic_release_identity_relative_error"),
            "peak_temperature_quadrature_K":
                summary["peak_temperature_at_mechanics_quadrature_K"],
            "plastic_volume_m3":
                summary["plastic_volume_kappa_above_1e-4_m3"],
            "cutoff_activation_volume_m3":
                summary["cutoff_activation_volume_at_mechanics_quadrature_m3"],
            "cutoff_to_plastic_volume_ratio":
                summary["cutoff_activation_volume_to_plastic_volume_ratio"],
            "cutoff_activation_flag":
                summary["cutoff_activation_quadrature_screen_flag"],
        })

        print(f"PASS: summary extracted for {name}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "run_summary.csv"

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Summary saved: {path}", flush=True)
    return rows

## Mechanical FEM symmetry comparison
def generate_symmetry_comparison(results_dir=None, output_dir=None):
    """Compare the archived half and full P2 solutions at common locations."""
    from scipy.spatial import cKDTree
    from scipy.interpolate import RegularGridInterpolator

    RESULTS = Path(results_dir or RESULTS_DIR).expanduser().resolve()
    OUT = Path(output_dir or RESULTS_DIR / "postprocessing").expanduser().resolve()
    HALF, FULL = "P2_80_I1", "P2_80_I1_FULL"
    LX, LY, LZ = 0.040, 0.008, 0.004
    YMID = LY / 2
    COORD_TOL_M = 1e-10
    PREFERRED_TIMES_S = (0.5, 1.5, 2.5, 3.5, 4.5, 6.0, 12.0)
    GRID_NX, GRID_NY_HALF = 321, 65

    # Collect tables before writing so a failed comparison does not publish partial results.
    tables = {}

    def write_csv(filename, rows, columns=None):
        columns = list(rows[0]) if columns is None else columns
        tables[filename] = (rows, columns)

    def canonical_displacement(data, xyz, label):
        """Return P2 vector DOFs in (N,3) layout, regardless of HDF5 storage.

        FEniCSx vector-function arrays are sometimes written as flat (3*N,)
        and snapshot/released arrays as (N,3). Never use flattened arrays
        in spatial filters or comparisons.
        """
        coords = np.asarray(xyz)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError(f'{label}: coordinates must be (N,3); got {coords.shape}')
        n = len(coords)
        a = np.asarray(data, dtype=np.float64)
        if a.shape == (n,3):
            return a
        if a.shape in ((3*n,), (3*n,1)):
            return a.reshape((n,3))
        raise ValueError(f'{label}: displacement has shape {a.shape}; '
                         f'expected ({n},3) or ({3*n},)')

    def load_final(name):
        rd = RESULTS/name
        summary = json.loads((rd/'run_summary.json').read_text())
        with h5py.File(rd/'final_fields.h5', 'r') as h:
            metadata = json.loads(h.attrs['metadata'])
            required = ('displacement_dof_xyz_m','displacement_released_m',
                        'quadrature_xyz_m','quadrature_weights_m3',
                        'stress_released_kelvin_Pa','plastic_strain_released_kelvin','kappa_released',
                        'clamped_u','clamped_stress','clamped_ep','clamped_kappa')
            missing = [key for key in required if key not in h]
            if missing: raise KeyError(f'{name}: missing final HDF5 datasets: {missing}')
            arrays = {key:np.asarray(h[key][:],dtype=np.float64) for key in required}
        # FEniCSx vector DOFs may be serialized as (3*N,) or (N,3).
        # Enforce (N,3) before any matching, comparison, or surface indexing.
        coords = arrays['displacement_dof_xyz_m']
        for key in ('displacement_released_m', 'clamped_u'):
            arrays[key] = canonical_displacement(arrays[key], coords, f'{name}/{key}')
        if arrays['quadrature_xyz_m'].ndim != 2 or arrays['quadrature_xyz_m'].shape[1] != 3:
            raise RuntimeError(f'{name}: invalid quadrature coordinate layout')
        nq = len(arrays['quadrature_xyz_m'])
        if arrays['quadrature_weights_m3'].shape != (nq,):
            raise RuntimeError(f'{name}: invalid quadrature-weight layout')
        for key in ('stress_released_kelvin_Pa', 'plastic_strain_released_kelvin',
                    'clamped_stress', 'clamped_ep'):
            if arrays[key].shape != (nq, 6):
                raise RuntimeError(f'{name}: unexpected {key} shape {arrays[key].shape}')
        for key in ('kappa_released', 'clamped_kappa'):
            if arrays[key].shape != (nq,):
                raise RuntimeError(f'{name}: unexpected {key} shape {arrays[key].shape}')
        for a in arrays.values():
            if not np.isfinite(a).all(): raise ValueError(f'{name}: nonfinite field data')
        if summary['loading_increment_count']!=380 or not summary['release_audit_passed']:
            raise RuntimeError(f'{name}: incomplete loading or failed release audit')
        return {'name':name,'rd':rd,'summary':summary,'meta':metadata, **arrays}

    H = load_final(HALF)
    F = load_final(FULL)
    print('Shared material/code hashes:',
          {k:(H['meta']['source_hashes'][k]==F['meta']['source_hashes'].get(k))
           for k in H['meta']['source_hashes']})
    if H['meta']['source_hashes']!=F['meta']['source_hashes']:
        raise RuntimeError('Source hashes differ between the two runs; comparison is not controlled.')
    if H['meta']['thermal_fingerprint']!=F['meta']['thermal_fingerprint']:
        raise RuntimeError('Thermal history fingerprints differ between the runs.')
    if (H['meta']['nx'],H['meta']['ny_full'],H['meta']['nz']) != (80,20,12):
        raise RuntimeError('Unexpected half-domain mesh metadata')
    if (F['meta']['nx'],F['meta']['ny_full'],F['meta']['nz']) != (80,20,12):
        raise RuntimeError('Unexpected full-domain mesh metadata')
    if H['meta']['half'] is not True or F['meta']['half'] is not False:
        raise RuntimeError('Unexpected half/full mesh flags')
    for r, expected in ((H,LX*YMID*LZ),(F,LX*LY*LZ)):
        v=float(np.sum(r['quadrature_weights_m3']))
        if not np.isclose(v,expected,rtol=1e-9):
            raise RuntimeError(f'{r["name"]}: quadrature volume {v} != {expected}')

    def exact_match(target_xyz, source_xyz, *, tol=COORD_TOL_M, label=''):
        tree = cKDTree(source_xyz)
        dist, idx = tree.query(target_xyz, k=1, workers=1)
        matched = np.isfinite(dist)&(dist<=tol)
        if not matched.all() or len(np.unique(idx))!=len(idx):
            raise RuntimeError(f'{label}: exact geometric match failed: '
                               f'{matched.sum()}/{len(matched)} matched; max dist={dist.max():.3e} m; '
                               f'{len(np.unique(idx))}/{len(idx)} unique source IDs.')
        return idx, float(np.max(dist))

    # Full-left mesh contains the same P2/80 subdivision as the stand-alone half solve.
    f_xyz = F['displacement_dof_xyz_m']
    h_xyz = H['displacement_dof_xyz_m']
    idx_left, max_dof_dist = exact_match(h_xyz, f_xyz, label='3D P2 DOF half->full')
    print(f'Matched {len(idx_left):,} half-domain P2 nodes to full-domain nodes.')
    print('Maximum coordinate mismatch (m):',f'{max_dof_dist:.3e}')

    # For a field difference r, find the best rigid-body field t + omega x (x - center).
    # Only used to compare RELEASED states, never clamped states.
    CENTER = np.array([LX/2, YMID, LZ/2])
    def rigid_design(xyz):
        x = xyz - CENTER
        A = np.zeros((len(xyz), 3, 6), dtype=np.float64)
        A[:,:,0:3] = np.eye(3)[None,:,:]
        A[:,0,4] = x[:,2];  A[:,0,5] = -x[:,1]
        A[:,1,3] = -x[:,2]; A[:,1,5] = x[:,0]
        A[:,2,3] = x[:,1];  A[:,2,4] = -x[:,0]
        return A

    def best_rigid_correction(xyz, full_minus_half):
        # Form tiny 6x6 normal equations without allocating enormous 3N x 6 matrix.
        A=rigid_design(xyz)
        ATA=np.einsum('nci,ncj->ij',A,A,optimize=True)
        ATb=np.einsum('nci,nc->i',A,full_minus_half,optimize=True)
        coeff=np.linalg.solve(ATA,ATb)
        return coeff

    def apply_rigid(xyz, coeff):
        return np.einsum('nci,i->nc',rigid_design(xyz),coeff,optimize=True)

    def vector_metrics(ref, trial, label):
        ref=np.asarray(ref)
        trial=np.asarray(trial)
        if ref.shape != trial.shape:
            raise ValueError(f'{label}: mismatched comparison shapes {ref.shape} and {trial.shape}')
        if ref.ndim not in (1,2):
            raise ValueError(f'{label}: unsupported vector/scalar array rank {ref.ndim}')
        if not np.isfinite(ref).all() or not np.isfinite(trial).all():
            raise RuntimeError(f'{label}: nonfinite displacement field')
        err=trial-ref
        a=ref
        if a.ndim==1:
            norms=err**2; rnorms=a**2
            abserr=np.abs(err)
        else:
            norms=np.sum(err*err,axis=1)
            rnorms=np.sum(a*a,axis=1)
            abserr=np.linalg.norm(err,axis=1)
        rms=float(np.sqrt(np.mean(norms)))
        ref_rms=float(np.sqrt(np.mean(rnorms)))
        return {'state':label,'rms_difference':rms,'reference_rms':ref_rms,
                'relative_rms':rms/max(ref_rms,1e-14),
                'maximum_difference':float(np.max(abserr))}

    coeff_final=best_rigid_correction(h_xyz,
                          F['displacement_released_m'][idx_left]-H['displacement_released_m'])
    print('Released full-minus-half best rigid gauge correction:')
    print(' translations [um]  =',np.array2string(coeff_final[:3]*1e6,precision=4))
    print(' rotations [rad]     =',np.array2string(coeff_final[3:],precision=7))
    print('No gauge correction is used for the clamped transient comparisons.')

    def snapshot_inventory(run):
        records={}
        for path in sorted((run['rd']/'history_snapshots').glob('level_*.h5')):
            with h5py.File(path,'r') as h:
                t=float(h.attrs['time_s'])
                records[round(t,11)]={'file':path,'time_s':t,'level':int(h.attrs['level'])}
        return records

    sh,sf=snapshot_inventory(H),snapshot_inventory(F)
    common=sorted(set(sh)&set(sf))
    selected=[t for t in PREFERRED_TIMES_S if round(t,11) in sh and round(t,11) in sf]
    print('Common archived snapshot times (s):',common)
    print('Selected exact times (s):',selected)
    if len(selected) != len(PREFERRED_TIMES_S):
        raise RuntimeError('Missing required shared exact displacement snapshots')

    # Load each saved displacement state for the volume and surface comparisons.
    def snapshot_u(run,rec):
        with h5py.File(rec['file'],'r') as h:
            if int(h.attrs['level'])!=rec['level'] or abs(float(h.attrs['time_s'])-rec['time_s'])>1e-10:
                raise RuntimeError('Snapshot attrs do not match inventory')
            if json.loads(h.attrs['metadata'])!=run['meta']:
                raise RuntimeError('Snapshot provenance differs from final state')
            if 'u_dof_m' not in h:
                raise KeyError(f'{run["name"]}: {rec["file"]} has no u_dof_m; keys={list(h.keys())}')
            u=canonical_displacement(h['u_dof_m'][:],run['displacement_dof_xyz_m'],
                                     f'{run["name"]}/{rec["file"].name}/u_dof_m')
        if u.shape != run['displacement_released_m'].shape:
            raise RuntimeError('Unexpected P2 snapshot displacement layout')
        return u

    # Retain displacement states for reuse in the surface comparison.
    state_u={}
    rows=[]
    for t in selected:
        hu=snapshot_u(H,sh[round(t,11)])
        fu=snapshot_u(F,sf[round(t,11)])
        if sh[round(t,11)]['level'] != sf[round(t,11)]['level']:
            raise RuntimeError(f'Snapshot level mismatch at t={t}')
        key=f'{t:g}s'
        state_u[key]=(hu,fu)

    state_u['clamped_298K']=(
        canonical_displacement(H['clamped_u'],h_xyz,'half clamped_298K'),
        canonical_displacement(F['clamped_u'],f_xyz,'full clamped_298K'))
    state_u['released_298K']=(
        canonical_displacement(H['displacement_released_m'],h_xyz,'half released_298K'),
        canonical_displacement(F['displacement_released_m'],f_xyz,'full released_298K'))

    for key,(hu,fu) in state_u.items():
        hu = canonical_displacement(hu,h_xyz,f'{key} half')
        fu = canonical_displacement(fu,f_xyz,f'{key} full')
        state_u[key] = (hu,fu)
        print(f'  {key}: half {hu.shape} | full {fu.shape}')
        if hu.shape != (len(h_xyz),3) or fu.shape != (len(f_xyz),3):
            raise RuntimeError(f'{key}: displacement must be (N_P2_nodes,3); '
                               f'half={hu.shape}, full={fu.shape}')
        fleft=fu[idx_left]
        raw=vector_metrics(fleft,hu,key)
        raw['RMS_vector_difference_um']=raw['rms_difference']*1e6
        raw['max_vector_difference_um']=raw['maximum_difference']*1e6
        raw['relative_RMS_percent']=100*raw['relative_rms']
        if key=='released_298K':
            aligned=vector_metrics(fleft-apply_rigid(h_xyz,coeff_final),hu,key+'_rigid_aligned')
            raw['aligned_RMS_difference_um']=aligned['rms_difference']*1e6
            raw['aligned_relative_RMS_percent']=100*aligned['relative_rms']
        else:
            raw['aligned_RMS_difference_um']=raw['RMS_vector_difference_um']
            raw['aligned_relative_RMS_percent']=raw['relative_RMS_percent']
        for i,name in enumerate('uvw'):
            raw[f'{name}_RMS_um']=float(np.sqrt(np.mean((hu[:,i]-fleft[:,i])**2)))*1e6
        rows.append(raw)

    columns=['state','RMS_vector_difference_um','max_vector_difference_um',
             'relative_RMS_percent','aligned_RMS_difference_um','aligned_relative_RMS_percent',
             'u_RMS_um','v_RMS_um','w_RMS_um']
    write_csv('displacement_3D_exact_dof_comparison.csv', rows, columns)

    qhalf=H['quadrature_xyz_m']
    qfull=F['quadrature_xyz_m']
    qleft_mask=qfull[:,1]<YMID-1e-12
    idx_full_left=np.flatnonzero(qleft_mask)
    qp_idx_local, max_qdist = exact_match(qhalf,qfull[qleft_mask],label='3D quadrature half->full-left')
    qp_idx=idx_full_left[qp_idx_local]
    wh=H['quadrature_weights_m3']; wf=F['quadrature_weights_m3'][qp_idx]
    if not np.allclose(wh,wf,rtol=1e-10,atol=1e-17):
        raise RuntimeError('Coincident half/full quadrature point weights differ')
    print('Matched mechanical quadrature points:',len(qp_idx),'max coord mismatch [m]',max_qdist)

    def weighted_metrics(reference, test, weights, field):
        reference=np.asarray(reference)
        test=np.asarray(test)
        if reference.shape != test.shape or len(reference) != len(weights):
            raise RuntimeError(f'{field}: incompatible field or weight shapes')
        if not np.isfinite(reference).all() or not np.isfinite(test).all():
            raise RuntimeError(f'{field}: nonfinite field')
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise RuntimeError(f'{field}: invalid weights')
        sq=(reference-test)**2
        refsq=reference**2
        if sq.ndim>1:
            sq=sq.sum(axis=1)
            refsq=refsq.sum(axis=1)
            peak=np.max(np.linalg.norm(reference-test,axis=1))
        else:
            peak=np.max(np.abs(reference-test))
        e=float(np.sqrt(np.average(sq,weights=weights)))
        r=float(np.sqrt(np.average(refsq,weights=weights)))
        return {'field':field,'weighted_RMS_difference':e,'weighted_reference_RMS':r,
                'relative_RMS_percent':100*e/max(r,1e-14),
                'maximum_pointwise_difference':float(peak)}

    qfield_spec=[
        ('stress_released_kelvin_Pa','stress',np.array([1,1,1,-1,1,-1])),
        ('plastic_strain_released_kelvin','plastic_strain',np.array([1,1,1,-1,1,-1])),
        ('kappa_released','kappa',np.array([1])),
        ('clamped_stress','clamped_stress',np.array([1,1,1,-1,1,-1])),
        ('clamped_ep','clamped_plastic_strain',np.array([1,1,1,-1,1,-1])),
        ('clamped_kappa','clamped_kappa',np.array([1])),
    ]
    qrows=[]
    for dataset,label,parity in qfield_spec:
        a=F[dataset][qp_idx]
        b=H[dataset]
        qrows.append(weighted_metrics(a,b,wh,label))
    write_csv('final_3D_quadrature_comparison.csv', qrows)

    # Scalar extensive quantities must be compared on the *same physical volume*.
    def plastic_volume(qxyz,w,kap,left=False):
        if left: sel=qxyz[:,1]<YMID-1e-12
        else: sel=np.ones(len(qxyz),dtype=bool)
        return float(np.sum(w[sel]*(kap[sel]>1e-4)))
    plastic_vol_H=plastic_volume(H['quadrature_xyz_m'],H['quadrature_weights_m3'],H['kappa_released'])
    plastic_vol_FL=plastic_volume(F['quadrature_xyz_m'],F['quadrature_weights_m3'],F['kappa_released'],left=True)
    plastic_vol_FR=plastic_volume(F['quadrature_xyz_m'],F['quadrature_weights_m3'],F['kappa_released'],left=False)-plastic_vol_FL
    print('Plastic volume kappa>1e-4 (m^3): H=',plastic_vol_H,'F-left=',plastic_vol_FL,'F-right=',plastic_vol_FR)
    print('Half vs full-left plastic-volume difference [%] =',
          100*(plastic_vol_H-plastic_vol_FL)/max(plastic_vol_FL,1e-20))

    # Bin by actual *3D* physical P2/80 cell dimensions, not a 1D x-averaged surrogate.
    SHAPE=(80,10,12)
    NBINS=np.prod(SHAPE)
    def voxel_average(xyz,weights,vals,side):
        if side=='left':
            mask=xyz[:,1]<YMID-1e-12
            xyz=xyz[mask].copy();weights=weights[mask];vals=vals[mask]
        elif side=='right_reflected':
            mask=xyz[:,1]>YMID+1e-12
            xyz=xyz[mask].copy();xyz[:,1]=LY-xyz[:,1]
            weights=weights[mask];vals=vals[mask]
        else: raise ValueError(side)
        k= np.column_stack((
            np.clip(np.floor(xyz[:,0]*SHAPE[0]/LX).astype(int),0,SHAPE[0]-1),
            np.clip(np.floor(xyz[:,1]*SHAPE[1]/YMID).astype(int),0,SHAPE[1]-1),
            np.clip(np.floor(xyz[:,2]*SHAPE[2]/LZ).astype(int),0,SHAPE[2]-1)))
        ids=np.ravel_multi_index(k.T,SHAPE)
        W=np.bincount(ids,weights=weights,minlength=NBINS)
        if np.any(W<=0): raise RuntimeError(f'Missing {np.count_nonzero(W<=0)} physical volume cells')
        a=vals if vals.ndim==2 else vals[:,None]
        B=np.column_stack([np.bincount(ids,weights=weights*a[:,j],minlength=NBINS)
                           for j in range(a.shape[1])])
        return W, B/W[:,None]

    voxel_rows=[]
    for dataset,label,parity in qfield_spec:
        Wl,vl=voxel_average(qfull,F['quadrature_weights_m3'],F[dataset],'left')
        Wr,vr=voxel_average(qfull,F['quadrature_weights_m3'],F[dataset],'right_reflected')
        vr=vr*parity[None,:]
        if not np.allclose(Wl,Wr,rtol=1e-9,atol=1e-17):
            raise RuntimeError(f'{label}: left/right 3D bin volumes differ')
        m=weighted_metrics(vl,vr,Wl,label)
        m['comparison']='full-left vs reflected full-right (3D cell averages)'
        voxel_rows.append(m)
    write_csv('full_left_vs_right_reflected_3D_voxel_comparison.csv', voxel_rows)

    QP_TIMES = (0.5, 1.5, 2.5, 4.5, 12.0)
    snapshot_q_datasets = (
        ('temperature_K','temperature_K'),
        ('stress_kelvin_Pa','stress_kelvin_Pa'),
        ('plastic_strain_kelvin','plastic_strain_kelvin'),
        ('kappa','kappa'),
    )
    transient_qrows=[]
    for t in QP_TIMES:
        if round(t,11) not in sh or round(t,11) not in sf:
            raise RuntimeError(f'Missing required quadrature snapshot at {t:g}s')
        with h5py.File(sh[round(t,11)]['file'],'r') as a, h5py.File(sf[round(t,11)]['file'],'r') as b:
            if not np.allclose(a['quadrature_xyz_m'][:],qhalf,atol=1e-12,rtol=0):
                raise RuntimeError(f'Half snapshot quadrature nodes differ at t={t:g}s')
            if not np.allclose(b['quadrature_xyz_m'][:],qfull,atol=1e-12,rtol=0):
                raise RuntimeError(f'Full snapshot quadrature nodes differ at t={t:g}s')
            if json.loads(a.attrs['metadata']) != H['meta'] or json.loads(b.attrs['metadata']) != F['meta']:
                raise RuntimeError(f'Snapshot provenance mismatch at t={t:g}s')
            for data,label in snapshot_q_datasets:
                if data not in a or data not in b:
                    raise KeyError(f't={t:g}s: missing archived quadrature field {data}')
                v_half=np.asarray(a[data][:],dtype=float)
                v_full=np.asarray(b[data][:],dtype=float)[qp_idx]
                m=weighted_metrics(v_full,v_half,wh,label)
                m['time_s']=t
                transient_qrows.append(m)
    write_csv('transient_3D_quadrature_field_comparison.csv', transient_qrows)

    def build_native_top_grid(run):
        xyz = np.asarray(run['displacement_dof_xyz_m'], dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f'{run["name"]}: invalid P2 coordinates {xyz.shape}')
        top = np.isclose(xyz[:, 2], LZ, atol=5e-11, rtol=0)
        xy = xyz[top, :2]
        if len(xy) < 4:
            raise RuntimeError(f'{run["name"]}: too few top nodes')
        x_extent = LX
        y_extent = YMID if run['name'] == HALF else LY

        # Determine actual 1D knot counts, tolerating floating-point coordinate noise.
        # Rounding at 1 pm is much finer than the native 0.2-0.25 mm P2 spacings.
        xn = np.unique(np.round(xy[:, 0], 12))
        yn = np.unique(np.round(xy[:, 1], 12))
        nx, ny = len(xn), len(yn)
        if len(xy) != nx * ny:
            raise RuntimeError(f'{run["name"]}: top DOFs are not a full rectangular grid: '
                               f'{len(xy)} nodes vs {nx} x {ny} = {nx*ny} slots; '
                               'cannot use structured interpolation')
        x_knots = np.linspace(0.0, x_extent, nx)
        y_knots = np.linspace(0.0, y_extent, ny)
        ix = np.rint(xy[:, 0] / (x_extent / (nx-1))).astype(np.int64)
        iy = np.rint(xy[:, 1] / (y_extent / (ny-1))).astype(np.int64)
        if not ((ix >= 0).all() and (ix < nx).all() and
                (iy >= 0).all() and (iy < ny).all()):
            raise RuntimeError(f'{run["name"]}: top nodes index outside inferred rectangle')
        coord_err = max(float(np.max(np.abs(xy[:, 0] - x_knots[ix]))),
                        float(np.max(np.abs(xy[:, 1] - y_knots[iy]))))
        if coord_err > 5e-11:
            raise RuntimeError(f'{run["name"]}: irregular top-grid coordinates; '
                               f'max knot mismatch {coord_err:.3e} m')

        flat_index = iy * nx + ix
        order = np.argsort(flat_index)
        if not np.array_equal(flat_index[order], np.arange(nx * ny)):
            raise RuntimeError(f'{run["name"]}: missing or duplicated top-grid node slots')
        return {'name':run['name'], 'mask':top, 'order':order,
                'x':x_knots, 'y':y_knots, 'shape':(ny, nx),
                'coord_err_m':coord_err}

    h_native = build_native_top_grid(H)
    f_native = build_native_top_grid(F)
    if len(h_native['x']) != len(f_native['x']):
        raise RuntimeError('Half/full x nodal grids differ')
    if len(f_native['y']) != 2*len(h_native['y']) - 1:
        raise RuntimeError('Full y knot grid is not the mirror of half y knot grid')
    if not np.allclose(h_native['x'], f_native['x'], atol=5e-11, rtol=0):
        raise RuntimeError('Half/full x knot coordinates differ')
    if not np.allclose(h_native['y'], f_native['y'][:len(h_native['y'])],
                       atol=5e-11, rtol=0):
        raise RuntimeError('Half/full y knot coordinates differ')

    xs = np.linspace(0.0, LX, GRID_NX)
    ys_half = np.linspace(0.0, YMID, GRID_NY_HALF)
    ys_full = np.r_[ys_half, LY - ys_half[-2::-1]]
    xxh, yyh = np.meshgrid(xs, ys_half)
    xxf, yyf = np.meshgrid(xs, ys_full)
    pts_half = np.column_stack([xxh.ravel(), yyh.ravel()])
    pts_full = np.column_stack([xxf.ravel(), yyf.ravel()])
    parity = np.array([1.0, -1.0, 1.0])
    print('Top P2 nodes: half=', int(h_native['mask'].sum()),
          'full=', int(f_native['mask'].sum()))
    print('Native grids half/full:', h_native['shape'], f_native['shape'])
    print('Comparison grids half/full:', xxh.shape, xxf.shape)
    print('Max native coordinate mismatch to rectilinear knots [m]:',
          max(h_native['coord_err_m'], f_native['coord_err_m']))

    def interp_top(field, native, pts, shape, *, label=''):
        n = len(native['mask'])
        a = np.asarray(field, dtype=np.float64)
        if a.size == 3*n and a.shape != (n, 3):
            a = a.reshape(n, 3)
        if a.shape != (n, 3):
            raise ValueError(f'{label}: field {a.shape} != expected ({n}, 3)')
        # No values are reordered by coordinate sorting except to restore (y,x) layout.
        nodal = a[native['mask']][native['order']].reshape((*native['shape'], 3))
        if not np.isfinite(nodal).all():
            raise RuntimeError(f'{label}: nonfinite native top-surface field')
        # RGI axes are (y, x); input points are (x, y).
        interp = RegularGridInterpolator((native['y'], native['x']), nodal,
                                        method='linear', bounds_error=True)
        result = interp(pts[:, [1, 0]]).reshape((*shape, 3))
        if not np.isfinite(result).all():
            raise RuntimeError(f'{label}: nonfinite gridded field')
        return result

    def mirror_half_grid(grid_half):
        if grid_half.shape != (*xxh.shape, 3):
            raise ValueError(f'Mirror input: {grid_half.shape} != {(*xxh.shape,3)}')
        out = np.concatenate([grid_half, grid_half[-2::-1] * parity], axis=0)
        if out.shape != (*xxf.shape, 3):
            raise RuntimeError('Mirrored result has wrong shape')
        return out

    def reflected_right(grid):
        if grid.shape != (*xxf.shape, 3):
            raise ValueError('Reflection input has wrong shape')
        return grid[GRID_NY_HALF-1:][::-1] * parity

    def grid_metric(ref, test, tag):
        ref, test = np.asarray(ref), np.asarray(test)
        if ref.shape != test.shape or ref.ndim != 3 or ref.shape[2] != 3:
            raise ValueError(f'{tag}: comparison shapes differ: {ref.shape} vs {test.shape}')
        valid = np.isfinite(ref).all(axis=2) & np.isfinite(test).all(axis=2)
        coverage = float(np.mean(valid))
        if not valid.all():
            raise RuntimeError(f'{tag}: structured grid contains '
                               f'{np.size(valid)-np.count_nonzero(valid)} invalid locations '
                               f'(coverage {coverage:.3%}); cannot compare')
        m = vector_metrics(ref.reshape(-1, 3), test.reshape(-1, 3), tag)
        m.update({'RMS_difference_um':m['rms_difference']*1e6,
                  'relative_RMS_percent':m['relative_rms']*100,
                  'maximum_difference_um':m['maximum_difference']*1e6,
                  'coverage_fraction':coverage})
        return m

    released_top = None
    top_rows = []
    for key, (hu, fu) in state_u.items():
        print('Comparing top-surface state:', key, flush=True)
        hu = canonical_displacement(hu, h_xyz, f'top {key} half')
        fu = canonical_displacement(fu, f_xyz, f'top {key} full')
        hg = interp_top(hu, h_native, pts_half, xxh.shape, label=f'{key}/half')
        # Use a single released rigid alignment fitted from 3D matching nodes.
        fa = fu - apply_rigid(f_xyz, coeff_final) if key == 'released_298K' else fu
        fg = interp_top(fa, f_native, pts_full, xxf.shape, label=f'{key}/full aligned')
        mh = mirror_half_grid(hg)
        m = grid_metric(fg, mh, key)
        fg_raw = interp_top(fu, f_native, pts_full, xxf.shape, label=f'{key}/full raw')
        fs_raw = grid_metric(fg_raw[:GRID_NY_HALF], reflected_right(fg_raw),
                             key+'_raw_full_symmetry')
        fs = grid_metric(fg[:GRID_NY_HALF], reflected_right(fg),
                         key+'_aligned_full_symmetry')
        m.update({'full_internal_mirror_raw_RMS_um':fs_raw['RMS_difference_um'],
                  'full_internal_mirror_raw_relative_RMS_percent':fs_raw['relative_RMS_percent'],
                  'full_internal_mirror_RMS_um':fs['RMS_difference_um'],
                  'full_internal_mirror_relative_RMS_percent':fs['relative_RMS_percent']})
        top_rows.append(m)
        if key == 'released_298K':
            released_top = (mh, fg)

    cols = ['state', 'RMS_difference_um', 'maximum_difference_um',
            'relative_RMS_percent', 'full_internal_mirror_raw_RMS_um',
            'full_internal_mirror_raw_relative_RMS_percent',
            'full_internal_mirror_RMS_um',
            'full_internal_mirror_relative_RMS_percent', 'coverage_fraction']
    write_csv('full_top_surface_mirror_comparison.csv', top_rows, cols)

    # Detrend *both* displacements on identical physical full-top points.
    def detrended_flatness(w):
        valid = np.isfinite(w)
        if not valid.all():
            raise RuntimeError('Incomplete top surface for planar detrending')
        P = np.c_[np.ones(w.size), xxf.ravel(), yyf.ravel()]
        target = w.ravel()
        coef = np.linalg.lstsq(P, target, rcond=None)[0]
        detr = (target - P @ coef).reshape(w.shape)
        return float(np.ptp(detr)), detr

    def centreline_warpage(w):
        i = int(np.argmin(np.abs(ys_full - YMID)))
        z = w[i]
        if not np.isfinite(z).all():
            raise RuntimeError('Incomplete centreline for detrending')
        P = np.c_[np.ones(len(xs)), xs]
        coef = np.linalg.lstsq(P, z, rcond=None)[0]
        return z - P @ coef

    mh_final, fg_final = released_top
    flat_h, plane_h = detrended_flatness(mh_final[:, :, 2])
    flat_f, plane_f = detrended_flatness(fg_final[:, :, 2])
    line_h = centreline_warpage(mh_final[:, :, 2])
    line_f = centreline_warpage(fg_final[:, :, 2])
    warpage_diff = float(np.sqrt(np.mean((line_h - line_f)**2)))
    warpage_scale = float(np.sqrt(np.mean(line_f**2)))
    warpage_metrics = {
        'like_for_like_mirrored_half_top_flatness_um':flat_h*1e6,
        'like_for_like_full_top_flatness_um':flat_f*1e6,
        'top_flatness_difference_percent':100*(flat_h-flat_f)/max(flat_f, 1e-14),
        'top_centreline_detrended_RMS_difference_um':warpage_diff*1e6,
        'top_centreline_detrended_relative_RMS_percent':100*warpage_diff/max(warpage_scale, 1e-14),
        'top_centreline_peak_to_valley_half_um':float(np.ptp(line_h))*1e6,
        'top_centreline_peak_to_valley_full_um':float(np.ptp(line_f))*1e6,
    }
    write_csv('released_warpage_metrics.csv', [warpage_metrics])

    OUT.mkdir(parents=True, exist_ok=True)
    for filename, (rows, columns) in tables.items():
        path = OUT / filename
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved: {path}", flush=True)

    print("MECHANICAL FEM SYMMETRY COMPARISON COMPLETE", flush=True)
    return {filename: rows for filename, (rows, _) in tables.items()}

## Command-line interface
def cli():
    parser = argparse.ArgumentParser(description=__doc__)

    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--symmetry", action="store_true")
    modes.add_argument("--summary", action="store_true")
    parser.add_argument("--results-dir", default=None)
    modes.add_argument("--validate-run", choices=sorted(CONFIGS))
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--archived", action="store_true")
    modes.add_argument("--material", action="store_true")
    modes.add_argument("--free-expansion", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--smoke-full", action="store_true")
    modes.add_argument("--smoke-campaign", action="store_true")
    modes.add_argument("--fem7-pilot", action="store_true")

    parser.add_argument("--thermal-dir", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--newton-rtol", type=float, default=1e-8)
    parser.add_argument("--newton-atol-N", type=float, default=1e-7)
    parser.add_argument("--ksp-rtol", type=float, default=1e-9)

    args = parser.parse_args()

    if args.smoke:
        smoke_half(
            args.thermal_dir, args.output,
            newton_rtol=args.newton_rtol,
            newton_atol_N=args.newton_atol_N,
            ksp_rtol=args.ksp_rtol,
        )
    elif args.free_expansion:
        verify_free_expansion(args.thermal_dir)
    elif args.smoke_full:
        smoke_full(args.thermal_dir, args.output)
    elif args.smoke_campaign:
        smoke_campaign_io(args.thermal_dir)
    elif args.fem7_pilot:
        thermal_pilot(
            args.thermal_dir, args.output,
            newton_rtol=args.newton_rtol,
            newton_atol_N=args.newton_atol_N,
            ksp_rtol=args.ksp_rtol)
    elif args.validate_run:
        report = validate_run(
            args.validate_run,
            run_dir=args.run_dir,
            archived=args.archived)
        print(json.dumps(report, indent=2), flush=True)
        print("MECHANICAL FEM OUTPUT VERIFICATION PASSED", flush=True)
    elif args.summary:
        generate_run_summary(
            results_dir=args.results_dir,
            output_dir=args.output)
    elif args.symmetry:
        generate_symmetry_comparison(
            results_dir=args.results_dir,
            output_dir=args.output)
    else:
        run_material_point_checks()


if __name__ == "__main__":
    cli()