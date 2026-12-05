"""Verify the saved mixed PINN without retraining or FEM solution data.

Replay the FP64 history, check exact network constraints and the frozen
reaction, and evaluate strong-form diagnostics on a separate spatial bank.
Physical convergence diagnostics are not constitutive admissibility tests.
"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from mechanics_vanilla_train import Solver, ROOT, HERE, cast_bank
from mechanics_vanilla_datagen import DIMS, VOLS, TOPS, SIDES, generate_points, DEFAULT_COUNTS
from mechanics_vanilla_physics import Prepared, bottom_quadrature, rigid_modes, resultant

BEST = HERE / 'best_run'
OUTPUT = ROOT / '_local_runs/mechanics_vanilla/verification/best_run'
HISTORY_TOL = {'ep': (1e-7, 2e-4), 'kappa': (1e-7, 2e-4), 'work': (20., 2e-3)}


def make_solver(best, device):
    meta = json.loads((best / 'selected_seed.json').read_text())
    c = meta['config']
    args = SimpleNamespace(root=ROOT, output=best, device=device, seed=c['seed'],
                           width=c['width'], depth=c['depth'], lr=c['lr'],
                           first_steps=c['first_steps'], later_steps=c['later_steps'],
                           train_factor=c['train_factor'], monitor_every=c['monitor_every'])
    return Solver(args)


def verify(s, best, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    def record(level, check, value, unit='', limit=None, passed=None):
        value = float(value)
        if not np.isfinite(value):
            passed = False
        status = 'diagnostic' if passed is None else ('PASS' if passed else 'FAIL')
        rows.append(dict(level=level, check=check, value=value, unit=unit,
                         limit=limit, status=status))

    ## Saved state and reference history
    with np.load(best / 'gate_history.npz', allow_pickle=False) as f:
        gate = {k: f[k] for k in f.files}
    xyz = gate['xyz_m']
    assert len(xyz) == sum(min(8, len(x)) for b in s.banks.values() for x in b.values())
    for bank, family, i, x in zip(gate['bank'], gate['family'], gate['point_index'], xyz):
        np.testing.assert_array_equal(x, s.banks[bank][family][i])
    assert len({(b, f, int(i)) for b, f, i in zip(gate['bank'], gate['family'], gate['point_index'])}) == len(xyz)
    with (best / 'increment_metrics.csv').open(newline='') as f:
        ledger = list(csv.DictReader(f))
    assert [int(r['level']) for r in ledger] == list(range(1, s.end+1))
    assert len(list((best/'checkpoints').glob('*.pt'))) == s.end
    assert all(r['material_pass'].lower() == 'true' for r in ledger)
    record('all', 'archived_material_audit_count', len(ledger), 'increments', s.end, True)

    # Use all reference points, grouped by family so boundary history
    # gradients follow the same convention as in training. Append a new
    # independent spatial bank for residual diagnostics.
    independent, masses = generate_points(s.args.seed + 6000, {f: 64 for f in DEFAULT_COUNTS})
    ix = {f: np.flatnonzero(gate['family'] == f) for f in independent}
    coords = {f: np.concatenate((xyz[ix[f]], x)) for f, x in independent.items()}
    history = None
    model = None
    frozen_base = None
    failed_screens = 0
    clamp_error = 0.
    gauge_error = 0.
    traction_error = 0.
    rng = np.random.default_rng(198)
    unit = torch.as_tensor(rng.random((64, 3)), device=s.device, dtype=torch.float64)

    ## Chronological commitment with spatial history gradients
    for n in range(1, s.end+1):
        ck = s.read(n)
        assert ck['level'] == n and ck['committed'] and ck['phase'] == s.phase(n)
        assert ck['time_s'] == float(s.times[min(n, s.nthermal)])
        assert bool(ck['screen_pass']) == (ledger[n-1]['screen_pass'].lower() == 'true')
        failed_screens += not ck['screen_pass']
        assert all(torch.isfinite(v).all() for v in ck['model_state_dict'].values())
        if n == s.closure:
            frozen_base = ck['model_state_dict']
        if n > s.closure:
            for k, v in frozen_base.items():
                assert torch.equal(ck['model_state_dict']['clamped.'+k], v), (n, k)
        model = s.load_model(n, model).double().requires_grad_(False)
        with torch.no_grad():
            dims = model.dims_star
            for face in (*TOPS, *SIDES):
                axis = 2 if face in TOPS else (0 if face.startswith('x') else 1)
                x = unit * dims
                x[:, axis] = dims[axis] if face in TOPS or face.endswith('max') else 0.
                _, sig = model(x)
                t = s.physics64.traction(sig*s.cfg['stress_scale'], face)
                traction_error = max(traction_error, float(t.abs().max()))
            if n <= s.closure:
                x = unit*dims; x[:,2] = 0.
                clamp_error = max(clamp_error, float(model(x)[0].abs().max())*s.cfg['uc']*1e6)
            else:
                u = model(model.gauge)[0]
                fixed = torch.cat((u[0], u[1,1:], u[2,2:]))
                gauge_error = max(gauge_error, float(fixed.abs().max())*s.cfg['uc']*1e6)
        thermal, t = s.temp(n)
        old = s.base_physics.prepare(coords, thermal, t, s.device, s.dtype, history=history)
        old64 = cast_bank(old, torch.float64)
        if n in (s.closure, s.end):
            audit = {f: p.take(slice(len(ix[f]), None)) for f, p in old64.items()}
            d = s.physics64.diagnostics(model, audit, masses)
            record(n, 'independent_constitutive_audit', int(d['finite'] and d['constitutive_state_pass']), '', 1, d['finite'] and d['constitutive_state_pass'])
            for key, units in [('eq_pred_rms_MPa_mm','MPa/mm'), ('eq_J2_rms_MPa_mm','MPa/mm'),
                               ('constit_rms_MPa','MPa'), ('bc_const_rms_MPa','MPa'),
                               ('top_J2_rms_MPa','MPa'), ('max_side_J2_rms_MPa','MPa'),
                               ('max_yield_violation_Pa','Pa'), ('max_abs_trace_ep',''),
                               ('min_delta_kappa',''), ('min_flow_work_density','J/m^3')]:
                record(n, 'independent_'+key, d[key], units)
            if n == s.end:
                _, _, _, _, state = s.physics64.mixed_field(model, audit['bottom'], graph=False)
                traction = s.physics64.traction(state.stress, 'bottom').detach()
                record(n, 'independent_bottom_J2_component_rms', float(traction.square().mean().sqrt())/1e6, 'MPa')
        updated = s.physics64.commit(model, old64)
        history = {f: Prepared(p.X, p.T, p.dT, updated[f].ep, updated[f].kappa,
                               updated[f].dep, updated[f].dk, updated[f].work) for f,p in old.items()}
        if n in (s.closure, s.end):
            for field in ('X','T','dT','ep','kappa','dep','dk','work'):
                ref = gate[f'level_{n}_{field}']
                actual = np.empty_like(ref)
                for f, indices in ix.items():
                    actual[indices] = getattr(history[f], field)[:len(indices)].detach().cpu().numpy()
                error = np.abs(actual-ref)
                # Original history audit tolerances. No original gradient
                # tolerance was defined; report their reconstruction errors.
                if field in HISTORY_TOL:
                    atol, rtol = HISTORY_TOL[field]
                    ratio = float(np.max(error/(atol+rtol*np.abs(ref))))
                    record(n, field+'_history_error_ratio', ratio, '', 1., ratio <= 1.)
                record(n, field+'_max_abs_replay_error', error.max(), {'T':'K','dT':'K per X','work':'J/m^3'}.get(field,''))
            print(f'History and independent diagnostics evaluated at level {n}', flush=True)
        if n % 40 == 0:
            print(f'Replayed {n}/{s.end} increments', flush=True)

    record('all', 'committed_checkpoints', s.end, 'increments', s.end, True)
    record('all', 'archived_failed_physical_screens', failed_screens, 'increments')
    record('all', 'frozen_clamped_state_exact', 1, '', 1, True)
    record('all', 'max_clamped_displacement', clamp_error, 'um', 1e-5, clamp_error <= 1e-5)
    record('all', 'max_release_gauge_displacement', gauge_error, 'um', 1e-5, gauge_error <= 1e-5)
    record('all', 'max_free_face_auxiliary_traction', traction_error, 'Pa', 1., traction_error <= 1.)

    ## Frozen reaction on the independent quadrature
    reaction = torch.load(best/'reaction.pt', map_location='cpu', weights_only=True)
    a = reaction['coefficients'].numpy()
    assert a.shape == (6,) and np.isfinite(a).all()
    for bank in s.banks:
        raw = reaction['raw'][bank].numpy()
        balanced = reaction['balanced'][bank].numpy()
        expected = raw - rigid_modes(s.banks[bank]['bottom'])@a
        err = float(np.max(np.abs(expected-balanced)))
        record(s.closure, bank+'_reaction_projection_error', err, 'Pa', 1e-5, err <= 1e-5)
    x, w = bottom_quadrature(61,31)
    closure = s.replay(x, s.closure)
    raw = s.physics64.traction(torch.from_numpy(closure['stress_J2_Pa']), 'bottom').numpy()
    F, M = resultant(x,w,raw-rigid_modes(x)@a)
    den = max(float(w@np.linalg.norm(raw,axis=1)),1e-12)
    for name, value in [('force',np.linalg.norm(F)/den), ('moment',np.linalg.norm(M)/(den*max(DIMS)))]:
        record(s.closure, 'independent_reaction_'+name+'_fraction', value, '', .01, value <= .01)

    ## Reproducible verification files
    passed = all(r['status'] != 'FAIL' for r in rows)
    with (output/'physics_verification.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    (output/'verification.json').write_text(json.dumps(dict(
        mandatory_checks_pass=passed, archived_failed_physical_screens=int(failed_screens),
        independent_seed=s.args.seed+6000, independent_points_per_family=64,
        gate_points=len(xyz), checks=rows), indent=2, allow_nan=False)+'\n')
    print('Saved:', output/'physics_verification.csv')
    print('Archived failed physical screens:', failed_screens)
    if not passed:
        raise RuntimeError('Mandatory verification checks failed; inspect the CSV')
    print('ALL VANILLA MANDATORY VERIFICATION CHECKS PASSED')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    torch.set_num_threads(1)
    verify(make_solver(BEST, a.device), BEST, OUTPUT)
