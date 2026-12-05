"""Verify the saved MCR coefficients without FEM results or optimization."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import mcr_refinement as mcr


## Saved coefficients

def load_coefficients(run_dir, space):
    with np.load(run_dir / 'MCR_coefficients.npz', allow_pickle=False) as z:
        assert str(z['status']) == 'stationary'
        assert bool(z['enriched']) and str(z['rule']) == 'common_gauss'
        assert tuple(z['shape']) == space.shape
        assert np.array_equal(z['pins'], space.pins)
        for axis, knots in zip('xyz', space.knots):
            assert np.array_equal(z['knots_' + axis], knots)
        a = z['a'].copy()
        provenance = str(z['provenance'])
        tol = float(z['tolerance_N'])
    with np.load(run_dir / 'elastic_predictor.npz', allow_pickle=False) as z:
        assert str(z['provenance']) == provenance
        ap = z['a'].copy()
    for coef in (a, ap):
        assert coef.shape == (space.nd,) and coef.dtype == np.float64
        assert np.isfinite(coef).all() and np.max(abs(coef[space.pins])) < 1e-14
    assert np.isfinite(tol) and tol > 0
    return a, ap, tol


def export_best(source):
    source = Path(source).resolve()
    destination = mcr.BEST_RUN
    if destination.exists():
        raise FileExistsError(destination)
    summary = json.loads((source / 'solve_summary.json').read_text())
    assert summary['seed'] == 4 and summary['status'] == 'stationary'
    S, _, _ = mcr.make_space()
    a, ap, tol = load_coefficients(source, S)
    assert summary['final_residual_N'] <= tol
    with (source / 'MCR_newton.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert int(rows[-1]['iteration']) == 21
    assert np.isclose(float(rows[-1]['residual_N']), summary['final_residual_N'], rtol=1e-12)
    names = ('MCR_coefficients.npz', 'elastic_predictor.npz',
             'MCR_newton.csv', 'solve_summary.json')
    destination.mkdir()
    for name in names:
        # Preserve the original coefficient and summary files; normalize CSV line endings.
        if name.endswith('.csv'):
            (destination / name).write_text((source / name).read_text(), encoding='ascii')
        else:
            shutil.copyfile(source / name, destination / name)
    b, bp, btol = load_coefficients(destination, S)
    assert np.array_equal(a, b) and np.array_equal(ap, bp) and tol == btol
    print('PASS: original seed-4 coefficients exported to', destination)


## Independent volume points and weak tests

def sample_bank(n=48000, seed=20261129):
    # The three depth strata from the original production verification.
    rng = np.random.default_rng(seed)
    counts = [int(.3*n), int(.3*n), n-2*int(.3*n)]
    x, w = [], []
    for lo, hi, count in zip([.00375, .003, 0.], [.004, .00375, .003], counts):
        z = rng.random((count, 3)) * mcr.DIMS
        z[:, 2] = lo + (hi-lo)*rng.random(count)
        x.append(z)
        w.append(np.full(count, mcr.DIMS[0]*mcr.DIMS[1]*(hi-lo)/count))
    return np.concatenate(x), np.concatenate(w)


def weak_probes(x, w, stress):
    # Six global and six near-surface virtual displacements, amplitude 1 um.
    lx, ly, lz = mcr.DIMS
    X, Y, Z = x.T
    values = []
    for local in (False, True):
        for j in range(6):
            kx, ky = (1+j//3)*np.pi/lx, np.pi/ly
            sx, cx = np.sin(kx*X+.17), np.cos(kx*X+.17)
            sy, cy = np.sin(ky*Y+.31), np.cos(ky*Y+.31)
            if local:
                f = np.exp((Z-lz)/.00035)
                df = f/.00035
            else:
                f = .7+Z/lz
                df = np.full(len(x), 1/lz)
            grad = 1e-6*np.column_stack((kx*cx*cy*f, -ky*sx*sy*f, sx*cy*df))
            q = np.zeros((len(x), 3, 3))
            q[:, j%3, :] = grad
            e = np.column_stack((q[:,0,0], q[:,1,1], q[:,2,2],
                                 (q[:,1,2]+q[:,2,1])/mcr.SQ2,
                                 (q[:,0,2]+q[:,2,0])/mcr.SQ2,
                                 (q[:,0,1]+q[:,1,0])/mcr.SQ2))
            values.append(float(w @ np.sum(e*stress, axis=1)))
    return (float(np.sqrt(np.mean(np.square(values[:6])))*1e6),
            float(np.sqrt(np.mean(np.square(values[6:])))*1e6))


## Physics verification

def verify(run_dir, energy_dir, device):
    material = mcr.AmbientMaterial()
    history = mcr.History(energy_dir, device, material)
    output = mcr.LOCAL_RUNS / 'verification' / ('best_run' if run_dir.resolve() == mcr.BEST_RUN.resolve() else run_dir.name)
    cache = output / 'history_cache' / history.provenance
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((run_dir / 'solve_summary.json').read_text())
    assert history.seed == int(summary['seed'])
    S, x, w = mcr.make_space()
    a, ap, saved_tol = load_coefficients(run_dir, S)
    gate = history.gate_check(cache)
    bank, _ = history.prepare_bank('common_gauss', x, w, cache)
    q0 = mcr.j2_fields(bank['eps'], bank, material)
    q1 = mcr.grid_candidate(S, a, bank, True, material)
    r0 = S.residual(q0['stress'])
    r1 = S.residual(q1['stress'])
    initial = float(np.linalg.norm(r0[S.free]))
    final = float(np.linalg.norm(r1[S.free]))
    tol = max(mcr.NL_ATOL_N, mcr.NL_RTOL*initial)
    gain = (q0['E']-q1['E'])*1000

    # Check the saved elastic direction against the original linear equation.
    de = S.grid_strain(ap)
    Hap = S.residual(de @ material.C.T)
    predictor_residual = float(np.linalg.norm((r0+Hap)[S.free]))
    predictor_tol = max(5e-7*initial, .05*tol)
    # Fixed-history quadratic elastic energy identity (no reference solution).
    e0 = bank['eps']-bank['ep']
    s0 = e0 @ material.C.T
    s1 = (e0+de) @ material.C.T
    elastic_gain = .5*float(w @ np.sum(e0*s0-(e0+de)*s1, axis=1))
    predicted_gain = -float(w @ np.sum(s0*de, axis=1))-.5*float(ap @ Hap)
    identity_error = abs(elastic_gain-predicted_gain)
    # Same inherited-history directional derivative check as production.
    ix = np.linspace(0, len(x)-1, 257, dtype=int)
    sub = {k: bank[k][ix] for k in ('eps', 'ep', 'k', 'w')}
    e = sub['eps']
    v = np.random.default_rng(33).normal(size=e.shape)
    v /= np.linalg.norm(v)
    h = 1e-7
    fd = (mcr.j2_fields(e+h*v, sub, material)['E']-mcr.j2_fields(e-h*v, sub, material)['E'])/(2*h)
    exact = float(np.sum(sub['w'][:,None]*mcr.j2_fields(e, sub, material)['stress']*v))
    derivative_error = abs(fd-exact)
    report = dict(seed=history.seed, stages=401, gate_ep_max=gate['ep_max'],
                  gate_kappa_max=gate['kappa_max'], quadrature_points=len(x),
                  free_coefficients=int(S.free.sum()), initial_residual_N=initial,
                  final_residual_N=final, tolerance_N=tol, archived_tolerance_N=saved_tol,
                  initial_potential_mJ=q0['E']*1000, final_potential_mJ=q1['E']*1000,
                  potential_gain_mJ=gain, maximum_yield_violation_MPa=q1['yield_max_MPa'],
                  predictor_linear_residual_N=predictor_residual, predictor_linear_tolerance_N=predictor_tol,
                  elastic_gain_mJ=elastic_gain*1000, elastic_identity_error_J=identity_error,
                  energy_directional_derivative_error_J=derivative_error)
    passed = (gate['passed'] and final <= tol and gain >= -1e-8
              and q1['yield_max_MPa'] <= .1 and predictor_residual <= predictor_tol
              and identity_error <= 1e-10 and derivative_error < max(1e-8, 2e-3*abs(exact)))
    del bank, q0, q1, de, e0, s0, s1, x, w
    # Fresh points: compare the actual committed baseline stress and refined stress.
    x, w = sample_bank()
    bank, _ = history.prepare_bank('fresh_C', x, w, cache)
    base = mcr.j2_fields(bank['eps'], bank, material)
    _, strain = S.at(a, x)
    refined = mcr.j2_fields(bank['eps']+strain, bank, material)
    parity = float(np.sqrt((w/w.sum()) @ np.sum((base['stress']-bank['s'])**2, axis=1))/1e6)
    bg, bl = weak_probes(x, w, bank['s'])
    rg, rl = weak_probes(x, w, refined['stress'])
    report.update(independent_points=len(x), independent_potential_gain_mJ=(base['E']-refined['E'])*1000,
                  independent_base_parity_MPa=parity, base_global_weak_RMS_uJ=bg,
                  refined_global_weak_RMS_uJ=rg, base_local_weak_RMS_uJ=bl,
                  refined_local_weak_RMS_uJ=rl, independent_yield_violation_MPa=refined['yield_max_MPa'],
                  additional_plastic_volume_pct=refined['plastic_pct'],
                  additional_kappa_max=float(refined['dg'].max()))
    report['passed'] = bool(passed and parity < .05 and refined['yield_max_MPa'] <= .1
                            and all(np.isfinite(v) for v in report.values()))
    mcr.json_save(output / 'verification.json', report)
    with (output / 'physics_verification.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['metric', 'value'])
        writer.writerows(report.items())
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit('MCR verification failed; inspect the reported residuals')
    print('ALL MCR VERIFICATION CHECKS PASSED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-from', type=Path)
    parser.add_argument('--run-dir', type=Path, default=mcr.BEST_RUN)
    parser.add_argument('--energy-run', type=Path, default=mcr.BEST_ENERGY)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.export_from:
            export_best(args.export_from)
        else:
            device = torch.device(args.device)
            if device.type == 'cuda':
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
            verify(args.run_dir, args.energy_run, device)


if __name__ == '__main__':
    main()
