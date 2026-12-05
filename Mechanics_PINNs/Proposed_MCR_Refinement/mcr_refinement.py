"""Refine the released Mechanical Energy PINN using a quadratic spline correction.
The plastic history is replayed at the spline quadrature points and held fixed during the ambient incremental minimization. No FEM solution is used."""
import argparse
import gc
import fcntl
import hashlib
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import scipy.sparse as sp
from scipy.interpolate import BSpline
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ENERGY_DIR = HERE.parent / 'Mechanics_Energy'
BEST_ENERGY = ENERGY_DIR / 'best_run'
BEST_RUN = HERE / 'best_run'
LOCAL_RUNS = ROOT / '_local_runs' / 'proposed_mcr_refinement'
DIMS = np.array([0.04, 0.008, 0.004])
VOLUME_M3 = float(np.prod(DIMS))
REPLAY_CHUNK = 60000
J2_CHUNK = 32768
MAX_NEWTON = 30
NL_RTOL = 1e-7
NL_ATOL_N = 1e-6
LINEAR_RTOL = 1e-9

SQ2 = np.sqrt(2.0)
EVAL_CHUNK = 16000
## Graded quadratic spline space
P = 2

def segments(edges_mm, counts):
    return np.concatenate([np.linspace(a, b, n + 1)[:-1] for a, b, n in zip(edges_mm[:-1], edges_mm[1:], counts)] + [np.array([edges_mm[-1]])]) * 0.001

def insert(edges, mask):
    return np.sort(np.r_[edges, ((edges[:-1] + edges[1:]) / 2)[np.asarray(mask, bool)]])
xc = segments([0, 3, 37, 40], [4, 16, 4])
yc = segments([0, 0.75, 1.5, 2.5, 5.5, 6.5, 7.25, 8], [1, 1, 2, 4, 2, 1, 1])
zc = segments([0, 0.75, 3, 4], [2, 4, 4])
xm = insert(xc, np.ones(24, bool))
ym = insert(yc, np.r_[np.ones(4, bool), np.zeros(4, bool), np.ones(4, bool)])
zm = insert(zc, [1, 1, 1, 0, 0, 1, 1, 1, 1, 1])
EDGES = {'coarse': (xc, yc, zc), 'medium': (xm, ym, zm)}
for a, b in zip(EDGES['coarse'], EDGES['medium']):
    assert all((np.any(np.isclose(v, b, rtol=0, atol=1e-14)) for v in a))
assert tuple((len(e) - 1 for e in EDGES['medium'])) == (48, 20, 18)

## Tensor product quadrature
def gauss_axis(edges, n=3):
    t, w = np.polynomial.legendre.leggauss(n)
    h = np.diff(edges)
    return (((edges[:-1, None] + edges[1:, None]) / 2 + h[:, None] * t / 2).ravel(), (h[:, None] * w / 2).ravel())

def grid_rule(edges, n=3):
    aw = [gauss_axis(e, n) for e in edges]
    q = tuple((a[0] for a in aw))
    w = tuple((a[1] for a in aw))
    x = np.stack(np.meshgrid(*q, indexing='ij'), axis=-1).reshape(-1, 3)
    W = np.einsum('i,j,k->ijk', *w).ravel()
    return (q, w, x, W)

def kron3(A):
    return sp.kron(sp.kron(A[0], A[1], format='csr'), A[2], format='csr')

def apply_axis(A, u, axis):
    v = np.moveaxis(u, axis, 0)
    s = v.shape
    v = np.asarray(A @ v.reshape(s[0], -1)).reshape((A.shape[0],) + s[1:])
    return np.moveaxis(v, 0, axis)

def tensor_apply(A, u):
    for ax in range(3):
        u = apply_axis(A[ax], u, ax)
    return u

## Spline displacement and strain operators
class Space:
    """Tensor product spline correction with six fixed gauge coefficients."""

    def __init__(self, edges, qax, wax):
        self.edges = tuple((np.asarray(e) for e in edges))
        self.knots = tuple((np.r_[np.repeat(e[0], P), e, np.repeat(e[-1], P)] for e in edges))
        self.shape = tuple((len(t) - P - 1 for t in self.knots))
        self.n = int(np.prod(self.shape))
        self.nd = 3 * self.n
        self.bs = [BSpline(t, np.eye(n), P, extrapolate=False) for t, n in zip(self.knots, self.shape)]
        self.greville = tuple((np.array([np.mean(t[i + 1:i + P + 1]) for i in range(n)]) for t, n in zip(self.knots, self.shape)))
        self.xyz = np.stack(np.meshgrid(*self.greville, indexing='ij'), axis=-1).reshape(-1, 3)
        self.qshape = tuple(map(len, qax))
        self.weights = np.einsum('i,j,k->ijk', *wax).ravel()
        self.V = tuple((sp.csr_matrix(b(x)) for b, x in zip(self.bs, qax)))
        self.D = tuple((sp.csr_matrix(b(x, nu=1)) for b, x in zip(self.bs, qax)))
        self.ops = [tuple((self.D[a] if a == j else self.V[a] for a in range(3))) for j in range(3)]
        self.adj = [tuple((a.T.tocsr() for a in op)) for op in self.ops]
        M = []
        DD = []
        GD = []
        for v, d, w in zip(self.V, self.D, wax):
            W = sp.diags(w)
            M.append((v.T @ W @ v).tocsr())
            DD.append((d.T @ W @ d).tocsr())
            GD.append((d.T @ W @ v).tocsr())
        self.M, self.DD, self.GD = (M, DD, GD)
        # Fix the six rigid-body gauge coefficients.
        self.pins = np.array([0, 1, 2, 3 * np.ravel_multi_index((self.shape[0] - 1, 0, 0), self.shape) + 1, 3 * np.ravel_multi_index((0, self.shape[1] - 1, 0), self.shape) + 2, 3 * np.ravel_multi_index((self.shape[0] - 1, 0, 0), self.shape) + 2])
        self.pins.sort()
        self.free = np.ones(self.nd, bool)
        self.free[self.pins] = False

    def grid_strain(self, a):
        a = np.asarray(a).reshape(self.shape + (3,))
        d = [tensor_apply(op, a).reshape(-1, 3) for op in self.ops]
        return np.column_stack((d[0][:, 0], d[1][:, 1], d[2][:, 2], (d[2][:, 1] + d[1][:, 2]) / SQ2, (d[2][:, 0] + d[0][:, 2]) / SQ2, (d[1][:, 0] + d[0][:, 1]) / SQ2))

    def residual(self, s):
        s = np.asarray(s)
        w = self.weights
        t = [s[:, [0, 5, 4]].copy(), s[:, [5, 1, 3]].copy(), s[:, [4, 3, 2]].copy()]
        out = np.zeros(self.shape + (3,))
        for j in range(3):
            t[j][:, np.arange(3) != j] /= SQ2
            out += tensor_apply(self.adj[j], (t[j] * w[:, None]).reshape(self.qshape + (3,)))
        return out.ravel()

    def stiffness(self, G, LAM):
        # Assemble the ambient elastic stiffness in Kelvin notation.
        A = [kron3([self.DD[k] if k == i else self.M[k] for k in range(3)]) for i in range(3)]
        lap = A[0] + A[1] + A[2]
        blocks = [[None] * 3 for _ in range(3)]
        for i in range(3):
            blocks[i][i] = G * lap + (LAM + G) * A[i]
            for j in range(i + 1, 3):
                a = kron3([self.GD[k] if k == i else self.GD[k].T if k == j else self.M[k] for k in range(3)])
                b = kron3([self.GD[k].T if k == i else self.GD[k] if k == j else self.M[k] for k in range(3)])
                blocks[i][j] = (LAM * a + G * b).tocsr()
                blocks[j][i] = blocks[i][j].T.tocsr()
        H = sp.bmat(blocks, format='csr')
        perm = np.arange(self.nd).reshape(3, self.n).T.ravel()
        H = H[perm, :][:, perm].tocsr()
        H.eliminate_zeros()
        H.sort_indices()
        return H

    def at(self, a, xyz, need_strain=True):
        # Evaluate only the local 3 x 3 x 3 spline support.
        a = np.asarray(a).reshape(self.shape + (3,))
        u = []
        es = []
        for lo in range(0, len(xyz), EVAL_CHUNK):
            x = np.asarray(xyz[lo:lo + EVAL_CHUNK])
            I = []
            V = []
            D = []
            for j, (b, t, n) in enumerate(zip(self.bs, self.knots, self.shape)):
                xj = np.clip(x[:, j], t[0], t[-1])
                span = np.clip(np.searchsorted(t, xj, side='right') - 1, P, n - 1)
                ids = span[:, None] - P + np.arange(P + 1)
                I.append(ids)
                V.append(np.take_along_axis(b(xj), ids, axis=1))
                if need_strain:
                    D.append(np.take_along_axis(b(xj, nu=1), ids, axis=1))
            loc = a[I[0][:, :, None, None], I[1][:, None, :, None], I[2][:, None, None, :]]

            def ev(v):
                return np.einsum('ni,nj,nk,nijkc->nc', *v, loc, optimize=True)
            u.append(ev(V))
            if need_strain:
                d = [ev([D[k] if k == j else V[k] for k in range(3)]) for j in range(3)]
                es.append(np.column_stack((d[0][:, 0], d[1][:, 1], d[2][:, 2], (d[2][:, 1] + d[1][:, 2]) / SQ2, (d[2][:, 0] + d[0][:, 2]) / SQ2, (d[1][:, 0] + d[0][:, 1]) / SQ2)))
        return (np.concatenate(u), np.concatenate(es) if need_strain else None)

## Spline verification
def rigid_modes(S):
    x = S.xyz - S.xyz.mean(axis=0)
    return np.column_stack([np.broadcast_to(e, x.shape).ravel() for e in np.eye(3)] + [np.cross(np.broadcast_to(e, x.shape), x).ravel() for e in np.eye(3)])

def verify_space(S, H, C, patch=False):
    DIMS = np.array([e[-1] for e in S.edges])
    for b, t, g in zip(S.bs, S.knots, S.greville):
        x = np.linspace(t[0], t[-1], 101)
        v = b(x)
        d = b(x, nu=1)
        assert np.max(abs(v.sum(1) - 1)) < 1e-12
        assert np.max(abs(d.sum(1))) < 1e-09
        assert np.max(abs(v @ g - x)) < 1e-13 and np.max(abs(d @ g - 1)) < 1e-10
        c = np.array([t[i + 1] * t[i + 2] for i in range(len(g))])
        assert np.max(abs(v @ c - x * x)) < 1e-13
    rng = np.random.default_rng(537)
    a = rng.normal(size=S.nd) * 1e-06
    a[S.pins] = 0
    R = S.residual(S.grid_strain(a) @ C.T)
    Ha = H @ a
    parity = np.linalg.norm(R - Ha) / np.linalg.norm(Ha)
    assert parity < 2e-11, parity
    z = rng.normal(size=S.nd)
    sym = abs(z @ Ha - a @ (H @ z)) / max(abs(z @ Ha), abs(a @ (H @ z)), 1e-12)
    assert sym < 1e-08, sym
    modes = rigid_modes(S)
    rel = np.linalg.norm(H @ modes, axis=0) / (np.max(abs(H.diagonal())) * np.linalg.norm(modes, axis=0))
    assert rel.max() < 1e-10, rel
    pins_xyz = np.array([[0, 0, 0], [DIMS[0], 0, 0], [0, DIMS[1], 0]])
    u, _ = S.at(a, pins_xyz, False)
    assert np.max(abs(np.r_[u[0], u[1, 1:], u[2, 2]])) < 1e-14
    print('PASS stiffness / Kelvin parity', parity, 'rigid residual', rel.max(), 'gauge', flush=True)
    result = dict(stiffness_parity=float(parity), symmetry_error=float(sym), rigid_mode_residual=float(rel.max()))
    if patch:
        a = np.zeros((S.n, 3))
        a[:, 0] = 0.02 * S.xyz[:, 1] * S.xyz[:, 2] / DIMS[2]
        a = a.ravel()
        assert np.max(abs(a[S.pins])) < 1e-15
        ep = S.grid_strain(a)
        assert np.max(abs(ep[:, :3].sum(1))) < 1e-12
        rhs = S.residual(ep @ C.T)
        b = np.zeros(S.nd)
        b[S.free] = spsolve(H[S.free, :][:, S.free], rhs[S.free])
        s = (S.grid_strain(b) - ep) @ C.T
        assert np.sqrt(np.mean(np.sum(s * s, axis=1))) < 0.01
        print('PASS compatible eigenstrain patch RMS Pa:', np.sqrt(np.mean(np.sum(s * s, axis=1))))
        result["patch_stress_RMS_Pa"] = float(np.sqrt(np.mean(np.sum(s * s, axis=1))))
        q, _, x, _ = grid_rule(S.edges)
        _, e = S.at(a, x)
        assert np.max(abs(e - S.grid_strain(a))) < 1e-12
    return result


## Shared material and file utilities

def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def json_save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def make_space():
    q, w, xyz, weights = grid_rule(EDGES['medium'])
    space = Space(EDGES['medium'], q, w)
    assert space.nd == 66000 and space.free.sum() == 65994
    assert len(xyz) == 466560
    assert np.isclose(weights.sum(), VOLUME_M3, rtol=1e-13)
    return space, xyz, weights


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class AmbientMaterial:
    """Reuse the NumPy material law and J2 update used by the original MCR."""
    def __init__(self):
        fem = ROOT / 'FEM_Mechanics'
        # Temporarily resolve the material package used by the NumPy J2 module.
        names = ('material', 'material.ss316l_properties')
        previous = {name: sys.modules.get(name) for name in names}
        try:
            package = types.ModuleType('material')
            package.__path__ = [str(fem / 'material')]
            sys.modules['material'] = package
            sys.modules.pop('material.ss316l_properties', None)
            props = load_module('material.ss316l_properties', fem / 'material' / 'ss316l_properties.py')
            package.ss316l_properties = props
            j2 = load_module('_mcr_numpy_j2', fem / 'j2_plasticity.py')
        finally:
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
        self.ref = props.SS316LProperties()
        self.update = j2.j2_update
        self.K, self.G = map(float, self.ref.elastic_moduli(298.))
        self.LAM = self.K - 2 * self.G / 3
        self.C = np.diag([2 * self.G] * 6)
        self.C[:3, :3] += self.LAM


## Replay the frozen mechanical history

class History:
    def __init__(self, run_dir, device, material):
        sys.path.insert(0, str(ENERGY_DIR))
        import mechanics_energy_verify as energy
        self.energy = energy
        self.train = energy.train
        self.run_dir = Path(run_dir).resolve()
        self.device = torch.device(device)
        self.material = material
        self.saved = energy.SavedModel(self.run_dir, self.device)
        self.saved.clamped.requires_grad_(False)
        self.saved.release.requires_grad_(False)
        self.physics = self.train.EnergyPhysics(self.train.MechanicalMaterial(dtype=torch.float32).to(self.device))
        self.ambient = self.train.AmbientThermal()
        self.thermal = self.train.make_thermal_loader(device=self.device)
        compact = (self.run_dir / 'gate_history.npz').is_file()
        metadata = self.run_dir / ('selected_seed.json' if compact else 'manifest.json')
        info = self.train.read_json(metadata)
        cfg = info if compact else info['config']
        self.seed = int(cfg['seed'])
        assert cfg['width'] == 48 and cfg['layers'] == 5
        if compact:
            assert cfg['stages'] == 401 and cfg['seed'] == 4
        else:
            assert cfg['lc'] == .0015 and cfg['uc'] == 1e-4 and cfg['release_stages'] == 20
            assert cfg['use_scheduler'] and cfg['learning_rate_first'] == .001
            assert cfg['learning_rate_later'] == .0002 and cfg['learning_rate_release'] == .0003
        identity = info['thermal_identity' if compact else 'thermal_loader_identity']
        if identity != self.train.thermal_identity(self.thermal):
            raise RuntimeError('Thermal checkpoint identity differs from the saved run')
        with torch.no_grad():
            kk, gg = self.physics.material.elastic_moduli(torch.tensor([298.], device=self.device))
        assert np.allclose([kk.item(), gg.item()], [material.K, material.G], rtol=2e-5)
        # Checkpoint and source hashes prevent reuse of an unrelated history cache.
        inputs = [metadata, self.run_dir / 'time_grid_s.npy', Path(__file__),
                  ENERGY_DIR / 'mechanics_energy_model.py', ENERGY_DIR / 'mechanics_energy_physics.py',
                  ENERGY_DIR / 'mechanics_energy_verify.py', ENERGY_DIR / 'mechanics_energy_train.py',
                  HERE.parent / 'mechanical_material.py', HERE.parent / 'j2_torch.py',
                  HERE.parent / 'thermal_loader.py', ROOT / 'FEM_Mechanics' / 'j2_plasticity.py']
        inputs += sorted(p for p in (ROOT / 'FEM_Mechanics' / 'material').rglob('*')
                         if p.is_file() and p.suffix in ('.py', '.csv', '.json', '.npz', '.npy'))
        inputs += [self.run_dir / 'checkpoints' / (energy.stage_name(i) + '.pt') for i in range(1, 402)]
        inputs += [self.run_dir / ('gate_history.npz' if compact else 'quadrature_anchors_v3.npz')]
        if not compact:
            inputs.append(self.run_dir / 'latest.pt')
        h = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
        for path in inputs:
            h.update(path.name.encode())
            h.update(file_hash(path).encode())
        h.update(str(self.device).encode())
        self.provenance = h.hexdigest()

    def base_fields(self, xyz):
        model = self.saved.model(401)
        e, u = [], []
        for i in range(0, len(xyz), EVAL_CHUNK):
            X = torch.as_tensor(xyz[i:i + EVAL_CHUNK], device=self.device, dtype=torch.float32) / model.lc
            with torch.enable_grad():
                _, uu, ee = self.physics.displacement_strain(model, X, create_graph=False)
            e.append(ee.detach().cpu().numpy())
            u.append(uu.detach().cpu().numpy())
        return np.concatenate(e), np.concatenate(u)

    def sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def replay(self, name, xyz, weights, cache):
        x = np.asarray(xyz, np.float64)
        w = np.asarray(weights, np.float64)
        cache = Path(cache)
        path = cache / (name + '.npz')
        partial = cache / (name + '_partial.npz')
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                self.check_cache(z, x, w)
                bank = {k: z[k] for k in ('x', 'w', 'eps', 'ep', 'k', 's')}
                elapsed = float(z['replay_seconds'])
            return bank, elapsed
        start, previous = 0, 0.0
        ep = np.zeros((len(x), 6), np.float32)
        k = np.zeros(len(x), np.float32)
        if partial.exists():
            with np.load(partial, allow_pickle=False) as z:
                self.check_cache(z, x, w)
                ep, k = z['ep'], z['k']
                start, previous = int(z['stage']), float(z['replay_seconds'])
            assert 0 < start < 401
        eps, stress = np.empty_like(ep), np.empty_like(ep)
        t0 = time.perf_counter()
        for step in range(start + 1, 402):
            model = self.saved.model(step)
            thermal = self.thermal if step <= 380 else self.ambient
            t = float(self.saved.times[step]) if step <= 380 else 12.
            for i in range(0, len(x), REPLAY_CHUNK):
                sl = slice(i, i + REPLAY_CHUNK)
                old = (torch.as_tensor(ep[sl], device=self.device), torch.as_tensor(k[sl], device=self.device))
                data = self.physics.prepare(x[sl], w[sl], thermal, t, device=self.device,
                                            dtype=torch.float32, history=old)
                f = self.physics.fields(model, data)
                en, kn = f['ep'].cpu().numpy(), f['kappa'].cpu().numpy()
                assert np.isfinite(en).all() and np.isfinite(kn).all() and np.all(kn + 1e-7 >= k[sl]), (name, step)
                ep[sl], k[sl] = en, kn
                if step == 401:
                    eps[sl], stress[sl] = f['strain'].cpu().numpy(), f['stress'].cpu().numpy()
            if step % 20 == 0 or step in (1, 381, 401):
                self.sync()
                elapsed = previous + time.perf_counter() - t0
                print(f'{name}: history {step}/401 | max kappa {k.max():.6g} | {elapsed:.1f}s', flush=True)
                if step < 401:
                    atomic_npz(partial, provenance=self.provenance, x=x, w=w, stage=step,
                               ep=ep, k=k, replay_seconds=elapsed)
        self.sync()
        elapsed = previous + time.perf_counter() - t0
        bank = dict(x=x, w=w, eps=eps, ep=ep, k=k, s=stress)
        atomic_npz(path, provenance=self.provenance, replay_seconds=elapsed, **bank)
        if partial.exists():
            partial.unlink()
        return bank, elapsed

    def check_cache(self, z, x, w):
        if (str(z['provenance']) != self.provenance or not np.array_equal(z['x'], x)
                or not np.array_equal(z['w'], w)):
            raise RuntimeError('History cache does not match the current model or quadrature')

    def prepare_bank(self, name, xyz, weights, cache):
        bank, elapsed = self.replay(name, xyz, weights, cache)
        e, _ = self.base_fields(bank['x'][:257])
        assert np.max(abs(e - bank['eps'][:257])) < 2e-7, (name, 'base strain mismatch')
        bank['ep_raw'] = bank['ep'].astype(np.float64)
        bank['ep'] = clean_ep(bank['ep'], self.material.C, name)
        bank['k'] = bank['k'].astype(np.float64)
        bank['eps'] = bank['eps'].astype(np.float64)
        return bank, elapsed

    def gate_check(self, cache):
        x, w, ep_ref, k_ref = self.energy.gate_reference(self.run_dir)
        bank, _ = self.replay('gate', x, w, cache)
        de = np.linalg.norm(bank['ep'].astype(float) - ep_ref, axis=1)
        dk = np.abs(bank['k'].astype(float) - k_ref)
        report = dict(ep_max=float(de.max()), ep_RMS=float(np.sqrt(np.mean(de**2))),
                      kappa_max=float(dk.max()), kappa_RMS=float(np.sqrt(np.mean(dk**2))))
        report['passed'] = bool(np.isfinite(de).all() and np.isfinite(dk).all() and max(de.max(), dk.max()) <= 1e-6)
        print('Gate replay:', report, flush=True)
        if not report['passed']:
            raise RuntimeError('Gate replay failed')
        return report

def clean_ep(ep, C, label):
    a = np.asarray(ep, np.float64)
    b = a.copy()
    b[:, :3] -= b[:, :3].mean(1)[:, None]
    b[:, 2] = -b[:, 0] - b[:, 1]
    shift = float(np.linalg.norm((b - a) @ C.T, axis=1).max() / 1000000.0)
    assert np.isfinite(shift) and shift <= 0.05, (label, shift)
    return b

## Incremental energy and elastic stiffness solver
def j2_fields(e, bank, material, full=False):
    # Evaluate the ambient reduced potential using the fixed previous state.
    N = len(e)
    s = np.empty((N, 6))
    den = np.empty(N)
    dg = np.empty(N)
    yp = np.empty(N)
    trial = np.empty(N)
    el = np.empty(N)
    diss = np.empty(N)
    if full:
        ep = np.empty((N, 6))
        k = np.empty(N)
    for i in range(0, N, J2_CHUNK):
        sl = slice(i, i + J2_CHUNK)
        r = material.update(e[sl], 298.0, bank['ep'][sl], bank['k'][sl], material.ref, compute_tangent=False, compute_energy=True)
        s[sl] = r.stress
        den[sl] = r.incremental_energy
        dg[sl] = r.delta_gamma
        yp[sl] = r.updated_yield_function
        trial[sl] = r.trial_yield_function
        el[sl] = r.incremental_energy - r.plastic_work
        diss[sl] = r.plastic_dissipation
        if full:
            ep[sl] = r.plastic_strain
            k[sl] = r.kappa
    assert np.isfinite(s).all() and np.isfinite(den).all()
    out = dict(stress=s, density=den, E=float(bank['w'] @ den), dg=dg, yield_max_MPa=float(np.maximum(yp, 0).max() / 1000000.0), trial_over_1MPa_pct=float(100 * (bank['w'] @ (trial > 1000000.0)) / bank['w'].sum()), plastic_pct=float(100 * (bank['w'] @ (dg > 1e-08)) / bank['w'].sum()), elastic_J=float(bank['w'] @ el), diss_J=float(bank['w'] @ diss))
    if full:
        out.update(ep=ep, kappa=k)
    return out

class ElasticSolver:
    """Scaled elastic stiffness with CG/GAMG and a true residual check."""

    def __init__(self, S, H):
        from petsc4py import PETSc
        self.S, self.H = (S, H)
        self.scale = 1 / np.sqrt(H.diagonal())
        assert np.isfinite(self.scale).all()
        s = self.scale.copy()
        s[~S.free] = 0
        A = H.multiply(s[:, None]).multiply(s[None, :]).tocsr() + sp.diags((~S.free).astype(float), format='csr')
        A.eliminate_zeros()
        A.sort_indices()
        self.A = PETSc.Mat().createAIJ(size=A.shape, csr=(A.indptr.astype(PETSc.IntType), A.indices.astype(PETSc.IntType), A.data.astype(PETSc.ScalarType)), comm=PETSc.COMM_SELF)
        self.A.setBlockSize(3)
        self.A.setOption(PETSc.Mat.Option.SPD, True)
        R = rigid_modes(S) / self.scale[:, None]
        R[~S.free] = 0
        Q, _ = np.linalg.qr(R)
        self.vectors = []
        for j in range(6):
            v = self.A.createVecRight()
            v.array[:] = Q[:, j]
            self.vectors.append(v)
        self.ns = PETSc.NullSpace().create(vectors=self.vectors, comm=PETSc.COMM_SELF)
        self.A.setNearNullSpace(self.ns)
        self.ksp = PETSc.KSP().create(PETSc.COMM_SELF)
        self.ksp.setOperators(self.A)
        self.ksp.setType('cg')
        self.ksp.getPC().setType('gamg')
        self.ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
        self.ksp.setTolerances(rtol=LINEAR_RTOL, atol=1e-13, max_it=1500)
        self.ksp.setUp()

    def solve(self, rhs, tol):
        rhs = np.array(rhs, float)
        rhs[~self.S.free] = 0
        norm = np.linalg.norm(rhs)
        target = max(5e-07 * norm, 0.05 * tol)
        step = np.zeros_like(rhs)
        its = 0
        for refinement in range(4):
            r = rhs - self.H @ step
            r[~self.S.free] = 0
            err = np.linalg.norm(r)
            if err <= target:
                return (step, its, float(err))
            b = self.A.createVecRight()
            x = self.A.createVecRight()
            b.array[:] = self.scale * r
            x.set(0)
            self.ksp.solve(b, x)
            reason = self.ksp.getConvergedReason()
            its += self.ksp.getIterationNumber()
            if reason <= 0:
                raise RuntimeError(f'CG/GAMG failed {reason}; true residual {err}')
            step += self.scale * x.array
            step[~self.S.free] = 0
            b.destroy()
            x.destroy()
        r = rhs - self.H @ step
        r[~self.S.free] = 0
        err = np.linalg.norm(r)
        if err > target:
            raise RuntimeError(f'True linear residual {err:.3e} > {target:.3e} N')
        return (step, its, float(err))

    def close(self):
        self.ksp.destroy()
        self.A.destroy()
        self.ns.destroy()
        for v in self.vectors:
            v.destroy()

def grid_candidate(S, a, b, enriched, material):
    e = S.grid_strain(a)
    if enriched:
        e += b['eps']
    return j2_fields(e, b, material)

def solve_case(name, S, bank, enriched, a0, tol, rule, material, OUT, PROV):
    path = OUT / f'{name}_coefficients.npz'
    part = OUT / f'{name}_partial.npz'
    logpath = OUT / f'{name}_newton.csv'
    hh = hashlib.sha256(PROV.encode())
    hh.update(name.encode())
    hh.update(str(enriched).encode())
    hh.update(rule.encode())
    hh.update(np.asarray([tol]).tobytes())
    for t in S.knots:
        hh.update(t.tobytes())
    hh.update(np.asarray(a0).tobytes())
    finger = hh.hexdigest()
    a = np.array(a0, dtype=float, copy=True)
    logs = []
    start = 0
    prev = 0.0
    status = 'iteration_cap'
    # Resume only when the original inputs and tolerance agree.
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            assert str(z['fingerprint']) == finger
            a = z['a']
            status = str(z['status'])
            prev = float(z['solve_seconds'])
            start = int(z['iteration'])
        if status == 'stationary':
            q = grid_candidate(S, a, bank, enriched, material)
            gn = float(np.linalg.norm(S.residual(q['stress'])[S.free]))
            assert gn <= tol * (1 + 1e-06)
            print('Restored', name, gn)
            return dict(S=S, a=a, enriched=enriched, status=status, seconds=prev, rule=rule, tol=tol, residual=gn)
        return dict(S=S, a=a, enriched=enriched, status=status, seconds=prev, rule=rule, tol=tol, residual=float(np.linalg.norm(S.residual(grid_candidate(S, a, bank, enriched, material)['stress'])[S.free])))
    if part.exists():
        with np.load(part, allow_pickle=False) as z:
            assert str(z['fingerprint']) == finger
            a = z['a']
            start = int(z['iteration'])
            prev = float(z['solve_seconds'])
            logs = json.loads(str(z['logs_json']))
    assert np.max(abs(a[S.pins])) < 1e-14
    t0 = time.perf_counter()
    H = S.stiffness(material.G, material.LAM)
    verify_space(S, H, material.C)
    assembly = time.perf_counter() - t0
    solver = ElasticSolver(S, H)
    setup = time.perf_counter() - t0 - assembly
    print(f'Assembly + verification {assembly:.3f}s; preconditioner {setup:.3f}s', flush=True)
    try:
        for it in range(start, MAX_NEWTON + 1):
            q = grid_candidate(S, a, bank, enriched, material)
            r = S.residual(q['stress'])
            gauge = float(np.linalg.norm(r[~S.free]))
            r[~S.free] = 0
            gn = float(np.linalg.norm(r))
            row = dict(iteration=it, potential_mJ=q['E'] * 1000.0, residual_N=gn, tolerance_N=tol, gauge_residual_N=gauge, plastic_pct=q['plastic_pct'], yield_max_MPa=q['yield_max_MPa'])
            logs.append(row)
            print(name, it, 'residual', gn, 'target', tol, 'energy mJ', row['potential_mJ'], flush=True)
            if gn <= tol:
                status = 'stationary'
                break
            if it == MAX_NEWTON:
                break
            linear_start = time.perf_counter()
            step, its, err = solver.solve(-r, tol)
            linear_seconds = time.perf_counter() - linear_start
            slope = float(r @ step)
            assert np.isfinite(slope) and slope < 0
            # Save the full first elastic direction before the line search.
            if it == 0:
                atomic_npz(OUT / 'elastic_predictor.npz', provenance=PROV, a=step, linear_seconds=linear_seconds)
            accepted = False
            for j in range(18):
                alpha = 0.5 ** j
                trial = a + alpha * step
                qn = grid_candidate(S, trial, bank, enriched, material)
                if qn['E'] <= q['E'] + 0.0001 * alpha * slope + 2e-15:
                    accepted = True
                    break
            row.update(linear_iterations=its, linear_true_residual_N=err, linear_seconds=linear_seconds, alpha=alpha if accepted else 0.0, elapsed_s=prev + time.perf_counter() - t0)
            if not accepted:
                status = 'line_search_failed'
                break
            a = trial
            atomic_npz(part, fingerprint=finger, a=a, iteration=it + 1, solve_seconds=prev + time.perf_counter() - t0, logs_json=json.dumps(logs))
            del q, qn, r, step
    finally:
        solver.close()
        del solver, H
        gc.collect()
    elapsed = prev + time.perf_counter() - t0
    timing_file = OUT / 'assembly_sessions.json'
    sessions = json.loads(timing_file.read_text()) if timing_file.exists() else []
    sessions.append(dict(assembly_verification_s=assembly, preconditioner_s=setup, start_iteration=start))
    json_save(timing_file, sessions)
    q = grid_candidate(S, a, bank, enriched, material)
    gn = float(np.linalg.norm(S.residual(q['stress'])[S.free]))
    assert np.max(abs(a[S.pins])) < 1e-14
    if status == 'stationary':
        assert gn <= tol
    pd.DataFrame(logs).to_csv(logpath, index=False, lineterminator="\n")
    atomic_npz(path, provenance=PROV, fingerprint=finger, a=a, status=status, solve_seconds=elapsed, iteration=it, shape=S.shape, pins=S.pins, knots_x=S.knots[0], knots_y=S.knots[1], knots_z=S.knots[2], enriched=enriched, rule=rule, tolerance_N=tol)
    if part.exists():
        part.unlink()
    return dict(S=S, a=a, enriched=enriched, status=status, seconds=elapsed, rule=rule, tol=tol, residual=gn)

## Production refinement

def run_refinement(run_dir, device, material):
    from mpi4py import MPI
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError('MCR uses a single MPI process')
    history = History(run_dir, device, material)
    out = LOCAL_RUNS / f'seed_{history.seed}'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'refinement.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        refine(history, material, out)


def refine(history, material, out):
    cache = out / 'history_cache'
    provenance = history.provenance
    manifest = out / 'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())['provenance'] == provenance, 'Refinement inputs changed; use a fresh output directory'
    else:
        json_save(manifest, dict(seed=history.seed, provenance=provenance, device=str(history.device)))
    gate = history.gate_check(cache)
    json_save(out / 'gate_replay.json', gate)
    S, x, w = make_space()
    bank, replay_seconds = history.prepare_bank('common_gauss', x, w, cache)

    # Check the incremental potential derivative with the inherited plastic history.
    i = np.linspace(0, len(x) - 1, 257, dtype=int)
    sub = {k: bank[k][i] for k in ('eps', 'ep', 'k', 'w')}
    e0 = sub['eps']
    r = j2_fields(e0, sub, material)
    v = np.random.default_rng(33).normal(size=e0.shape)
    v /= np.linalg.norm(v)
    h = 1e-7
    fd = (j2_fields(e0 + h*v, sub, material)['E'] - j2_fields(e0 - h*v, sub, material)['E']) / (2*h)
    exact = float(np.sum(sub['w'][:, None] * r['stress'] * v))
    assert abs(fd - exact) < max(1e-8, 2e-3 * abs(exact)), (fd, exact)
    q0 = j2_fields(bank['eps'], bank, material)
    initial_residual = float(np.linalg.norm(S.residual(q0['stress'])[S.free]))
    tol = max(NL_ATOL_N, NL_RTOL * initial_residual)
    result = solve_case('MCR', S, bank, True, np.zeros(S.nd), tol, 'common_gauss', material, out, provenance)
    q1 = grid_candidate(S, result['a'], bank, True, material)
    predictor = out / 'elastic_predictor.npz'
    if predictor.exists():
        with np.load(predictor, allow_pickle=False) as z:
            assert str(z['provenance']) == provenance
            pred_seconds = float(z['linear_seconds'])
    elif result['status'] == 'stationary' and not np.any(result['a']):
        pred_seconds = 0.
        atomic_npz(predictor, provenance=provenance, a=np.zeros(S.nd), linear_seconds=0.)
    else:
        raise RuntimeError('Missing first predictor checkpoint')
    gain = (q0['E'] - q1['E']) * 1e3
    passed = result['status'] == 'stationary' and q1['yield_max_MPa'] <= .1 and gain >= -1e-8
    summary = dict(seed=history.seed, status=result['status'], initial_residual_N=initial_residual,
                   final_residual_N=result['residual'], tolerance_N=tol, train_gain_mJ=gain,
                   train_base_potential_mJ=q0['E']*1e3, train_final_potential_mJ=q1['E']*1e3,
                   train_yield_max_MPa=q1['yield_max_MPa'], train_replay_s=replay_seconds,
                   solve_s=result['seconds'], first_predictor_linear_s=pred_seconds,
                   production_MCR_s=replay_seconds+result['seconds'], passed=bool(passed))
    sessions = out / 'assembly_sessions.json'
    if sessions.exists():
        rows = json.loads(sessions.read_text())
        summary['assembly_verification_s'] = sum(r['assembly_verification_s'] for r in rows)
        summary['preconditioner_s'] = sum(r['preconditioner_s'] for r in rows)
        summary['remaining_solve_s'] = result['seconds'] - summary['assembly_verification_s'] - summary['preconditioner_s'] - pred_seconds
    json_save(out / 'solve_summary.json', summary)
    print(json.dumps(summary, indent=2))
    if not passed:
        raise SystemExit('MCR did not pass the original convergence checks')
    print('MCR refinement complete:', out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=BEST_ENERGY)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--self-test', action='store_true', help='Check the spline and material operators on a small grid')
    args = parser.parse_args()
    torch.set_num_threads(2)
    os.environ.setdefault("NUMBA_NUM_THREADS", "2")
    with threadpool_limits(limits=2):
        material = AmbientMaterial()
        edges = tuple(np.linspace(0, L, 4) for L in DIMS)
        q, w, _, _ = grid_rule(edges)
        test = Space(edges, q, w)
        verify_space(test, test.stiffness(material.G, material.LAM), material.C, patch=True)
        if args.self_test:
            S, _, _ = make_space()
            print('PASS: production spline shape', S.shape, 'free coefficients', int(S.free.sum()))
            return
        device = torch.device(args.device)
        if device.type == 'cuda':
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
        run_refinement(args.run_dir, device, material)


if __name__ == '__main__':
    main()
