"""Incremental thermomechanical FEM solver for a laser-heated SS316L substrate.

The fixed 40 x 8 x 4 mm substrate uses quadratic tetrahedral displacement fields, temperature-dependent small-strain J2 plasticity with nonlinear
isotropic hardening, and a consistent algorithmic tangent.
Temperatures are prescribed from FEM7. Deposition, phase change and annealing are excluded.

The bottom is clamped during heating and cooling (0-12 s), followed by closure at 298 K and proportional release of the clamp reactions.
Newton iterations use incremental potential backtracking. The solver is serial and saves quadrature-point history and atomic HDF5 checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback

import h5py
import numpy as np

## Global settings
ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT.parent / "_local_runs" / "mechanical_fem"

# Substrate dimensions (m)
LX, LY, LZ = 0.040, 0.008, 0.004

# Reference and material cutoff temperatures (K)
AMBIENT = 298.0
CUT_K = 1673.15

# Mesh subdivisions (full domain), half-domain flag and thermal increment stride
CONFIGS = {
    "P2_80_I1": (80, 20, 12, True, 1),
    "P2_80_I1_FULL": (80, 20, 12, False, 1),
    "P2_120_I1": (120, 30, 18, True, 1),
    "P2_120_I2": (120, 30, 18, True, 2),
    "P2_120_I4": (120, 30, 18, True, 4),
    "P2_160_I1": (160, 40, 24, True, 1),
    "P2_160_I2": (160, 40, 24, True, 2),}


## Utility functions
def _imports():
    try:
        import basix
        import basix.ufl
        import dolfinx
        from dolfinx import fem, mesh as dmesh
        from dolfinx.fem import petsc as fp
        from mpi4py import MPI
        from petsc4py import PETSc
        import ufl
    except ImportError as e:
        raise RuntimeError(
            "Install a coherent conda-forge FEniCSx environment (fenics-dolfinx, "
            "fenics-basix, petsc4py, mpi4py, scipy, h5py); avoid mixing "
            "system and conda PETSc libraries. Missing: " + str(e)
        ) from e
    return basix, dolfinx, fem, dmesh, fp, MPI, PETSc, ufl


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_safe(v):
    if isinstance(v, (np.integer, np.floating)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(f"Unsupported JSON type: {type(v)!r}")


def _save_json(path: Path, data: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=_json_safe) + "\n")
    os.replace(tmp, path)


def _append_event(path: Path, event: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, default=_json_safe) + "\n")
        f.flush()


def kstrain(w, ufl):
    # Kelvin strain order: xx, yy, zz, sqrt(2)yz, sqrt(2)xz, sqrt(2)xy
    s2 = np.sqrt(0.5)
    return ufl.as_vector([
        w[0].dx(0), w[1].dx(1), w[2].dx(2),
        s2 * (w[1].dx(2) + w[2].dx(1)),
        s2 * (w[0].dx(2) + w[2].dx(0)),
        s2 * (w[0].dx(1) + w[1].dx(0)),
    ])


def _orthogonal_columns(M: np.ndarray, tolerance=1e-13):
    # Modified Gram-Schmidt with reorthogonalization
    q = []
    for v in M.T:
        p = v.astype(float, copy=True)
        for z in q:
            p -= np.dot(z, p) * z
        for z in q:
            p -= np.dot(z, p) * z
        n = np.linalg.norm(p)
        if n < tolerance:
            raise RuntimeError("Dependent rigid modes in nullspace construction")
        q.append(p / n)
    return np.stack(q, axis=1)


def _levels(reader, times, stride: int) -> np.ndarray:
    levels = np.asarray(reader.select_levels(stride), dtype=np.int64)
    target = np.arange(0, 381, stride, dtype=np.int64)
    if not np.array_equal(levels, target):
        raise RuntimeError(f"I{stride} schedule mismatch, got {levels!r}")
    if len(times) != 381 or not (np.isclose(times[0], 0)
        and np.isclose(times[240], 3.0) and np.isclose(times[380], 12.0)):
        raise RuntimeError("FEM7 time levels differ from validated 0/3/12 s schedule")
    if 240 not in levels:
        raise RuntimeError("3-second laser shutoff must occur at a mechanical level")
    return levels

## Mechanical FEM solver
class FenicsMechanics:
    def __init__(self, nx: int, ny_full: int, nz: int, *, half=True,
                 thermal_dir=None, output_dir=None, ksp_rtol=1e-9,
                 newton_rtol=1e-8, newton_atol_N=1e-7,
                 max_newton=25, cache=True, test_mode=False):
        (self.basix, self.dolfinx, self.fem, self.dmesh, self.fp,
         self.MPI, self.PETSc, self.ufl) = _imports()
        from material.ss316l_properties import SS316LProperties
        from j2_plasticity import j2_update
        from thermal_transfer import FEMTemperatureReader

        if self.MPI.COMM_WORLD.size != 1:
            raise RuntimeError("This checkpointed quadrature-history runner is serial only; no mpiexec -n >1")
        if nx < 1 or ny_full < 2 or nz < 1 or (half and ny_full % 2):
            raise ValueError("Invalid mesh subdivisions")
        self.nx, self.ny_full, self.nz, self.half = nx, ny_full, nz, half
        self.domain_width = LY / 2.0 if half else LY
        self.output = Path(output_dir).resolve() if output_dir else RESULTS_DIR / "verification"
        self.output.mkdir(parents=True, exist_ok=True)
        self.mat = SS316LProperties()
        self.j2 = j2_update
        self.reader = FEMTemperatureReader(thermal_dir)
        self.times = self.reader.times_s
        self.ksp_rtol, self.newton_rtol = ksp_rtol, newton_rtol
        self.newton_atol_N, self.max_newton = newton_atol_N, max_newton
        self._cache = cache
        # Create the full or symmetric half-domain mesh and P2 displacement space
        self.mesh = self.dmesh.create_box(
            self.MPI.COMM_SELF,
            [np.array([0., 0., 0.]), np.array([LX, self.domain_width, LZ])],
            [nx, ny_full // 2 if half else ny_full, nz],
            cell_type=self.dmesh.CellType.tetrahedron,
        )
        msh = self.mesh
        self.V = self.fem.functionspace(msh, ("Lagrange", 2, (3,)))
        self.u = self.fem.Function(self.V, name="displacement")
        self.dof_coords = np.asarray(self.V.tabulate_dof_coordinates(), dtype=np.float64)
        if self.V.dofmap.index_map_bs != 3 or self.u.x.array.size != 3 * len(self.dof_coords):
            raise RuntimeError("Expected blocked 3D P2 vector space with x,y,z ordering")
        self.ndofs = self.u.x.array.size
        # Four-point tetrahedral quadrature for stress, tangent and history
        self.qdegree = 2
        self.qpts, self.qweights = self.basix.make_quadrature(self.basix.CellType.tetrahedron, 2)
        self.qpts = np.asarray(self.qpts, dtype=np.float64)
        self.qweights = np.asarray(self.qweights, dtype=np.float64)
        self.nqp = len(self.qweights)
        if self.nqp != 4 or np.any(self.qweights <= 0) or not np.isclose(self.qweights.sum(), 1/6):
            raise RuntimeError("Expected four-point, all-positive, degree-2 tetrahedral quadrature")
        self.ncell = msh.topology.index_map(msh.topology.dim).size_local
        self.cells = np.arange(self.ncell, dtype=np.int32)
        qe = lambda shape: self.basix.ufl.quadrature_element(
            msh.basix_cell(), degree=2, scheme="default", value_shape=shape
        )
        self.Q0 = self.fem.functionspace(msh, qe(()))
        self.Q6 = self.fem.functionspace(msh, qe((6,)))
        self.Q66 = self.fem.functionspace(msh, qe((6, 6)))
        self.sigfun = self.fem.Function(self.Q6, name="kelvin_stress")
        self.Cfun = self.fem.Function(self.Q66, name="algorithmic_tangent")
        self.qmap0 = self._qmap(self.Q0, 1)
        self.qmap6 = self._qmap(self.Q6, 6)
        self.qmap66 = self._qmap(self.Q66, 36)
        self.strain_expr = self.fem.Expression(kstrain(self.u, self.ufl), self.qpts)
        self.coord_expr = self.fem.Expression(self.ufl.SpatialCoordinate(msh), self.qpts)
        self.q_xyz = np.asarray(self.coord_expr.eval(msh, self.cells)).reshape(-1, 3)
        if not np.all(np.isfinite(self.q_xyz)):
            raise RuntimeError("Nonfinite mechanics quadrature points")
        self.qvol = self._physical_qweights()
        expected = LX * self.domain_width * LZ
        if not np.isclose(np.sum(self.qvol), expected, rtol=1e-11, atol=1e-16):
            raise RuntimeError("FEniCSx mesh/quadrature physical volume mismatch")
        # Start from the stress-free state at 298 K
        self.T = np.full(self.ncell * self.nqp, AMBIENT)
        self.hot_ever = np.zeros(self.ncell*self.nqp, dtype=bool)
        self.peak_T = np.full(self.ncell*self.nqp, AMBIENT)
        self.ep = np.zeros((self.ncell * self.nqp, 6), dtype=np.float64)
        self.kappa = np.zeros(self.ncell * self.nqp, dtype=np.float64)
        self.trial = None
        # Interpolate the thermal history at mechanical quadrature points
        self.mapping = self.reader.build_transfer(
            self.q_xyz, mesh_tag=f"fenicsx_P2_{nx}_{ny_full}_{nz}",
            domain="half" if half else "full", degree=2,
            cache_dir=self.output / "transfer_cache", use_cache=cache,
        )
        self.reference_temperature = self.reader.at_points(self.mapping, 0)
        if np.max(np.abs(self.reference_temperature - AMBIENT)) > 5e-7:
            raise RuntimeError("FEM7 initial temperature does not match stress-free 298 K")
        # DOLFINx 0.10 requires explicit vertex-to-cell adjacency for
        # locate_dofs_topological(V.sub(i), 0, vertex_ids).
        # Vertex IDs returned by locate_entities(mesh, 0, ...) alone do not
        # ensure that this connectivity has been constructed.
        self.mesh.topology.create_connectivity(0, self.mesh.topology.dim)
        self.bcs_bottom, self.bcs_sym = self._build_bcs()
        self.clamp_bcs = self.bcs_bottom + self.bcs_sym
        self.mask_bottom = np.repeat(np.isclose(self.dof_coords[:,2], 0., atol=5e-11), 3)
        self.mask_sym = np.zeros(self.ndofs, dtype=bool)
        if self.half:
            self.mask_sym[1::3] = np.isclose(self.dof_coords[:,1], self.domain_width, atol=5e-11)
        self.bcs_gauge, self.mask_gauge = self._build_release_point_gauges()
        # Release has symmetry and only 3 (half) / 6 (full) discrete gauge constraints.
        # These eliminate the algebraic rigid nullspace without retaining a clamp.
        self.release_bcs = self.bcs_sym + self.bcs_gauge
        self.pmode_clamped = self._rigid_columns(clamped=True)
        self.pmode_released = self._rigid_columns(clamped=False)
        self.f0 = np.zeros(self.ndofs, dtype=np.float64)
        self.release_fraction = 1.0
        self.stage = "loading"
        self.level = 0
        self.clamped_state = None
        self.release_dissipation_total = 0.0
        self.step_log = []
        self.elapsed_loading = 0.0
        self.elapsed_release = 0.0
        self.elapsed_closing = 0.0
        # Weak equilibrium residual and consistent Newton tangent
        v, du = self.ufl.TestFunction(self.V), self.ufl.TrialFunction(self.V)
        dx = self.ufl.Measure("dx", domain=msh,
                              metadata={"quadrature_degree":2, "quadrature_scheme":"default"})
        self.L = self.fem.form(self.ufl.inner(self.sigfun, kstrain(v, self.ufl)) * dx)
        self.a = self.fem.form(
            self.ufl.inner(kstrain(v, self.ufl),
                           self.ufl.dot(self.Cfun, kstrain(du, self.ufl))) * dx)
        # Record the source and mesh identity for safe checkpoint continuation
        self.therm_fingerprint = self.reader.inspect()["temperature_source_fingerprint"]
        self.metadata = {
            "name":f"P2_{nx}_I1" if half else f"P2_{nx}_I1_FULL",
            "nx":nx,"ny_full":ny_full,"nz":nz,"half":half,"quadrature_degree":2,
            "number_of_elements":self.ncell,"ndofs":self.ndofs,
            "n_quadrature_points":len(self.qvol),"thermal_fingerprint":self.therm_fingerprint,
            "source_hashes":{name:_sha(ROOT/name) for name in (
                Path(__file__).name, "j2_plasticity.py",
                "material/ss316l_properties.py",
                "material/ozcan_table1.csv",
                "material/ozcan_table2.csv",
                "thermal_transfer.py")},
            "dolfinx_version":self.dolfinx.__version__,
            "basix_version":self.basix.__version__,
            "petsc_version":str(self.PETSc.Sys.getVersion()),
            "python_version":platform.python_version(),
            "thermal_times":len(self.times),
        }
        self.ckpath = self.output / "checkpoint.h5"
        self.eventspath = self.output / "events.jsonl"
        self.snapshotpath = self.output / "history_snapshots.h5"
        self.probepath = self.output / "probe_history.h5"
        self.history_levels = frozenset(list(range(0, 381, 20)) + [240, 380])
        self.probe_indices, self.probe_targets = self._choose_probes()
        self.test_mode = test_mode

    ## Quadrature mapping and boundary conditions
    def _qmap(self, Q, blocksize):
        dm = Q.dofmap
        # Basix quadrature vector/tensor elements are blocked in DOLFINx.
        if dm.index_map_bs != blocksize:
            raise RuntimeError(f"Quadrature blocksize {dm.index_map_bs} != {blocksize}")
        actual_pts = np.asarray(Q.element.interpolation_points)
        if actual_pts.shape != self.qpts.shape or not np.allclose(actual_pts, self.qpts, atol=1e-13):
            raise RuntimeError("Quadrature element interpolation ordering differs from Basix integration rule")
        ids = np.array([dm.cell_dofs(int(c)) for c in self.cells], dtype=np.int32)
        if ids.shape != (self.ncell, self.nqp):
            raise RuntimeError("Unexpected quadrature DoF layout (number of quadrature points)")
        return ids.reshape(-1)

    def _physical_qweights(self):
        # Linear geometric mesh; 1/6 factor already included in qweights.
        geom_dof = np.asarray(self.mesh.geometry.dofmap, dtype=np.int32)
        verts = self.mesh.geometry.x[geom_dof[:self.ncell, :4], :3]
        jac = np.stack((verts[:,1]-verts[:,0], verts[:,2]-verts[:,0],
                        verts[:,3]-verts[:,0]), axis=-1)
        det = np.abs(np.linalg.det(jac))
        if np.min(det) <= 0.0:
            raise RuntimeError("Degenerate tetrahedron")
        return (det[:,None]*self.qweights[None,:]).reshape(-1)

    def _build_bcs(self):
        zero_vec = np.zeros(3, dtype=self.PETSc.ScalarType)
        bottom = self.fem.locate_dofs_geometrical(
            self.V, lambda x: np.isclose(x[2],0.0,atol=5e-11)
        )
        if len(bottom) == 0:
            raise RuntimeError("No bottom displacement dofs found")
        bb = [self.fem.dirichletbc(zero_vec, bottom, self.V)]
        sym = []
        if self.half:
            facets = self.dmesh.locate_entities_boundary(
                self.mesh, self.mesh.topology.dim-1,
                lambda x: np.isclose(x[1], self.domain_width, atol=5e-11))
            ydofs = self.fem.locate_dofs_topological(
                self.V.sub(1), self.mesh.topology.dim-1, facets)
            if len(ydofs) == 0:
                raise RuntimeError("No half-domain symmetry dofs found")
            sym = [self.fem.dirichletbc(self.PETSc.ScalarType(0), ydofs, self.V.sub(1))]
        return bb, sym

    def _build_release_point_gauges(self):
        """Minimal, statically determinate point gauges, not a physical clamp.

        Half: (u_x,u_z) at A=(0,y_sym,0), u_z at B=(Lx,y_sym,0),
        plus the existing symmetry u_y=0. Full: 3-2-1 at three
        non-collinear bottom vertices. All pins start at zero displacement
        because the bottom was clamped during the thermal history.
        """
        if self.half:
            ys = self.domain_width
            choices = [((0., ys, 0.), (0,2)), ((LX, ys, 0.), (2,))]
        else:
            choices = [((0.,0.,0.), (0,1,2)),
                       ((LX,0.,0.), (1,2)),
                       ((0.,LY,0.), (2,))]
        bcs=[]
        mask=np.zeros(self.ndofs, dtype=bool)
        for xyz, components in choices:
            target=np.asarray(xyz, dtype=float)
            verts=self.dmesh.locate_entities(
                self.mesh, 0,
                lambda x, t=target: np.logical_and.reduce(
                    [np.isclose(x[j],t[j],atol=5.e-11) for j in range(3)]))
            if len(verts)!=1:
                raise RuntimeError(f"Expected exactly one gauge vertex at {xyz}; got {len(verts)}")
            for component in components:
                vsub=self.V.sub(component)
                dofs=np.asarray(self.fem.locate_dofs_topological(vsub,0,verts),dtype=np.int32)
                if len(dofs)!=1 or np.any(mask[dofs]):
                    raise RuntimeError(f"Invalid gauge DOF for {xyz} component {component}: {dofs}")
                mask[dofs]=True
                bcs.append(self.fem.dirichletbc(self.PETSc.ScalarType(0),dofs,vsub))
        if np.count_nonzero(mask)!=(3 if self.half else 6):
            raise RuntimeError("Incorrect number of release gauge constraints")
        if np.any(mask & self.mask_sym):
            raise RuntimeError("Release gauges must not duplicate symmetry constraints")
        return bcs, mask

    ## Probe selection and displacement gauge
    def _choose_probes(self):
        """Select and freeze real mechanical quadrature points near physical landmarks.

        These are NOT stress-recovery points. PINN evaluation should use the
        stored exact reference quadrature_xyz_m coordinates, especially on P2_160.
        """
        targets=[]
        for x in (0.004,0.012,0.024,0.036):
            for z in (LZ-0.00010, LZ-0.0010, 0.0010):
                targets.append((x, self.domain_width - 0.0002, z))
        targets=np.asarray(targets, dtype=float)
        inds=[]
        used=set()
        for xyz in targets:
            d2=np.sum((self.q_xyz-xyz[None,:])**2,axis=1)
            n=min(32,len(d2))
            candidates=np.argpartition(d2,n-1)[:n]
            candidates=candidates[np.argsort(d2[candidates])]
            found=next((int(i) for i in candidates if int(i) not in used),None)
            if found is None:
                raise RuntimeError("Not enough distinct quadrature points for probes")
            inds.append(found)
            used.add(found)
        return np.asarray(inds,dtype=np.int64), targets

    def _quadrature_displacement(self):
        return np.asarray(self.fem.Expression(self.u,self.qpts).eval(
            self.mesh,self.cells),dtype=float).reshape(-1,3)

    def _integral_gauge(self, values=None):
        """Remove only physically allowed rigid motion by volume-weighted L2 fit.

        Applied to SAVED displacements only; the converged FEM state and
        constitutive strains are unchanged. Half: x,z translations + y rotation.
        Full: six Euclidean rigid motions. Weighted by physical quadrature volume.
        """
        uq=self._quadrature_displacement()
        xq=self.q_xyz
        center=np.average(xq,axis=0,weights=self.qvol)
        p=xq-center[None,:]
        full=[]
        for ax in np.eye(3):
            full.append(np.broadcast_to(ax,(len(xq),3)))
        for ax in np.eye(3):
            full.append(np.cross(np.broadcast_to(ax,(len(xq),3)),p))
        keep=(0,2,4) if self.half else (0,1,2,3,4,5)
        Phi=np.stack([full[i] for i in keep],axis=-1)  # nq,3,nmode
        W=self.qvol
        normal=np.einsum('qai,qaj,q->ij',Phi,Phi,W,optimize=True)
        rhs=np.einsum('qai,qa,q->i',Phi,uq,W,optimize=True)
        coeff=np.linalg.solve(normal,rhs)
        X=self.dof_coords-center[None,:]
        trans=np.zeros((len(X),3),dtype=float)
        full_nodes=[np.broadcast_to(ax,(len(X),3)) for ax in np.eye(3)]
        full_nodes.extend(np.cross(np.broadcast_to(ax,(len(X),3)),X) for ax in np.eye(3))
        for c,i in zip(coeff,keep):trans+=c*full_nodes[i]
        u_saved=self.u.x.array.reshape(-1,3)-trans
        residual=np.einsum('qai,qa,q->i',Phi,uq-np.einsum('qai,i->qa',Phi,coeff),W)
        return u_saved, dict(rigid_mode_coefficients=coeff.tolist(),
                             volume_weighted_residuals=residual.tolist(),
                             weighted_center_m=center.tolist())

    ## Base history output
    def _write_history_record(self, level: int, time_s: float, *, snapshot=False):
        """Persist per-level raw quadrature probes; selected full-field snapshots.

        Called only AFTER a converged global Newton increment has committed.
        HDF5 groups are written as staging groups and renamed on completion.
        A restart discards records newer than the committed checkpoint.
        """
        out,_=self._eval(tangent=False,energy=True)
        qids=self.probe_indices
        def _write(path, key, values, attrs, extras=None):
            with h5py.File(path,'a') as h:
                if 'metadata' not in h.attrs:
                    h.attrs['metadata']=json.dumps(self.metadata,sort_keys=True)
                elif json.loads(h.attrs['metadata'])!=self.metadata:
                    raise RuntimeError(f"History source mismatch: {path}")
                if key in h: return
                tmp='INCOMPLETE_'+key
                if tmp in h:del h[tmp]
                g=h.create_group(tmp)
                g.attrs['time_s']=float(time_s)
                g.attrs['level']=int(level)
                for name,array in values.items():
                    g.create_dataset(name,data=np.asarray(array),compression='lzf')
                if extras:
                    for name,array in extras.items():
                        if name not in h:
                            h.create_dataset(name,data=np.asarray(array),compression='lzf')
                h.flush()
                h.move(tmp,key)
                h.flush()
        _write(self.probepath,f'level_{level:03d}',{
            'stress_kelvin_Pa':out.stress[qids],
            'plastic_strain_kelvin':self.ep[qids],
            'kappa':self.kappa[qids],
            'temperature_K':self.T[qids]}, {},extras={
            'quadrature_xyz_m':self.q_xyz[qids],
            'nearest_landmark_xyz_m':self.probe_targets,
            'mechanical_quadrature_indices':qids})
        if snapshot or level in self.history_levels:
            _write(self.snapshotpath,f'level_{level:03d}',{
                'u_dof_m':self.u.x.array.reshape(-1,3),
                'stress_kelvin_Pa':out.stress,
                'plastic_strain_kelvin':self.ep,
                'kappa':self.kappa,
                'temperature_K':self.T}, {},extras={
                'displacement_dof_xyz_m':self.dof_coords,
                'quadrature_xyz_m':self.q_xyz,
                'quadrature_weights_m3':self.qvol})

    def _trim_history_after_resume(self):
        for file in (self.snapshotpath,self.probepath):
            if not file.exists():continue
            with h5py.File(file,'a') as h:
                if json.loads(h.attrs['metadata'])!=self.metadata:
                    raise RuntimeError(f"History metadata mismatch: {file}")
                for key in list(h.keys()):
                    if key.startswith('INCOMPLETE_'):
                        del h[key]
                    elif key.startswith('level_') and int(key[-3:])>self.level:
                        del h[key]

    ## Equilibrium assembly and linear solver
    def _rigid_columns(self, *, clamped):
        x = self.dof_coords
        p = x - np.mean(x, axis=0)[None,:]
        # Six near-null elasticity modes help GAMG even though the HALF
        # domain's exact floating rigid-body nullspace is only 3-dimensional.
        modes = [np.tile(d, (len(x),1)) for d in np.eye(3)]
        modes.extend((np.cross(np.broadcast_to(d, p.shape),p)
                      for d in np.eye(3)))
        if clamped:
            # Coarse GAMG near-nullspace only: Dirichlet rows must be zero.
            frozen = self.mask_bottom | self.mask_sym
        else:
            frozen = self.mask_sym | self.mask_gauge
        cols = []
        for mode in modes:
            q = mode.reshape(-1).copy()
            q[frozen] = 0.0
            cols.append(q)
        return _orthogonal_columns(np.stack(cols,axis=1))

    def _set_quad(self, func, index, vals, bsize):
        arr = func.x.array.reshape(-1,bsize)
        arr[index,:] = np.asarray(vals).reshape(-1,bsize)
        func.x.scatter_forward()

    def _eval(self, u=None, *, tangent=True, energy=True):
        if u is not None:
            self.u.x.array[:] = u
        self.u.x.scatter_forward()
        eps = np.asarray(self.strain_expr.eval(self.mesh, self.cells), dtype=float)
        if eps.shape != (self.ncell, self.nqp, 6):
            raise RuntimeError(f"Unexpected FEniCSx strain shape: {eps.shape}")
        out = self.j2(eps.reshape(-1,6), self.T, self.ep, self.kappa,
                      self.mat, compute_tangent=tangent, compute_energy=energy)
        self._set_quad(self.sigfun, self.qmap6, out.stress, 6)
        if tangent:
            self._set_quad(self.Cfun, self.qmap66, out.tangent, 36)
        self.trial = out
        W = float(np.dot(self.qvol, out.incremental_energy)) if energy else None
        return out, W

    def _residual(self, bcs, force_scale=0.0, *, mask=True):
        r = self.fp.assemble_vector(self.L)
        r.ghostUpdate(addv=self.PETSc.InsertMode.ADD,
                      mode=self.PETSc.ScatterMode.REVERSE)
        if force_scale:
            r.array[:] -= force_scale*self.f0
        if mask:
            self.fp.set_bc(r, bcs)  # homogeneous Dirichlet correction
        return r

    def _nullspace(self, A, release):
        modes = self.pmode_released if release else self.pmode_clamped
        vecs = []
        for i in range(modes.shape[1]):
            z = A.createVecRight()
            z.array[:] = modes[:,i]
            vecs.append(z)
        ns = self.PETSc.NullSpace().create(vectors=vecs, comm=self.PETSc.COMM_SELF)
        # The point gauges remove exact rigid modes. GAMG only needs near-null modes.
        A.setNearNullSpace(ns)
        return ns,vecs

    def _solve_ksp(self, A, b, *, release):
        """Solve K du = b and check the true residual and descent direction."""
        ns, basis = self._nullspace(A, release)
        x = None
        ksp = None
        rtrue = None
        try:
            bnorm = float(b.norm())
            if not np.isfinite(bnorm) or bnorm <= 0.0:
                raise RuntimeError(
                    f"Invalid PETSc Newton right-hand side: ||b||={bnorm:.6e}; "
                    "this must not be called after nonlinear convergence"
                )
            A.setOption(self.PETSc.Mat.Option.SPD, True)
            x = A.createVecRight()
            x.set(0.0)
            ksp = self.PETSc.KSP().create(self.PETSc.COMM_SELF)
            ksp.setType("cg")
            ksp.getPC().setType("gamg")
            ksp.setOperators(A)
            # The UNPRECONDITIONED norm is a more meaningful convergence
            # criterion than a norm which might be annihilated by the PC.
            ksp.setNormType(self.PETSc.KSP.NormType.UNPRECONDITIONED)
            ksp.setTolerances(rtol=self.ksp_rtol, atol=1e-12, max_it=1000)
            ksp.setFromOptions()
            ksp.solve(b, x)
            reason = int(ksp.getConvergedReason())
            niter = int(ksp.getIterationNumber())
            update = x.array.copy()
            # Point gauges remove the exact nullspace without projecting out
            # arbitrary portions of the physical increment.

            # Verify A*du=b independently of KSP convergence reporting.
            rtrue = b.duplicate()
            A.mult(x, rtrue)
            rtrue.scale(-1.0)
            rtrue.axpy(1.0, b)
            true_norm = float(rtrue.norm())
            rel_true = true_norm / bnorm
            step_norm = float(np.linalg.norm(update))
            b_dot_du = float(np.dot(b.array, update))
            details = {
                "reason": reason, "iterations": niter,
                "rhs_norm": bnorm, "step_norm": step_norm,
                "true_linear_residual_norm": true_norm,
                "true_linear_relative_residual": rel_true,
                "rhs_dot_step": b_dot_du,
            }
            if (reason <= 0 or not np.all(np.isfinite(update))
                    or step_norm == 0.0 or b_dot_du <= 0.0
                    or not np.isfinite(rel_true) or rel_true > 1e-6):
                raise RuntimeError(
                    "PETSc CG/GAMG returned an unusable Newton direction; "
                    "diagnostics=" + json.dumps(details)
                )
            return update, niter, details
        finally:
            if rtrue is not None: rtrue.destroy()
            if ksp is not None: ksp.destroy()
            if x is not None: x.destroy()
            ns.destroy()
            for z in basis: z.destroy()

    ## Incremental potential and Newton solver
    def _potential(self, W, force_scale):
        return W - float(force_scale * np.dot(self.f0, self.u.x.array))

    def solve_equilibrium(self, Tflat, *, force_scale=0.0, release=False,
                          label="", line_search=True):
        """Solve equilibrium using the last converged plastic history.

        The force scale is zero during loading and decreases from 1 to 0
        during clamp release. Failed iterations do not commit plastic history.
        """
        Tflat = np.asarray(Tflat,dtype=np.float64)
        if Tflat.shape != (self.ncell*self.nqp,) or np.any(~np.isfinite(Tflat)):
            raise ValueError("Temperature field does not match quadrature layout")
        if np.min(Tflat)<0:
            raise ValueError("Negative Kelvin temperature")
        u0 = self.u.x.array.copy()
        T0 = self.T.copy()
        self.T = Tflat.copy()
        bcs = self.release_bcs if release else self.clamp_bcs
        initial = None
        t0 = time.perf_counter()
        ksp_total = 0
        try:
            for iteration in range(self.max_newton+1):
                out,W = self._eval(tangent=True,energy=True)
                r = self._residual(bcs,force_scale)
                res = r.norm()
                if initial is None:
                    initial=max(res,self.newton_atol_N)
                if res <= self.newton_atol_N + self.newton_rtol*initial:
                    r.destroy()
                    # Commit plastic history only after global equilibrium converges.
                    self.ep[:] = out.plastic_strain
                    self.kappa[:] = out.kappa
                    self.hot_ever |= self.T > CUT_K
                    np.maximum(self.peak_T, self.T, out=self.peak_T)
                    assert np.all(self.kappa>=0)
                    diss = float(np.dot(self.qvol,out.plastic_dissipation))
                    record = {
                        "label":label,"newton_iterations":iteration,
                        "ksp_iterations":ksp_total,"residual_N":res,
                        "relative_residual":res/initial,
                        "max_kappa":float(np.max(self.kappa)),
                        "plastic_points":int(np.count_nonzero(out.delta_gamma>0)),
                        "dissipation_increment_J":diss,
                        "incremental_energy_J":W,
                        "min_T_K":float(Tflat.min()),"max_T_K":float(Tflat.max()),
                        "elapsed_s":time.perf_counter()-t0,
                    }
                    return record
                if iteration==self.max_newton:
                    r.destroy()
                    raise RuntimeError(f"Newton failed to converge in {self.max_newton} iterations (r={res:.3e} N)")
                A = self.fp.assemble_matrix(self.a, bcs=bcs)
                A.assemble()
                # Use the assembled -R for both the Newton solve and descent check.
                r.scale(-1.0)
                try:
                    du, nksp, linear = self._solve_ksp(A, r, release=release)
                    # Directional derivative D Pi(u)[du] = R(u) dot du.
                    # Here r is -R, so it must equal -(r dot du).
                    gdot = -float(np.dot(r.array, du))
                finally:
                    r.destroy()
                    A.destroy()
                ksp_total += nksp
                old = self.u.x.array.copy()
                if not np.isfinite(gdot) or gdot >= 0.0:
                    raise RuntimeError(
                        "Non-descent PETSc Newton direction: "
                        f"gradient_dot_du={gdot:.9e}, "
                        f"linear_diagnostics={json.dumps(linear)}"
                    )
                old_P=self._potential(W,force_scale)
                accepted=False
                alpha=1.0
                for _ in range(16 if line_search else 1):
                    trial_u=old+alpha*du
                    self.u.x.array[:]=trial_u
                    test,trial_W=self._eval(tangent=False,energy=True)
                    trial_P=self._potential(trial_W,force_scale)
                    # One-sided piecewise linear hardening creates kinks;
                    # allow a negligible floating-point energy allowance.
                    allowance=5e-13*max(1.0,abs(old_P))
                    if np.isfinite(trial_P) and trial_P <= old_P+1e-4*alpha*gdot+allowance:
                        accepted=True
                        break
                    alpha*=0.5
                if not accepted:
                    raise RuntimeError("Incremental energy line search failed")
            raise AssertionError("Unreachable Newton loop exit")
        except Exception:
            self.u.x.array[:]=u0
            self.u.x.scatter_forward()
            self.T = T0
            self.trial=None
            # self.ep,self.kappa unchanged throughout failed solve
            raise

    ## Checkpoint and restart
    def checkpoint(self):
        tmp=self.ckpath.with_suffix(".h5.tmp")
        with h5py.File(tmp,"w") as h:
            h.attrs["metadata"] = json.dumps(self.metadata,sort_keys=True)
            h.attrs["stage"] = self.stage
            h.attrs["level"] = int(self.level)
            h.attrs["release_fraction"] = float(self.release_fraction)
            h.attrs["elapsed_loading_s"] = self.elapsed_loading
            h.attrs["elapsed_release_s"] = self.elapsed_release
            h.attrs["elapsed_closing_s"] = self.elapsed_closing
            h.attrs["release_dissipation_total_J"] = self.release_dissipation_total
            for name, arr in (("u",self.u.x.array), ("ep",self.ep),
                              ("kappa",self.kappa), ("f0",self.f0),
                              ("hot_ever",self.hot_ever), ("peak_T",self.peak_T)):
                h.create_dataset(name,data=arr,compression="gzip",compression_opts=1)
            if self.clamped_state is not None:
                for key, data in self.clamped_state.items():
                    h.create_dataset("clamped_"+key,data=data,compression="gzip",compression_opts=1)
            h.flush()
        os.replace(tmp,self.ckpath)

    def resume(self):
        if not self.ckpath.is_file():
            raise FileNotFoundError(f"No checkpoint: {self.ckpath}")
        with h5py.File(self.ckpath,"r") as h:
            old = json.loads(h.attrs["metadata"])
            if old != self.metadata:
                raise RuntimeError("Checkpoint metadata/source/thermal fingerprint mismatch; refusing unsafe resume")
            self.u.x.array[:]=h["u"][:]
            self.ep[:]=h["ep"][:]
            self.kappa[:]=h["kappa"][:]
            self.f0[:]=h["f0"][:]
            self.hot_ever[:]=h["hot_ever"][:]
            self.peak_T[:]=h["peak_T"][:]
            self.stage=str(h.attrs["stage"])
            self.level=int(h.attrs["level"])
            self.release_fraction=float(h.attrs["release_fraction"])
            self.elapsed_loading=float(h.attrs.get("elapsed_loading_s",0.0))
            self.elapsed_release=float(h.attrs.get("elapsed_release_s",0.0))
            self.elapsed_closing=float(h.attrs.get("elapsed_closing_s",0.0))
            self.release_dissipation_total=float(h.attrs.get("release_dissipation_total_J",0.0))
            ck={k[8:]:h[k][:] for k in h.keys() if k.startswith("clamped_")}
            self.clamped_state=ck if ck else None
        self._trim_history_after_resume()
        print(f"RESUMED stage={self.stage} level={self.level} fraction={self.release_fraction:.4f}",flush=True)

    ## Clamp reactions and verification
    def _capture_clamped(self):
        # Capture the clamp reactions after cooling to 298 K, before release.
        self.T[:]=AMBIENT
        out,_ = self._eval(tangent=False,energy=True)
        r = self._residual(self.clamp_bcs,mask=False)
        reaction = r.array.copy()
        r.destroy()
        # Only components supported by the removed bottom clamp.
        self.f0[:]=0.0
        eligible = self.mask_bottom & ~self.mask_sym
        self.f0[eligible]=reaction[eligible]
        # Check the physical reaction force and moment using exact rigid motions.
        # The AMG basis has zeroed constrained entries and is not valid for this check.
        # Retain bottom reactions at gauge DOFs to avoid spurious forces and moments.
        #
        # The admissible half-domain rigid motions are translations in x,z
        # and rotation about y. In the full domain all six are admissible.
        # Scale moments by LX so that all test components are measured in N.
        # The test is independent of the point-gauge location and AMG basis.
        nodal_forces = self.f0.reshape(-1, 3)
        origin = np.array([LX/2., self.domain_width/2., LZ/2.])
        force_xyz = np.sum(nodal_forces, axis=0)
        moment_xyz = np.sum(np.cross(self.dof_coords-origin, nodal_forces), axis=0)
        if self.half:
            admissible_wrench_N = np.array([
                force_xyz[0], force_xyz[2], moment_xyz[1]/LX])
        else:
            admissible_wrench_N = np.concatenate((force_xyz, moment_xyz/LX))
        force_balance = float(np.linalg.norm(admissible_wrench_N))
        reaction_scale = max(1., float(np.linalg.norm(self.f0)))
        if not np.isfinite(force_balance) or force_balance > 1e-7*reaction_scale:
            raise RuntimeError(
                "Frozen clamp reaction violates physical rigid-motion balance: "
                f"admissible_wrench_N={admissible_wrench_N.tolist()}, "
                f"norm={force_balance:.9e} N, "
                f"tolerance={1e-7*reaction_scale:.9e} N")
        self.clamped_state={
            "u":self.u.x.array.copy(),"ep":self.ep.copy(),
            "kappa":self.kappa.copy(),"stress":out.stress.copy(),
            "reaction":reaction,
        }
        return {
            "reaction_norm_N":float(np.linalg.norm(self.f0)),
            "force_resultant_xyz_N":force_xyz.tolist(),
            "moment_resultant_xyz_Nm":moment_xyz.tolist(),
            "admissible_rigid_wrench_scaled_N":admissible_wrench_N.tolist(),
            "admissible_rigid_wrench_norm_N":force_balance,
            "admissible_rigid_wrench_relative":force_balance/reaction_scale,
        }

    def verify_kinematics_and_quadrature(self):
        """Independent checks against an affine 3D field and Q-value readback.

        These catch Kelvin shear factors, element-expression ordering, and
        mismatches between NumPy constitutive arrays and UFL quadrature DOFs.
        Only call before any mechanical history has been accumulated.
        """
        if np.any(self.kappa!=0) or np.any(self.ep!=0):
            raise RuntimeError("Kinematic self-test requires virgin J2 history")
        u0=self.u.x.array.copy()
        G=np.array([[1.0e-3,3.0e-4,-2.0e-4],
                    [2.0e-4,-7.0e-4,1.0e-4],
                    [3.0e-4,5.0e-4,8.0e-4]])
        self.u.x.array[:]=(self.dof_coords@G.T).reshape(-1)
        self.u.x.scatter_forward()
        eps=np.asarray(self.strain_expr.eval(self.mesh,self.cells)).reshape(-1,6)
        E=0.5*(G+G.T)
        expected=np.array([E[0,0],E[1,1],E[2,2],
                           np.sqrt(2)*E[1,2],np.sqrt(2)*E[0,2],np.sqrt(2)*E[0,1]])
        error=np.max(np.abs(eps-expected))
        self.u.x.array[:]=u0
        self.u.x.scatter_forward()
        if error>2e-11:
            raise RuntimeError(f"Failed P2 Kelvin affine patch test: {error:.3e}")
        # Check round-trip of arbitrary spatially varying quadrature data.
        ids=np.arange(self.ncell*self.nqp,dtype=float)
        data6=np.column_stack([np.sin(ids*.013+j) for j in range(6)])
        data36=np.column_stack([np.cos(ids*.017+j) for j in range(36)])
        self._set_quad(self.sigfun,self.qmap6,data6,6)
        self._set_quad(self.Cfun,self.qmap66,data36,36)
        got6=np.asarray(self.fem.Expression(self.sigfun,self.qpts).eval(
            self.mesh,self.cells)).reshape(-1,6)
        got36=np.asarray(self.fem.Expression(self.Cfun,self.qpts).eval(
            self.mesh,self.cells)).reshape(-1,36)
        if not np.allclose(got6,data6,rtol=0,atol=2e-12):
            raise RuntimeError("FEniCSx stress quadrature DOF map is incorrect")
        if not np.allclose(got36,data36,rtol=0,atol=2e-12):
            raise RuntimeError("FEniCSx tangent quadrature DOF map is incorrect")
        # Check the initial stress-free state using the J2 material update.
        out,_=self._eval(np.zeros_like(u0),tangent=True,energy=True)
        if np.max(np.abs(out.stress))>1e-5 or np.max(np.abs(out.kappa))!=0:
            raise RuntimeError("Virgin 298K model failed stress-free test")
        print("PASS: FEniCSx P2 Kelvin patch, quadrature stress/tangent ordering, zero stress",flush=True)

    ## Released-state diagnostics and output
    def _top_flatness(self):
        top=np.isclose(self.dof_coords[:,2],LZ,atol=5e-11)
        pts=self.dof_coords[top]
        uz=self.u.x.array.reshape(-1,3)[top,2]
        if len(pts)<3:
            raise RuntimeError("Insufficient top surface samples")
        # Half-domain symmetry forbids an x-axis rigid tilt (u_z ~ y).
        # Only remove the allowed z-translation and rotation about y.
        P=(np.column_stack((np.ones(len(pts)),pts[:,0])) if self.half else
           np.column_stack((np.ones(len(pts)),pts[:,0],pts[:,1])))
        fit=np.linalg.lstsq(P,uz,rcond=None)[0]
        delta=uz-P@fit
        return float(np.ptp(delta))

    @staticmethod
    def _elastic_energy_from_stress(stress, K, G):
        """Elastic strain energy density 0.5*sigma:C^-1:sigma [J/m^3]."""
        s=np.asarray(stress,dtype=float)
        tr=np.sum(s[:,:3],axis=1)
        dev=s-np.column_stack((np.repeat((tr/3)[:,None],3,axis=1),
                                np.zeros((len(s),3))))
        return (tr*tr)/(18*K)+np.sum(dev*dev,axis=1)/(4*G)

    def _release_audit(self, out):
        """Gauge-independent equilibrium, plastic flow, and optional energy audit."""
        if self.clamped_state is None:
            raise RuntimeError("Released-state audit requires recorded clamped state")
        # Count all points with net accumulated plastic flow since 298K closure.
        dk=self.kappa-self.clamped_state['kappa']
        if np.min(dk)<-1e-12:
            raise RuntimeError("Accumulated plastic history decreased during release")
        flow=dk>1e-13
        mean_kelvin=np.einsum('q,qi->i',self.qvol,out.stress)/np.sum(self.qvol)
        mean_tensor=mean_kelvin.copy()
        mean_tensor[3:]/=np.sqrt(2.)
        max_sigma=max(1.,float(np.max(np.linalg.norm(out.stress,axis=1))))
        mean_ratio=float(np.max(np.abs(mean_kelvin))/max_sigma)
        # The exact weak equilibrium implies all six components have zero mean
        # on either domain when support/gauge reactions vanish.
        if mean_ratio>1.e-5:
            raise RuntimeError(f"Released average stress is nonzero: ratio={mean_ratio:.3e}")
        r=self._residual([],0.0,mask=False)
        full_r=r.array.copy()
        r.destroy()
        gauge_r=full_r[self.mask_gauge]
        reaction_scale=max(1.,float(np.linalg.norm(self.f0)))
        gauge_ratio=float(np.linalg.norm(gauge_r)/reaction_scale)
        if gauge_ratio>1.e-5:
            raise RuntimeError(f"Release gauge pins carry appreciable reactions: {gauge_ratio:.3e}")
        result={
            'release_plastic_quadrature_points':int(np.count_nonzero(flow)),
            'release_max_delta_kappa':float(np.max(dk)),
            'release_total_plastic_dissipation_J':float(self.release_dissipation_total),
            'release_is_elastic':bool(np.count_nonzero(flow)==0),
            'mean_released_stress_kelvin_Pa':mean_kelvin.tolist(),
            'mean_released_stress_tensor_Pa':mean_tensor.tolist(),
            'max_mean_stress_to_peak_kelvin_stress_ratio':mean_ratio,
            'gauge_reaction_norm_N':float(np.linalg.norm(gauge_r)),
            'gauge_reaction_to_clamp_reaction_ratio':gauge_ratio,
            'released_post_return_yield_violation_Pa':float(
                np.max(np.maximum(out.updated_yield_function,0))),
        }
        if not np.any(flow):
            K,G=self.mat.elastic_moduli(AMBIENT)
            sigC=np.asarray(self.clamped_state['stress'])
            sigR=out.stress
            uc=self._elastic_energy_from_stress(sigC,K,G)
            ur=self._elastic_energy_from_stress(sigR,K,G)
            echange=float(np.dot(self.qvol,ur-uc))
            qrel=float(-np.dot(self.qvol,
                   self._elastic_energy_from_stress(sigR-sigC,K,G)))
            err=abs(echange-qrel)/max(1.e-12,abs(echange),abs(qrel))
            result.update(energy_change_J=echange,
                          energy_change_predicted_J=qrel,
                          elastic_release_identity_relative_error=float(err))
            if err>1.e-5:
                raise RuntimeError(f"Elastic release energy identity failed: {err:.3e}")
        return result

    def _save_final(self, summary):
        self.T[:]=AMBIENT
        out,_ = self._eval(tangent=False,energy=True)
        r=self._residual(self.release_bcs,0.0)
        rr=float(r.norm());r.destroy()
        audit=self._release_audit(out)
        saved_u,gauge=self._integral_gauge()
        hot_vol=float(np.dot(self.qvol,self.hot_ever.astype(float)))
        plastic_vol=float(np.dot(self.qvol,(self.kappa>1e-4).astype(float)))
        hot_to_plastic=hot_vol/plastic_vol if plastic_vol>0 else float("inf") if hot_vol>0 else 0.0
        summary.update({
            "cutoff_activation_volume_to_plastic_volume_ratio":hot_to_plastic,
            "cutoff_activation_quadrature_screen_flag":bool(hot_to_plastic>0.01),
            "cutoff_assessment_note":"A quadrature-only screen; a separate continuous FEM7 near-solidus audit is required",
            "released_residual_N":rr,
            "released_yield_violation_post_return_Pa":float(np.max(np.maximum(out.updated_yield_function,0))),
            "max_kappa_released":float(np.max(self.kappa)),
            "released_top_flatness_m":self._top_flatness(),
            "cutoff_activation_volume_at_mechanics_quadrature_m3":float(np.dot(self.qvol,self.hot_ever.astype(float))),
            "plastic_volume_kappa_above_1e-4_m3":float(np.dot(self.qvol,(self.kappa>1e-4).astype(float))),
            "peak_temperature_at_mechanics_quadrature_K":float(np.max(self.peak_T)),
            "n_mechanical_dofs":self.ndofs,"n_tetrahedra":self.ncell,
            "n_quadrature_points":len(self.qvol),
            "released_gauge":"volume-weighted L2 rigid-motion projection; not the point-pin solve gauge",
            "released_gauge_coefficients":gauge,
            "note":"NOT a converged reference until spatial/increment and controls pass",
        })
        summary.update(audit)
        output=self.output/"final_fields.h5"
        tmp=output.with_suffix(".h5.tmp")
        with h5py.File(tmp,"w") as h:
            h.attrs["metadata"]=json.dumps(self.metadata,sort_keys=True)
            h.attrs["kelvin_order"]="xx, yy, zz, sqrt2_yz, sqrt2_xz, sqrt2_xy"
            for name,data in (("displacement_dof_xyz_m",self.dof_coords),
                              ("displacement_released_m",saved_u),
                              ("displacement_released_raw_pin_gauge_m",self.u.x.array.reshape(-1,3)),
                              ("quadrature_xyz_m",self.q_xyz),
                              ("quadrature_weights_m3",self.qvol),
                              ("stress_released_kelvin_Pa",out.stress),
                              ("plastic_strain_released_kelvin",self.ep),
                              ("kappa_released",self.kappa),
                              ("peak_temperature_quadrature_K",self.peak_T),
                              ("ever_above_cutoff",self.hot_ever.astype(np.uint8)),
                              ("max_T_mechanical_cut_K",np.minimum(self.peak_T,CUT_K))):
                h.create_dataset(name,data=data,compression="gzip",compression_opts=1)
            if self.clamped_state:
                for key,data in self.clamped_state.items():
                    h.create_dataset("clamped_"+key,data=data,compression="gzip",compression_opts=1)
        os.replace(tmp,output)
        _save_json(self.output/"run_summary.json",summary)


## Simulation campaign
class CampaignMechanics(FenicsMechanics):
    def __init__(self, name: str, **kwargs):
        if name not in CONFIGS:
            raise ValueError(f"Unsupported run {name!r}")
        nx, ny_full, nz, half, stride = CONFIGS[name]
        output_dir = kwargs.pop("output_dir", None) or RESULTS_DIR / name
        super().__init__(nx, ny_full, nz, half=half,
                         output_dir=output_dir, **kwargs)
        self.name = name
        self.stride = stride
        self.levels = _levels(self.reader, self.times, stride)
        self.metadata["name"] = name
        self.metadata["increment_stride"] = stride
        self.metadata["loading_increment_count"] = len(self.levels) - 1
        # Store selected field snapshots independently and back up the probe history.
        self.snapshotdir = self.output / "history_snapshots"
        self.probe_backup = self.output / "probe_history_checkpoint_backup.h5"

    ## Campaign history and restart
    def _choose_probes(self):
        # Use the same physical landmarks in both half and full domains.
        # Called by the base constructor, before self.name is available.
        targets = np.asarray([
            (x, LY / 2.0 - .0002, z)
            for x in (.004, .012, .024, .036)
            for z in (LZ-.00010, LZ-.0010, .0010)
        ], dtype=float)
        q=self.q_xyz
        used=set();indices=[]
        for pt in targets:
            d2=np.sum((q-pt)**2,axis=1)
            k=min(32,len(d2))
            ids=np.argpartition(d2,k-1)[:k]
            ids=ids[np.argsort(d2[ids])]
            idx=next((int(j) for j in ids if int(j) not in used),None)
            if idx is None:
                raise RuntimeError('Not enough distinct mechanical quadrature points')
            used.add(idx);indices.append(idx)
        return np.asarray(indices,dtype=np.int64), targets

    def _write_history_record(self, level: int, time_s: float, *, snapshot=False):
        """Atomic per-snapshot HDF5, checkpoint-backed small probe stream."""
        out,_=self._eval(tangent=False,energy=True)
        key=f'level_{level:03d}'
        qids=self.probe_indices
        # Probe history is small; it is backed up atomically at every checkpoint.
        with h5py.File(self.probepath,'a') as h:
            if 'metadata' not in h.attrs:
                h.attrs['metadata']=json.dumps(self.metadata,sort_keys=True)
            elif json.loads(h.attrs['metadata']) != self.metadata:
                raise RuntimeError('Probe history metadata mismatch')
            if key not in h:
                stage='INCOMPLETE_'+key
                if stage in h:del h[stage]
                g=h.create_group(stage)
                g.attrs['time_s']=float(time_s);g.attrs['level']=int(level)
                for name,arr in (
                    ('stress_kelvin_Pa',out.stress[qids]),
                    ('plastic_strain_kelvin',self.ep[qids]),
                    ('kappa',self.kappa[qids]),
                    ('temperature_K',self.T[qids])):
                    g.create_dataset(name,data=arr)
                if 'quadrature_xyz_m' not in h:
                    h.create_dataset('quadrature_xyz_m',data=self.q_xyz[qids])
                    h.create_dataset('nearest_landmark_xyz_m',data=self.probe_targets)
                    h.create_dataset('mechanical_quadrature_indices',data=qids)
                h.flush();h.move(stage,key);h.flush()
        if not (snapshot or level in self.history_levels):
            return
        self.snapshotdir.mkdir(parents=True,exist_ok=True)
        path=self.snapshotdir/(key+'.h5')
        if path.exists():
            with h5py.File(path,'r') as h:
                if json.loads(h.attrs['metadata'])!=self.metadata or int(h.attrs['level'])!=level:
                    raise RuntimeError(f'Snapshot identity mismatch: {path}')
            return
        tmp=path.with_suffix('.h5.tmp')
        try:
            with h5py.File(tmp,'w') as h:
                h.attrs['metadata']=json.dumps(self.metadata,sort_keys=True)
                h.attrs['level']=int(level)
                h.attrs['time_s']=float(time_s)
                for name,arr in (
                    ('u_dof_m',self.u.x.array.reshape(-1,3)),
                    ('stress_kelvin_Pa',out.stress),
                    ('plastic_strain_kelvin',self.ep),
                    ('kappa',self.kappa),
                    ('temperature_K',self.T),
                    ('displacement_dof_xyz_m',self.dof_coords),
                    ('quadrature_xyz_m',self.q_xyz),
                    ('quadrature_weights_m3',self.qvol)):
                    h.create_dataset(name,data=arr,compression='lzf')
                h.flush()
            os.replace(tmp,path)
        finally:
            if tmp.exists():tmp.unlink()

    def checkpoint(self):
        # Back up the probe history before committing the mechanical checkpoint.
        if self.probepath.exists():
            tmp=self.probe_backup.with_suffix('.h5.tmp')
            try:
                # Close/reopen to ensure the HDF5 stream is clean before copy.
                with h5py.File(self.probepath,'r') as h:
                    if json.loads(h.attrs['metadata'])!=self.metadata:
                        raise RuntimeError('Probe-history source mismatch')
                    if f'level_{self.level:03d}' not in h:
                        raise RuntimeError('Probe history does not contain checkpoint level')
                shutil.copy2(self.probepath,tmp)
                with h5py.File(tmp,'r') as h:
                    if f'level_{self.level:03d}' not in h:
                        raise RuntimeError('Probe backup incomplete')
                os.replace(tmp,self.probe_backup)
            finally:
                if tmp.exists():tmp.unlink()
        super().checkpoint()

    def _trim_history_after_resume(self):
        # A previous process could have crashed while extending the appendable probe HDF5. If so, restore the last checkpoint-aligned copy.
        try:
            with h5py.File(self.probepath,'r') as h:
                if json.loads(h.attrs['metadata'])!=self.metadata:
                    raise RuntimeError('Probe history source mismatch')
                if f'level_{self.level:03d}' not in h:
                    raise RuntimeError('Missing checkpoint-level probe data')
        except (OSError,KeyError,ValueError,RuntimeError):
            if not self.probe_backup.is_file():
                raise RuntimeError('Probe history corrupt and backup unavailable')
            shutil.copy2(self.probe_backup,self.probepath)
        with h5py.File(self.probepath,'a') as h:
            for key in list(h.keys()):
                if key.startswith('INCOMPLETE_'):
                    del h[key]
                elif key.startswith('level_') and int(key[6:])>self.level:
                    del h[key]
        if self.snapshotdir.exists():
            for path in self.snapshotdir.glob('level_*.h5'):
                if int(path.stem[6:])>self.level:
                    path.unlink()
            for path in self.snapshotdir.glob('*.tmp'):
                path.unlink()

    ## Final-state audit and output
    def _release_audit_checklist(self, out):
        """Report individual release checks without changing the solution."""
        report={}
        if self.clamped_state is None:
            return {'clamped_state_present':False}
        report['clamped_state_present']=True
        dk=self.kappa-self.clamped_state['kappa']
        report['plastic_history_monotone']=bool(np.all(dk>=-1e-12))
        report['minimum_delta_kappa']=float(np.min(dk))
        w=self.qvol
        mean=np.einsum('q,qi->i',w,out.stress)/np.sum(w)
        scale=max(1.,float(np.max(np.linalg.norm(out.stress,axis=1))))
        ratio=float(np.max(np.abs(mean))/scale)
        report['mean_stress_pass']=bool(ratio<=1e-5)
        report['mean_stress_ratio']=ratio
        residual=self._residual([],0.0,mask=False)
        try:
            gauge_reaction=residual.array[self.mask_gauge].copy()
        finally:
            residual.destroy()
        reaction_scale=max(1.,float(np.linalg.norm(self.f0)))
        gauge_ratio=float(np.linalg.norm(gauge_reaction)/reaction_scale)
        report['gauge_reactions_pass']=bool(gauge_ratio<=1e-5)
        report['gauge_reaction_ratio']=gauge_ratio
        report['release_flow_points']=int(np.count_nonzero(dk>1e-13))
        report['elastic_energy_identity_pass']=None  # N/A if plastic release
        if report['release_flow_points']==0 and report['plastic_history_monotone']:
            K,G=self.mat.elastic_moduli(AMBIENT)
            sc=self.clamped_state['stress'];sr=out.stress
            ec=float(np.dot(w,self._elastic_energy_from_stress(sc,K,G)))
            er=float(np.dot(w,self._elastic_energy_from_stress(sr,K,G)))
            predicted=-float(np.dot(w,self._elastic_energy_from_stress(sr-sc,K,G)))
            error=abs((er-ec)-predicted)/max(1e-12,abs(er-ec),abs(predicted))
            report['elastic_energy_identity_pass']=bool(error<=1e-5)
            report['elastic_energy_identity_relative_error']=float(error)
        return report

    def _save_final(self, summary):
        """Save final fields for diagnosis even if a release audit fails."""
        original=self._release_audit
        failures=[]
        def guarded(out):
            # Never let audit diagnostics prevent saving the field arrays.
            try:
                checks=self._release_audit_checklist(out)
            except Exception as exc:
                failures.append(f'audit checklist error: {type(exc).__name__}: {exc}')
                checks={'audit_checklist_error':str(exc)}
            try:
                details=original(out)
            except Exception as exc:
                failures.append(f'{type(exc).__name__}: {exc}')
                details={}
            details['release_audit_passed']=not failures
            details['release_audit_checks']=checks
            if failures:
                details['release_audit_error']='; '.join(failures)
            return details
        self._release_audit=guarded
        try:
            super()._save_final(summary)
        finally:
            self._release_audit=original
        if failures:
            raise RuntimeError('Final fields SAVED but released-state audit FAILED: '+failures[0])


    ## Thermomechanical loading and clamp release
    def full_cycle(self, *, resume: bool = False, checkpoint_every: int = 10,
                   release_stages: int = 20, max_increments: int | None = None,
                   max_level: int | None = None):
        if resume:
            self.resume()  # checks *all* metadata, code/data hashes, and thermal fingerprint
            if self.stage == "loading" and self.level not in self.levels:
                raise RuntimeError("Checkpoint level not in prescribed I1/I2/I4 schedule")
        else:
            if self.ckpath.exists():
                raise RuntimeError("Checkpoint already exists; use --resume, never overwrite")
            self.verify_kinematics_and_quadrature()
            _save_json(self.output / "manifest.json", self.metadata)
            self._write_history_record(0,float(self.times[0]),snapshot=True)
            self.checkpoint()

        # Advance through the prescribed thermal history with the bottom clamped.
        if self.stage == "loading":
            t0 = time.perf_counter()
            n_this_call = 0
            for lev in self.levels[1:]:
                lev = int(lev)
                if lev <= self.level:
                    continue
                if max_increments is not None and n_this_call >= max_increments:
                    break
                if max_level is not None and lev > max_level:
                    break
                qT = self.reader.at_points(self.mapping, lev)
                event = self.solve_equilibrium(qT, label=f"FEM7_I{self.stride}_{lev}")
                self.level = lev
                n_this_call += 1
                event.update({"stage": "loading", "level": lev,
                              "time_s": float(self.times[lev]),
                              "increment_stride": self.stride})
                _append_event(self.eventspath, event)
                self._write_history_record(lev,float(self.times[lev]))
                print(f"{self.name} [{n_this_call:3d} this launch, level {lev:3d}/380] "
                      f"t={self.times[lev]:.4f}s Newton={event['newton_iterations']} "
                      f"KSP={event['ksp_iterations']} "
                      f"kappa={event['max_kappa']:.5e} "
                      f"relres={event['relative_residual']:.2e} "
                      f"solve={event['elapsed_s']:.1f}s", flush=True)
                if n_this_call % checkpoint_every == 0:
                    self.elapsed_loading += time.perf_counter() - t0
                    self.checkpoint()
                    t0 = time.perf_counter()

            self.elapsed_loading += time.perf_counter() - t0
            self.checkpoint()
            if self.level < 380:
                print(f"PARTIAL {self.name}: stage=loading level={self.level}; "
                      "resume with --resume", flush=True)
                return
            self.stage = "closing"
            self.checkpoint()

        # Close at uniform ambient temperature before removing the clamp.
        if self.stage == "closing":
            event = self.solve_equilibrium(
                np.full(len(self.qvol), AMBIENT), label="clamped_298K_close")
            self.elapsed_closing += event["elapsed_s"]
            _append_event(self.eventspath, {"stage": "closing", **event})
            print(f"{self.name} clamped closure:", event, flush=True)
            print(f"{self.name} clamp reaction:", self._capture_clamped(), flush=True)
            self.stage = "releasing"
            self.release_fraction = 1.0
            self.checkpoint()

        # Reduce the captured clamp reactions to zero, with J2 plasticity active.
        if self.stage == "releasing":
            t0 = time.perf_counter()
            fractions = np.linspace(1.0, 0.0, release_stages + 1)
            todo = [float(v) for v in fractions[1:]
                    if v < self.release_fraction - 1e-12]
            for frac in todo:
                event = self.solve_equilibrium(
                    np.full(len(self.qvol), AMBIENT),
                    force_scale=frac, release=True,
                    label=f"release_{frac:.6f}")
                self.release_fraction = frac
                self.release_dissipation_total += event["dissipation_increment_J"]
                event.update({"stage": "releasing", "fraction": frac})
                _append_event(self.eventspath, event)
                # Release is a separate load path; keep thermal snapshots unchanged.
                print(f"{self.name} release fraction={frac:.4f} "
                      f"Newton={event['newton_iterations']} "
                      f"KSP={event['ksp_iterations']} "
                      f"kappa={event['max_kappa']:.5e}", flush=True)
                self.elapsed_release += time.perf_counter() - t0
                self.checkpoint()
                t0 = time.perf_counter()
            if self.release_fraction > 1e-12:
                raise RuntimeError("Release failed to reach zero clamp reactions")
            self.stage = "done"
            self.checkpoint()

        if self.stage == "done":
            summary = {
                "name": self.name,
                "loading_increment_count": len(self.levels) - 1,
                "closing_temperature_K": AMBIENT,
                "declamping": "proportional bottom reaction release with active J2",
                "released_bottom_constraints": True,
                "rigid_modes_remaining": 0,
                "rigid_modes_removed_by_point_gauges": 3 if self.half else 6,
                "loading_elapsed_s": self.elapsed_loading,
                "closing_elapsed_s": self.elapsed_closing,
                "release_elapsed_s": self.elapsed_release,
                "solver_elapsed_s_excluding_setup": (
                    self.elapsed_loading + self.elapsed_closing + self.elapsed_release),
            }
            self._save_final(summary)
            print(json.dumps(summary, indent=2), flush=True)
            print(f"FINAL OUTPUT: {self.output}", flush=True)

## Command-line interface
def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--list", action="store_true")
    modes.add_argument("--run", choices=sorted(CONFIGS))
    modes.add_argument("--inspect", action="store_true")
    parser.add_argument("--thermal-dir",default=None)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--output",default=None)
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--max-increments", type=int, default=None,
                        help="Maximum loading increments in this launch")
    limits.add_argument("--max-level", type=int, default=None,
                        help="Stop at or before this absolute thermal level (0-380)")
    parser.add_argument("--checkpoint-every",type=int,default=10)
    parser.add_argument("--release-stages",type=int,default=20)
    parser.add_argument("--newton-rtol",type=float,default=1e-8)
    parser.add_argument("--newton-atol-N",type=float,default=1e-7)
    parser.add_argument("--ksp-rtol",type=float,default=1e-9)
    parser.add_argument('--override-fine-gates', action='store_true',
                        help='Explicitly bypass symmetry and mixed locking screens; NOT for routine production')
    args = parser.parse_args()
    if args.list:
        for name,(nx,ny_full,nz,half,stride) in CONFIGS.items():
            print(f"{name:<18} elements~{nx*(ny_full//2 if half else ny_full)*nz*6:8d} "
                  f"half={half} I{stride} increments={380//stride}")
        print("BLOCKED: P2P1_80_I1 is a mixed formulation and is not implemented.")
        return
    if args.inspect:
        import dolfinx
        from thermal_transfer import FEMTemperatureReader
        print("DOLFINx",dolfinx.__version__,flush=True)
        print(json.dumps(FEMTemperatureReader(args.thermal_dir).inspect(),indent=2),flush=True)
        return
    if args.resume and not args.run:
        parser.error("--resume is only supported for checkpointed production runs")
    if args.checkpoint_every<1 or args.release_stages<1:
        parser.error("--checkpoint-every and --release-stages must be >=1")
    if args.max_increments is not None and args.max_increments<1:
        parser.error("--max-increments must be >=1")
    if args.max_level is not None and not 0 <= args.max_level <= 380:
        parser.error("--max-level must be between 0 and 380")
    if args.run.startswith('P2_160_'):
        if args.override_fine_gates:
            print('WARNING: EXPLICIT FINE-MESH GATE OVERRIDE. Do not certify reference.',flush=True)
        else:
            required=((RESULTS_DIR/'symmetry_screen.json','screening_passed'),
                      (RESULTS_DIR/'locking_screen.json','locking_screen_passed'))
            for path,key in required:
                if not path.exists():
                    raise RuntimeError(f'Fine mesh BLOCKED: missing {path.name} ({key}). '
                                       'The mixed P2/P1 control has not passed.')
                report=json.loads(path.read_text())
                if report.get(key) is not True:
                    raise RuntimeError(f'Fine mesh BLOCKED: {path.name} lacks {key}=true')
            lock=json.loads((RESULTS_DIR/'locking_screen.json').read_text())
            if lock.get('screened_case')!='P2P1_80_I1' or lock.get('comparison_case')!='P2_80_I1':
                raise RuntimeError('Fine mesh BLOCKED: locking report is not a verified P2P1/P2_80 comparison')
            for needed in ('final_fields.h5','run_summary.json'):
                if not (RESULTS_DIR/'P2P1_80_I1'/needed).exists():
                    raise RuntimeError(f'Fine mesh BLOCKED: missing genuine mixed control {needed}')
            print('PASS: fine-mesh gating reports and mixed control outputs exist',flush=True)
    model = CampaignMechanics(
        args.run, thermal_dir=args.thermal_dir,output_dir=args.output,
        newton_rtol=args.newton_rtol,newton_atol_N=args.newton_atol_N,
        ksp_rtol=args.ksp_rtol)
    # full_cycle verifies a fresh model before its first increment.
    model.full_cycle(resume=args.resume,
                     checkpoint_every=args.checkpoint_every,
                     release_stages=args.release_stages,
                     max_increments=args.max_increments, max_level=args.max_level)

if __name__ == "__main__":
    try:
        cli()
    except Exception as error:
        print("ERROR:",error,file=sys.stderr,flush=True)
        traceback.print_exc()
        sys.exit(1)