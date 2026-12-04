"""
Utilities for reading and processing thermal FEM results.

Temperature fields are read from XDMF/HDF5 files in mesh vertex order.
Only NumPy and h5py are required; no FEniCSx installation is needed.
"""
from __future__ import annotations
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
import h5py
import numpy as np

## 1. FEM configurations and data directories
RUN_DIRS = {
    "FEM1": "FEM1_M1_T1",
    "FEM2": "FEM2_M1_T2",
    "FEM3": "FEM3_M1_T3",
    "FEM4": "FEM5_M2_T1",
    "FEM5": "FEM6_M2_T2",
    "FEM6": "FEM7_M2_T3",
    "FEM7": "FEM8_M3_T2",
    "FEM2_Q8": "FEM4_M1_T2_Q8",
}

CATEGORIES = ("interior", "top", "bottom", "sides")
AMBIENT_K = 298.0

## 2. Reading FEM mesh and temperature fields
# Resolve HDF5 dataset references from the XDMF file.
def _hdfref(element, directory):
    if element is None:
        return None
    for item in element.iter("DataItem"):
        if item.get("Format", "").upper() == "HDF" and item.text:
            f, sep, dataset = item.text.strip().rpartition(":")
            if not sep or not dataset.startswith("/"):
                continue
            fp = Path(f)
            return ((fp if fp.is_absolute() else directory / fp).resolve(), dataset)
    return None


@dataclass(frozen=True)
class TimeField:
    time: float
    filename: Path
    dataset: str


class FEMRun:
    """Read mesh geometry, connectivity and temperature history."""
    def __init__(self, key: str, root: Path):
        self.key = key
        # Support both manuscript directory names and original simulation directories.
        self.folder = Path(root) / key
        if not self.folder.is_dir():
            self.folder = Path(root) / RUN_DIRS[key]
        self.metadata = json.loads((self.folder / 'run_metadata.json').read_text())
        if self.metadata.get('status') != 'completed':
            raise RuntimeError(f'{key} metadata status is not completed')
        xdmf = self.folder / 'temperature_history.xdmf'
        geo = cells = None
        fields = []
        for grid in ET.parse(xdmf).getroot().iter('Grid'):
            if geo is None:
                geo = _hdfref(grid.find('Geometry'), xdmf.parent)
            if cells is None:
                cells = _hdfref(grid.find('Topology'), xdmf.parent)
            time = grid.find('Time')
            if time is None or 'Value' not in time.attrib:
                continue
            attrs = [a for a in grid.findall('Attribute')
                     if a.get('Center', 'Node') == 'Node']
            if not attrs:
                continue
            att = next((a for a in attrs if a.get('Name') == 'Temperature'), attrs[0])
            ref = _hdfref(att, xdmf.parent)
            if ref:
                fields.append(TimeField(float(time.get('Value')), *ref))
        if geo is None or cells is None or not fields:
            raise RuntimeError(f'Failed to read XDMF references in {xdmf}')
        self.geomref, self.cellref = geo, cells
        self.fields = sorted(fields, key=lambda f: f.time)
        self.times = np.array([f.time for f in self.fields])
        if self.times[0] != 0 or not np.all(np.diff(self.times) > 0):
            raise RuntimeError(f'{key}: invalid time sequence')
        self.handles = {}
        self.xyz = np.asarray(self._h5(geo[0])[geo[1]], float)
        self.dims = np.asarray(self.metadata['mesh_divisions'], dtype=int)
        self.extents = np.asarray(self.metadata['geometry_m'], dtype=float)
        if self.xyz.shape != (int(np.prod(self.dims + 1)), 3):
            raise RuntimeError(f'{key}: vertex count/shape inconsistent with mesh')
        self.keys = self.vertex_keys(self.xyz)
        self.sorted_order = np.argsort(self.keys)
        self.sorted_keys = self.keys[self.sorted_order]
        if np.any(np.diff(self.sorted_keys) == 0):
            raise RuntimeError(f'{key}: duplicate mesh vertex grid indices')
        if len(self.fields) != int(self.metadata['completed_steps']) + 1:
            raise RuntimeError(f'{key}: saved field count is inconsistent')

    def _h5(self, path):
        if path not in self.handles:
            self.handles[path] = h5py.File(path, 'r')
        return self.handles[path]

    def vertex_keys(self, xyz):
        # Convert physical coordinates to structured grid indices.
        ijk = np.rint(np.asarray(xyz) * (self.dims / self.extents)).astype(np.int64)
        if np.any(ijk < 0) or np.any(ijk > self.dims):
            raise RuntimeError(f'{self.key}: vertices outside expected box')
        if np.max(np.abs(ijk * self.extents / self.dims - xyz)) > 3e-10:
            raise RuntimeError(f'{self.key}: grid positions are not structured nodes')
        return (ijk[:, 0] * (self.dims[1]+1) + ijk[:, 1]) * (self.dims[2]+1) + ijk[:, 2]

    def indices_for_coordinates(self, coordinates):
        """Find mesh vertex indices for given physical coordinates."""
        query = self.vertex_keys(np.asarray(coordinates, float))
        pos = np.searchsorted(self.sorted_keys, query)
        if np.any(pos == len(self.sorted_keys)):
            raise RuntimeError(f'{self.key}: some query positions are not mesh vertices')
        if np.any(self.sorted_keys[pos] != query):
            raise RuntimeError(f'{self.key}: query positions absent from mesh')
        out = self.sorted_order[pos]
        if np.max(np.abs(self.xyz[out]-coordinates)) > 3e-10:
            raise RuntimeError(f'{self.key}: query position mismatch')
        return out

    def map_to(self, finer: 'FEMRun'):
        """Map the current mesh vertices to a finer nested mesh."""
        if not np.allclose(self.extents, finer.extents, rtol=0, atol=1e-12):
            raise RuntimeError('Mismatched rectangular domains')
        if np.any(finer.dims % self.dims != 0):
            raise RuntimeError(f'{self.key} is not nested in {finer.key}')
        return finer.indices_for_coordinates(self.xyz)

    def time_index(self, t):
        """Find the saved time level corresponding to t."""
        j = np.searchsorted(self.times, t)
        for idx in (j, j-1):
            if 0 <= idx < len(self.times) and abs(self.times[idx] - t) < 2e-8:
                return idx
        raise ValueError(f'{self.key}: no saved field at time {t:g} s')

    def read(self, t):
        """Read the nodal temperature field at time t."""
        f = self.fields[self.time_index(t)]
        v = np.asarray(self._h5(f.filename)[f.dataset], dtype=float).reshape(-1)
        if len(v) != len(self.xyz) or not np.all(np.isfinite(v)):
            raise RuntimeError(f'{self.key}: invalid HDF5 field at {t:g}s')
        return v

    def connectivity(self):
        """Read tetrahedral connectivity."""
        c = np.asarray(self._h5(self.cellref[0])[self.cellref[1]], dtype=np.int32)
        if c.ndim != 2 or c.shape[1] != 4 or np.min(c)<0 or np.max(c)>=len(self.xyz):
            raise RuntimeError(f'{self.key}: invalid tetrahedral connectivity')
        return c

    def close(self):
        for f in self.handles.values():
            f.close()
        self.handles.clear()

## 3. Spatial interpolation
def locate_point_barycentric(run, point_m, connectivity=None):
    """Locate the containing tetrahedron and compute P1 interpolation weights."""
    p=np.asarray(point_m,dtype=float)
    if p.shape!=(3,) or np.any(p< -1e-12) or np.any(p>run.extents+1e-12):
        raise ValueError(f'{run.key}: coordinate outside rectangular domain')
    step=run.extents/run.dims
    cube=np.clip(np.floor(np.maximum(p,0.)/step).astype(int),0,run.dims-1)
    corners=np.array([cube+np.array([i,j,k]) for i in (0,1) for j in (0,1) for k in (0,1)])
    ids=run.indices_for_coordinates(corners*step)
    cells=run.connectivity() if connectivity is None else connectivity
    # Find candidate tetrahedra within the containing mesh cell.
    candidate=cells[np.isin(cells[:,0],ids)]
    candidate=candidate[np.isin(candidate,ids).all(axis=1)]
    for c in candidate:
        X=run.xyz[c]
        A=np.stack((X[1]-X[0], X[2]-X[0], X[3]-X[0]),axis=1)
        if abs(np.linalg.det(A))<1e-23: continue
        lam=np.linalg.solve(A,p-X[0])
        weights=np.array([1-lam.sum(),*lam])
        if np.min(weights)>=-2e-9 and np.max(weights)<=1+2e-9:
            return c,np.clip(weights,0,1)/np.sum(np.clip(weights,0,1))
    raise RuntimeError(f'{run.key}: could not locate query {p}; verify saved tetrahedral mesh')

## 4. Spatial integration
def uniform_tets(run):
    """Read tetrahedral connectivity and check uniform element volumes."""
    tets = run.connectivity()
    idx = np.linspace(0, len(tets)-1, min(1000,len(tets)), dtype=int)
    a = run.xyz[tets[idx]]
    volumes = abs(np.linalg.det(np.stack((a[:,1]-a[:,0],a[:,2]-a[:,0],a[:,3]-a[:,0]),axis=-1)))/6
    vol = float(np.prod(run.extents)/len(tets))
    if not np.allclose(volumes, vol, rtol=2e-6, atol=1e-21):
        raise RuntimeError(f'{run.key}: tetrahedron volumes are not uniform; need weighted mass integral')
    return tets, vol


def mass_inner(a, b, tets, cell_volume):
    """Exact integral of the product of two P1 fields over the mesh."""
    # Element integral: V/20 * (sum(a_i)*sum(b_i) + sum(a_i*b_i)).
    a4, b4 = a[tets], b[tets]
    val = np.sum(a4, axis=1) * np.sum(b4, axis=1) + np.einsum('ij,ij->i', a4, b4)
    return float(np.sum(val, dtype=np.float64) * cell_volume / 20.)


def norm2(a, tets, vol):
    """Squared spatial L2 norm of a P1 field."""
    return max(mass_inner(a,a,tets,vol),0.)

## 5. Temporal integration
def time_weights(times):
    """Trapezoidal integration weights for nonuniform time steps."""
    t = np.asarray(times,float)
    if len(t) < 2:
        return np.ones(len(t))
    dt = np.diff(t)
    w = np.empty(len(t),float)
    w[0],w[-1] = dt[0]/2,dt[-1]/2
    w[1:-1] = (dt[:-1]+dt[1:])/2
    return w

## 6. Richardson error estimation
def signed_order(d1, d2, r=2., safety=1.25):
    """Estimate the observed convergence order and fine-grid error."""
    if d1*d2<=0 or abs(d1)<1e-12 or abs(d2)<1e-12:
        return dict(monotone=False,observed_order=np.nan,extrapolated=np.nan,
                    fine_error_est=np.nan,fine_GCI_K=np.nan)
    # Observed convergence order: p = log(|d1/d2|)/log(r).
    p = math.log(abs(d1/d2),r)
    if not np.isfinite(p) or p<=0.0:
        return dict(monotone=True,observed_order=p,extrapolated=np.nan,
                    fine_error_est=np.nan,fine_GCI_K=np.nan)
    # Estimated fine-grid error: |d2|/(r^p - 1).
    frac = r**p-1
    e = abs(d2)/frac
    return dict(monotone=True,observed_order=p,
                extrapolated=np.nan, fine_error_est=e, fine_GCI_K=safety*e)
