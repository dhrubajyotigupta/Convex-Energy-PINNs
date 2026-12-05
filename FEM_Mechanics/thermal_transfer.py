"""Temperature transfer from thermal FEM to mechanical FEM.
Reads the thermal mesh and transient nodal temperatures from XDMF/HDF5
files. Temperatures at mechanical quadrature points are evaluated using
P1 barycentric interpolation within the thermal tetrahedra.
Node indices and interpolation weights are cached for reuse across
mechanical loading increments. The thermal source is accessed in read-only mode.
Coordinates are in m, temperatures in K, and time in s.
"""

from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET
import h5py
import numpy as np

try:
    from scipy.sparse import csr_matrix
except ImportError as exc:
    raise ImportError("scipy is required for the FEM7 temperature transfer") from exc

## Default paths and constants
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_THERMAL_DIR = PROJECT_ROOT / "_local_runs" / "thermal_fem" / "FEM7"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "_local_runs" / "mechanical_fem" / "transfer_cache"
T_CUT_K = 1673.15  # Temperature cutoff for auditing only (K)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(parent: ET.Element, name: str):
    return [x for x in parent if _local(x.tag) == name]


def _first_child(parent: ET.Element, name: str):
    for x in parent:
        if _local(x.tag) == name:
            return x
    return None


def _has_child(parent: ET.Element, name: str) -> bool:
    return _first_child(parent, name) is not None


def _safe_name(s: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", str(s))
    if not name:
        raise ValueError("mesh_tag and domain must be nonempty")
    return name


def _digest_points(points: np.ndarray) -> str:
    pts = np.ascontiguousarray(points, dtype=np.float64)
    h = hashlib.sha256()
    h.update(repr(pts.shape).encode())
    h.update(pts.tobytes())
    return h.hexdigest()


def _hdf_location(text: str, xdmf_dir: Path) -> tuple[Path, str]:
    # Split at the h5:/ separator rather than the first ':' (Windows drives).
    raw = " ".join((text or "").strip().split())
    match = re.match(r"(?is)^(.*?\.h(?:5|df5))\s*:\s*(/?.+)$", raw)
    if not match:
        raise ValueError(f"Unsupported XDMF HDF reference: {text!r}")
    h5_name, dataset = match.group(1), match.group(2)
    file_path = Path(h5_name)
    if not file_path.is_absolute():
        file_path = xdmf_dir / file_path
    file_path = file_path.resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"HDF5 file from XDMF not found: {file_path}")
    return file_path, "/" + dataset.lstrip("/")


def _data_item(item: ET.Element, xdmf_dir: Path) -> np.ndarray:
    """Read one XDMF DataItem; file access is exclusively read-only."""
    if _local(item.tag) != "DataItem":
        raise ValueError("Expected an XDMF DataItem")
    kind = (item.get("ItemType") or item.get("Type") or "").lower()
    kids = _children(item, "DataItem")
    if kind == "hyperslab":
        if len(kids) != 2:
            raise ValueError("HyperSlab needs the selector and data source DataItems")
        spec = np.asarray(_data_item(kids[0], xdmf_dir), dtype=np.int64)
        if spec.ndim != 2 or spec.shape[0] != 3:
            raise ValueError("Unsupported HyperSlab selector: expected shape (3, rank)")
        src = kids[1]
        if (src.get("Format") or "").upper() == "HDF" and not _children(src, "DataItem"):
            p, key = _hdf_location(src.text, xdmf_dir)
            with h5py.File(p, "r") as f:
                ds = f[key]
                if spec.shape[1] != ds.ndim:
                    raise ValueError("HyperSlab selector rank disagrees with HDF dataset")
                slices = tuple(slice(int(a), int(a + b * c), int(b))
                               for a, b, c in zip(spec[0], spec[1], spec[2]))
                out = np.asarray(ds[slices])
        else:
            whole = _data_item(src, xdmf_dir)
            if spec.shape[1] != whole.ndim:
                raise ValueError("HyperSlab selector rank disagrees with source")
            slices = tuple(slice(int(a), int(a + b * c), int(b))
                           for a, b, c in zip(spec[0], spec[1], spec[2]))
            out = np.asarray(whole[slices])
        return out
    fmt = (item.get("Format") or "XML").upper()
    if fmt == "HDF":
        p, key = _hdf_location(item.text, xdmf_dir)
        with h5py.File(p, "r") as f:
            return np.asarray(f[key][...])
    if fmt == "XML":
        dtype = np.int64 if (item.get("NumberType") or "").lower() in ("int", "uint") else np.float64
        out = np.fromstring(item.text or "", sep=" ", dtype=dtype)
        shape_text = item.get("Dimensions")
        if shape_text:
            shape = tuple(map(int, shape_text.split()))
            if np.prod(shape) != out.size:
                raise ValueError("XML DataItem dimensions do not match data")
            return out.reshape(shape)
        return out
    raise ValueError(f"Unsupported XDMF DataItem Format={fmt!r}")


def _read_csv_times(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(line for line in f if line.strip() and not line.lstrip().startswith("#")))
    if not rows:
        return None
    candidate = [k for k in rows[0] if k and (
        k.strip().lower() in ("time", "t", "time_s", "time_sec", "time_seconds", "physical_time")
        or "time_s" in k.strip().lower()
    )]
    if not candidate:
        return None
    vals = np.array([float(r[candidate[0]]) for r in rows], dtype=np.float64)
    if not np.all(np.isfinite(vals)) or np.any(np.diff(vals) <= 0):
        raise ValueError(f"Non-increasing or invalid time data in {path}")
    return vals


@dataclass(frozen=True)
class TemperatureTransfer:
    """Node ids/weights for one fixed collection of mechanical quadrature points."""
    node_ids: np.ndarray    # (n_points, 4), thermal P1 nodes
    weights: np.ndarray     # (n_points, 4), barycentric interpolation weights
    points_digest: str
    mesh_tag: str
    domain: str
    degree: int

    def __post_init__(self):
        if self.node_ids.ndim != 2 or self.node_ids.shape[1] != 4:
            raise ValueError("node_ids must have shape (N,4)")
        if self.weights.shape != self.node_ids.shape:
            raise ValueError("weights and node_ids must have equal shapes")
        if not np.all(np.isfinite(self.weights)):
            raise ValueError("Nonfinite interpolation weights")
        if np.max(np.abs(self.weights.sum(axis=1) - 1.0), initial=0.0) > 5e-10:
            raise ValueError("Weights do not sum to one")

    @property
    def size(self) -> int:
        return self.node_ids.shape[0]

    def apply(self, nodal_temperature_K: np.ndarray) -> np.ndarray:
        data = np.asarray(nodal_temperature_K, dtype=np.float64)
        if data.ndim != 1 or len(data) <= int(self.node_ids.max()):
            raise ValueError("Nodal temperature vector incompatible with transfer")
        out = np.empty(self.size, dtype=np.float64)
        for first in range(0, self.size, 200_000):
            last = min(first + 200_000, self.size)
            out[first:last] = np.einsum(
                "ij,ij->i", data[self.node_ids[first:last]], self.weights[first:last],
                optimize=True,
            )
        return out

    def csr(self, n_source_nodes: int) -> csr_matrix:
        """Optional sparse interpolation matrix P; no dense matrix is built."""
        if n_source_nodes <= int(self.node_ids.max()):
            raise ValueError("Too few source nodes")
        return csr_matrix((self.weights.reshape(-1),
                           self.node_ids.reshape(-1),
                           np.arange(0, 4 * (self.size + 1), 4, dtype=np.int64)),
                          shape=(self.size, n_source_nodes))


class FEMTemperatureReader:
    """Read fixed mesh and nodal temperature frames described by the XDMF file."""

    def __init__(self, thermal_dir: str | Path | None = None,
                 attribute: str | None = None, *, validate_geometry: bool = True):
        self.thermal_dir = (Path(thermal_dir) if thermal_dir else DEFAULT_THERMAL_DIR).resolve()
        self.xdmf_path = self.thermal_dir / "temperature_history.xdmf"
        if not self.xdmf_path.is_file():
            raise FileNotFoundError(
                f"Missing {self.xdmf_path}. Provide --thermal-dir; the FEM7 output "
                "was not supplied in this environment."
            )
        root = ET.parse(self.xdmf_path).getroot()
        grids = [g for g in root.iter() if _local(g.tag) == "Grid"]
        if not grids:
            raise ValueError("XDMF has no Grids")
        top = next((_first_child(g, "Topology") for g in grids if _has_child(g, "Topology")), None)
        geo = next((_first_child(g, "Geometry") for g in grids if _has_child(g, "Geometry")), None)
        if top is None or geo is None:
            raise ValueError("Could not find mesh Topology and Geometry in XDMF")
        top_kind = (top.get("TopologyType") or top.get("Type") or "").lower()
        if top_kind not in ("tetrahedron", "tetra", "tetra_4"):
            raise ValueError(f"Expected P1 tetrahedral thermal mesh, found {top_kind!r}")
        top_item, geo_item = _first_child(top, "DataItem"), _first_child(geo, "DataItem")
        if top_item is None or geo_item is None:
            raise ValueError("Topology/Geometry must each contain a DataItem")
        self.cells = np.asarray(_data_item(top_item, self.thermal_dir), dtype=np.int64)
        self.coordinates = np.asarray(_data_item(geo_item, self.thermal_dir), dtype=np.float64)
        if self.cells.ndim != 2 or self.cells.shape[1] != 4:
            raise ValueError(f"Expected tetrahedral (N,4) cells, found {self.cells.shape}")
        if self.coordinates.ndim != 2 or self.coordinates.shape[1] != 3:
            raise ValueError(f"Expected XYZ coordinates (N,3), found {self.coordinates.shape}")
        if len(self.cells) == 0 or len(self.coordinates) == 0:
            raise ValueError("Empty source mesh")
        if self.cells.min() < 0 or self.cells.max() >= len(self.coordinates):
            raise ValueError("Invalid mesh connectivity indices")
        if not np.all(np.isfinite(self.coordinates)):
            raise ValueError("Nonfinite source coordinates")
        if validate_geometry:
            lengths = np.ptp(self.coordinates, axis=0)
            expected = np.array([0.04, 0.008, 0.004])
            if not np.allclose(lengths, expected, rtol=2e-6, atol=5e-10):
                raise ValueError(
                    f"Source mesh spans {lengths} in coordinate units, expected "
                    f"{expected} meters for our 40x8x4 mm substrate. "
                    "Check source units and axis order; no silent conversion is applied."
                )
        frames: list[tuple[float, ET.Element, str]] = []
        for g in grids:
            tm = _first_child(g, "Time")
            if tm is None or tm.get("Value") is None:
                continue
            attrs = _children(g, "Attribute")
            possible = []
            for attr in attrs:
                center = (attr.get("Center") or "Node").lower()
                if center != "node":
                    continue
                if _first_child(attr, "DataItem") is None:
                    continue
                possible.append(attr)
            if attribute is not None:
                matches = [a for a in possible if a.get("Name") == attribute]
            else:
                matches = [a for a in possible if "temp" in (a.get("Name") or "").lower()]
                if not matches and len(possible) == 1:
                    matches = possible
            if len(matches) != 1:
                raise ValueError(
                    f"At time {tm.get('Value')}, found {len(matches)} matching node "
                    f"temperature attributes. Available: {[a.get('Name') for a in possible]}. "
                    "Specify attribute='...' explicitly if needed."
                )
            attr = matches[0]
            frames.append((float(tm.get("Value")), _first_child(attr, "DataItem"),
                           attr.get("Name") or ""))
        if not frames:
            raise ValueError(
                "No time-stamped node-temperature attributes in XDMF. "
                "A source-format-specific adapter is needed; do not guess HDF5 datasets."
            )
        frames.sort(key=lambda t: t[0])
        self.times_s = np.array([frame[0] for frame in frames], dtype=np.float64)
        if not np.all(np.isfinite(self.times_s)) or np.any(np.diff(self.times_s) <= 0):
            raise ValueError("XDMF time values must strictly increase")
        self._frame_items = [frame[1] for frame in frames]
        self.attribute_name = frames[0][2]
        csv_times = _read_csv_times(self.thermal_dir / "time_levels.csv")
        if csv_times is not None:
            if len(csv_times) != len(self.times_s):
                raise ValueError(
                    f"CSV times ({len(csv_times)}) != XDMF times ({len(self.times_s)}). "
                    "Check that all snapshots belong to the same thermal run."
                )
            if not np.allclose(csv_times, self.times_s, atol=1e-8, rtol=1e-10):
                maxdiff = np.max(np.abs(csv_times-self.times_s))
                raise ValueError(f"CSV and XDMF time mismatch (max {maxdiff:.6g} s)")
        self._source_signature = self._fingerprint(root)

    @property
    def n_nodes(self) -> int:
        return self.coordinates.shape[0]

    @property
    def n_tets(self) -> int:
        return self.cells.shape[0]

    def _fingerprint(self, root: ET.Element) -> str:
        h = hashlib.sha256()
        h.update(self.xdmf_path.read_bytes())
        h.update(repr(self.coordinates.shape).encode())
        h.update(repr(self.cells.shape).encode())
        # Track HDF changes without reading a multi-GB temperature history.
        for p in sorted(self.thermal_dir.glob("*.h5")):
            stat = p.stat()
            h.update(f"{p.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        return h.hexdigest()

    def inspect(self) -> dict:
        first = self.read_snapshot(0)
        last = self.read_snapshot(len(self.times_s)-1)
        return {
            "thermal_directory": str(self.thermal_dir),
            "xdmf": str(self.xdmf_path),
            "attribute": self.attribute_name,
            "nodes": self.n_nodes,
            "tetrahedra": self.n_tets,
            "spatial_bounds_m": [self.coordinates.min(axis=0).tolist(),
                                 self.coordinates.max(axis=0).tolist()],
            "number_of_snapshots": len(self.times_s),
            "first_time_s": float(self.times_s[0]),
            "last_time_s": float(self.times_s[-1]),
            "first_snapshot_range_K": [float(first.min()), float(first.max())],
            "last_snapshot_range_K": [float(last.min()), float(last.max())],
            "temperature_source_fingerprint": self._source_signature,
        }

    def read_snapshot(self, level: int) -> np.ndarray:
        """Return nodal temperature at level (zero-based), as float64 kelvin."""
        if level < 0 or level >= len(self.times_s):
            raise IndexError(f"level {level} outside [0, {len(self.times_s)-1}]")
        raw = np.asarray(_data_item(self._frame_items[level], self.thermal_dir))
        if raw.ndim == 2 and raw.shape == (self.n_nodes, 1):
            raw = raw[:, 0]
        elif raw.ndim > 1 and raw.size == self.n_nodes:
            raw = raw.reshape(-1)
        if raw.ndim != 1 or raw.shape[0] != self.n_nodes:
            raise ValueError(
                f"Temperature at t={self.times_s[level]} has shape {raw.shape}, "
                f"but mesh has {self.n_nodes} vertices. "
                "Field may be cell-centered or higher-order; stop instead of "
                "silently transferring it."
            )
        t = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(t)) or np.any(t <= 0.0):
            raise ValueError("Temperature must be finite and positive in Kelvin")
        return t

    def select_levels(self, every: int, *, mandatory_times_s=(0.0, 3.0, 12.0)) -> np.ndarray:
        """Return I1/I2/I4 indices with required time landmarks included."""
        if every not in (1, 2, 4):
            raise ValueError("every must be 1, 2, or 4 (I1/I2/I4)")
        ids = set(range(0, len(self.times_s), every))
        ids.add(len(self.times_s)-1)
        for t in mandatory_times_s:
            idx = int(np.argmin(np.abs(self.times_s - t)))
            if abs(self.times_s[idx] - t) > 1e-8:
                raise ValueError(f"Required time {t} s not present in FEM7 history")
            ids.add(idx)
        return np.array(sorted(ids), dtype=np.int32)

    def _build_lookup(self):
        """Logical hexahedron -> exactly six global tetrahedra.

        Thermal source is the structured 6-tets-per-hex mesh of FEM7. This
        deliberately rejects a different mesh rather than locating incorrectly.
        """
        coords = self.coordinates
        axes = tuple(np.unique(np.round(coords[:, i], 12)) for i in range(3))
        nx, ny, nz = (len(a)-1 for a in axes)
        if (nx+1)*(ny+1)*(nz+1) != self.n_nodes:
            raise ValueError(
                "Thermal mesh is not a complete rectilinear 3D vertex lattice. "
                "A general unstructured-tetra locator would be required."
            )
        ijk = np.empty((self.n_nodes, 3), dtype=np.int32)
        for dim, axis in enumerate(axes):
            inds = np.searchsorted(axis, np.round(coords[:, dim], 12))
            if np.any(inds == len(axis)) or np.max(np.abs(axis[inds] - coords[:, dim])) > 1e-9:
                raise ValueError("Source coordinates are inconsistent with the axis lattice")
            ijk[:, dim] = inds
        nhex = nx*ny*nz
        cell_of_tet = np.empty(self.n_tets, dtype=np.int32)
        for start in range(0, self.n_tets, 200_000):
            end = min(start+200_000, self.n_tets)
            local = ijk[self.cells[start:end]]
            lo, hi = local.min(axis=1), local.max(axis=1)
            if np.any(hi-lo != 1):
                raise ValueError("Expected each thermal tetra to occupy a single hex cell")
            cell_of_tet[start:end] = (lo[:,0]*ny + lo[:,1])*nz + lo[:,2]
        counts = np.bincount(cell_of_tet, minlength=nhex)
        if len(counts) != nhex or np.any(counts != 6):
            raise ValueError(
                "Expected exactly SIX tetrahedra per rectilinear source cell; "
                f"cell count distribution: {dict(zip(*np.unique(counts, return_counts=True)))}"
            )
        order = np.argsort(cell_of_tet, kind="stable").reshape(nhex,6)
        return axes, ijk, np.asarray(order, dtype=np.int32)

    def _locate(self, points: np.ndarray, *, tolerance=3e-10, batch_size=20_000):
        axes, node_ijk, tets_by_cell = self._build_lookup()
        nx, ny, nz = (len(a)-1 for a in axes)
        points = np.asarray(points, dtype=np.float64)
        ids = np.empty((len(points),4), dtype=np.int32)
        weights = np.empty((len(points),4), dtype=np.float64)
        for start in range(0, len(points), batch_size):
            end = min(start + batch_size, len(points))
            p = points[start:end]
            low = np.array([a[0] for a in axes])
            high = np.array([a[-1] for a in axes])
            if np.any(p < low[None,:]-tolerance) or np.any(p > high[None,:]+tolerance):
                raise ValueError(f"Mechanical point outside thermal domain near index {start}")
            cell_indices=[]
            normalized=[]
            for k, a in enumerate(axes):
                ix = np.clip(np.searchsorted(a, p[:,k], side="right")-1, 0, len(a)-2)
                cell_indices.append(ix.astype(np.int32))
                normalized.append((p[:,k]-a[ix])/(a[ix+1]-a[ix]))
            q = np.stack(normalized, axis=1)
            ix, iy, iz = cell_indices
            cell_id = (ix*ny + iy)*nz + iz
            cand_tets = self.cells[tets_by_cell[cell_id]]     # (batch,6,4)
            cell_base = np.stack(cell_indices, axis=1)[:,None,None,:]
            verts = (node_ijk[cand_tets] - cell_base).astype(np.float64)
            v0=verts[:,:,0,:]
            a=verts[:,:,1,:]-v0
            b=verts[:,:,2,:]-v0
            c=verts[:,:,3,:]-v0
            bc=np.cross(b,c); ca=np.cross(c,a); ab=np.cross(a,b)
            det=np.einsum("nki,nki->nk",a,bc)
            if np.any(np.abs(det)<0.5):
                raise ValueError("Degenerate source tetrahedron")
            r=q[:,None,:]-v0
            w1=np.einsum("nki,nki->nk",r,bc)/det
            w2=np.einsum("nki,nki->nk",r,ca)/det
            w3=np.einsum("nki,nki->nk",r,ab)/det
            w0=1.0-w1-w2-w3
            w=np.stack((w0,w1,w2,w3),axis=2)
            inside=np.all(w>=-tolerance,axis=2)&np.all(w<=1+tolerance,axis=2)
            valid=np.any(inside,axis=1)
            if not np.all(valid):
                j=int(np.flatnonzero(~valid)[0]); raise ValueError(
                    f"No containing tetra for mechanical point {start+j}: {p[j].tolist()}"
                )
            sel=np.argmax(inside,axis=1)
            rr=np.arange(len(p))
            chosen=w[rr,sel,:]
            # Clamp machine-epsilon overshoots on shared faces only.
            chosen=np.clip(chosen,0.0,1.0)
            chosen=chosen/chosen.sum(axis=1)[:,None]
            ids[start:end]=cand_tets[rr,sel,:]
            weights[start:end]=chosen
        return ids, weights

    def build_transfer(self, points_m: np.ndarray, *, mesh_tag: str,
                       domain: str, degree: int, cache_dir: str | Path | None=None,
                       use_cache: bool=True) -> TemperatureTransfer:
        """Build/reuse interpolation from FEM7 P1 nodes to mechanical points.

        points_m are in meters, with shape (N,3), in EXACT FEM quadrature order.
        The cache is rejected when those coordinates, quadrature, source, or
        mesh/domain identifiers differ. No cache is written to FEM_Thermal.
        """
        pts = np.asarray(points_m, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts)==0:
            raise ValueError("points_m must have nonempty shape (N,3)")
        if not np.all(np.isfinite(pts)):
            raise ValueError("points_m contains NaN/inf")
        if degree < 1:
            raise ValueError("degree must be positive")
        mesh_tag, domain = _safe_name(mesh_tag), _safe_name(domain)
        digest = _digest_points(pts)
        cache_root = (Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR).resolve()
        # Never permit a transfer cache to be placed inside the thermal source.
        # The FEM7 history must remain entirely read-only, even by mistake.
        if cache_root == self.thermal_dir or cache_root.is_relative_to(self.thermal_dir):
            raise ValueError("Refusing to create temperature-transfer cache inside FEM7 thermal source")
        cache_file = cache_root / f"transfer_{mesh_tag}_{domain}_q{degree}.npz"
        manifest = {
            "points_digest":digest,
            "source_signature":self._source_signature,
            "mesh_tag":mesh_tag,"domain":domain,"degree":int(degree),
            "size":len(pts),"source_nodes":self.n_nodes,"source_tets":self.n_tets,
        }
        if use_cache and cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as z:
                old = json.loads(str(z["manifest"].item()))
                if old == manifest:
                    mapping=TemperatureTransfer(z["node_ids"].copy(),
                                                z["weights"].copy(), digest,
                                                mesh_tag, domain, degree)
                    return mapping
        node_ids, weights = self._locate(pts)
        mapping=TemperatureTransfer(node_ids,weights,digest,mesh_tag,domain,degree)
        if use_cache:
            cache_root.mkdir(parents=True,exist_ok=True)
            # Atomic rename, no partial cache masquerading as completed mapping.
            with tempfile.NamedTemporaryFile(dir=cache_root, suffix=".npz", delete=False) as f:
                tmp=Path(f.name)
                np.savez(f,node_ids=node_ids,weights=weights,
                         manifest=np.array(json.dumps(manifest)))
            tmp.replace(cache_file)
        return mapping

    def at_points(self, mapping: TemperatureTransfer, level: int) -> np.ndarray:
        return mapping.apply(self.read_snapshot(level))

    def audit_at_points(self, mapping: TemperatureTransfer,
                        *, levels: np.ndarray | None=None, cutoff_K: float=T_CUT_K) -> dict:
        """Streaming temperature audit at actual mechanics quadrature points.

        Returns boolean ever_above array and Tmax per point. Geometric
        hot-volume estimation needs quadrature weights / volume and belongs to
        the FEM driver; this does NOT claim to resolve a thin near-melt layer.
        """
        if levels is None:
            levels = np.arange(len(self.times_s))
        vmax = np.full(mapping.size,-np.inf,dtype=np.float64)
        hot = np.zeros(mapping.size,dtype=bool)
        max_per_step=[]
        n_hot_per_step=[]
        for lev in levels:
            x=self.at_points(mapping,int(lev))
            np.maximum(vmax,x,out=vmax)
            hot |= x>cutoff_K
            max_per_step.append(float(np.max(x)))
            n_hot_per_step.append(int(np.count_nonzero(x>cutoff_K)))
        return {"tmax_K":vmax,"ever_above":hot,
                "peak_per_level_K":np.asarray(max_per_step),
                "hot_points_per_level":np.asarray(n_hot_per_step)}

    def verify_probes(self, csv_path: str | Path, *, atol_K:float=1e-4):
        """Optional external temperature probes, independent of source node order.

        CSV columns: time_s,x_m,y_m,z_m,temperature_K (SI units); exact saved
        snapshot times. Use independent logged FEM7 values, not values generated
        by this reader, to test the entire read-back and node-order chain.
        """
        with Path(csv_path).open(newline="", encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        required=("time_s","x_m","y_m","z_m","temperature_K")
        if not rows or any(x not in rows[0] for x in required):
            raise ValueError(f"Probe CSV must contain columns {required}")
        pts=np.array([[float(r[c]) for c in ("x_m","y_m","z_m")] for r in rows])
        T_ref=np.array([float(r["temperature_K"]) for r in rows])
        ts=np.array([float(r["time_s"]) for r in rows])
        m=self.build_transfer(pts,mesh_tag="probe_validation",domain="full",
                              degree=1,use_cache=False)
        predicted=np.empty(len(rows))
        for t in np.unique(ts):
            level=int(np.argmin(abs(self.times_s-t)))
            if abs(self.times_s[level]-t)>1e-8:
                raise ValueError(f"Probe time {t} not present in FEM7 snapshots")
            idx=np.where(ts==t)[0]
            all_q=self.at_points(m,level)
            predicted[idx]=all_q[idx]
        errors=predicted-T_ref
        max_abs=float(np.max(np.abs(errors)))
        if max_abs>atol_K:
            raise AssertionError(
                f"Probe mismatch: max |T_read-T_logged|={max_abs:.9g} K, "
                f"allowed {atol_K:.9g} K; inspect source ordering/units/time."
            )
        return {"n_probes":len(rows),"max_abs_error_K":max_abs}


def _write_synthetic_fixture(root: Path):
    """Minimal 2x1x1 source lattice; random vertex IDs and 6 tets per hex."""
    path=root/"FEM7"
    path.mkdir(parents=True)
    axes=[np.linspace(0,0.04,3),np.linspace(0,0.008,2),np.linspace(0,0.004,2)]
    xyz=np.array(np.meshgrid(*axes,indexing="ij")).reshape(3,-1).T
    rng=np.random.default_rng(9)
    perm=rng.permutation(len(xyz))
    inv=np.empty(len(xyz),dtype=int); inv[perm]=np.arange(len(xyz))
    cells=[]
    idx=lambda i,j,k:(i*2+j)*2+k
    # Six-tet diagonal decomposition of each rectilinear hexahedron.
    corners=[(0,0,0),(1,0,0),(1,1,0),(0,1,0),
             (0,0,1),(1,0,1),(1,1,1),(0,1,1)]
    template=[(0,1,2,6),(0,2,3,6),(0,3,7,6),
              (0,7,4,6),(0,4,5,6),(0,5,1,6)]
    for i in range(2):
        verts=[idx(i+dx,dy,dz) for dx,dy,dz in corners]
        for tet in template:
            cells.append([inv[verts[v]] for v in tet])
    rng.shuffle(cells)
    xyz=xyz[perm]
    cells=np.asarray(cells,dtype=np.int32)
    times=np.arange(0.0,12.5,0.5)
    with h5py.File(path/"temperature_history.h5","w") as f:
        f.create_dataset("/Mesh/Geometry",data=xyz)
        f.create_dataset("/Mesh/Topology",data=cells)
        for i,t in enumerate(times):
            f.create_dataset(f"/Function/temperature/{i}",data=(298+10*t+100*xyz[:,0]+150*xyz[:,1]-50*xyz[:,2]).reshape(-1,1))
    def di(n,shape):return f'<DataItem Dimensions="{shape}" NumberType="Float" Precision="8" Format="HDF">temperature_history.h5:{n}</DataItem>'
    lines=['<?xml version="1.0"?>','<Xdmf Version="3.0"><Domain>',
           '<Grid Name="mesh" GridType="Uniform">',
           f'<Topology TopologyType="Tetrahedron" NumberOfElements="{len(cells)}">',
           f'<DataItem Dimensions="{len(cells)} 4" NumberType="Int" Format="HDF">temperature_history.h5:/Mesh/Topology</DataItem></Topology>',
           f'<Geometry GeometryType="XYZ">{di("/Mesh/Geometry",f"{len(xyz)} 3")}</Geometry>',
           '</Grid>','<Grid Name="TimeSeries" GridType="Collection" CollectionType="Temporal">']
    for i,t in enumerate(times):
        lines+=['<Grid GridType="Uniform" Name="temperature">',f'<Time Value="{t}"/>',
                '<Attribute Name="temperature" AttributeType="Scalar" Center="Node">',
                di(f"/Function/temperature/{i}",f"{len(xyz)} 1"),
                '</Attribute></Grid>']
    lines+=['</Grid></Domain></Xdmf>']
    (path/"temperature_history.xdmf").write_text("\n".join(lines))
    with (path/"time_levels.csv").open("w",newline="") as f:
        wr=csv.writer(f);wr.writerow(["level","time_s"])
        wr.writerows(enumerate(times))
    return path


def self_test():
    """Actual executable integration tests; synthetic fixture is NOT FEM7."""
    with tempfile.TemporaryDirectory(prefix="thermal_transfer_selftest_") as tmp:
        source_path=_write_synthetic_fixture(Path(tmp))
        r=FEMTemperatureReader(source_path)
        assert r.n_nodes==12 and r.n_tets==12
        hand_points=np.array([[0.003,0.001,0.002], [0.021,0.003,0.0006],
                      [0.039,0.007,0.0039], [0.02,0.0,0.004],
                      [0.0,0.0,0.0], [0.04,0.008,0.004]])
        pts=np.vstack((hand_points, np.random.default_rng(77).uniform(
            low=[0.0,0.0,0.0], high=[0.04,0.008,0.004], size=(500,3))))
        cache_dir=Path(tmp)/"mechanics_cache"
        m=r.build_transfer(pts, mesh_tag="P2_80",domain="half",degree=2,cache_dir=cache_dir)
        assert m.size==len(pts)
        for i in (0,6,24):
            val=r.at_points(m,i)
            expected=298+10*r.times_s[i]+100*pts[:,0]+150*pts[:,1]-50*pts[:,2]
            np.testing.assert_allclose(val,expected,rtol=0,atol=1e-11)
            np.testing.assert_allclose(m.csr(r.n_nodes)@r.read_snapshot(i),expected,atol=1e-11)
        cached=r.build_transfer(pts,mesh_tag="P2_80",domain="half",degree=2,cache_dir=cache_dir)
        np.testing.assert_array_equal(cached.node_ids,m.node_ids)
        np.testing.assert_array_equal(cached.weights,m.weights)
        m3=r.build_transfer(pts,mesh_tag="P2_80",domain="half",degree=3,cache_dir=cache_dir)
        assert m3.size==m.size
        assert len(list(cache_dir.glob("*.npz")))==2
        try:
            r.build_transfer(pts,mesh_tag="forbidden",domain="half",degree=2,
                             cache_dir=source_path, use_cache=True)
            raise AssertionError("Read-only source protection did not activate")
        except ValueError as exc:
            assert "thermal source" in str(exc)
        changed=pts.copy();changed[0,0]+=1e-5
        new=r.build_transfer(changed,mesh_tag="P2_80",domain="half",degree=2,cache_dir=cache_dir)
        assert new.points_digest!=m.points_digest
        assert len(r.select_levels(1))==len(r.times_s)
        assert r.times_s[r.select_levels(4)][-1]==12.0
        assert 3.0 in r.times_s[r.select_levels(4)]
        # Verify read-only access by comparing source metadata and no writes in thermal dir.
        assert set(p.name for p in source_path.iterdir())=={
            "temperature_history.h5","temperature_history.xdmf","time_levels.csv"
        }
        test_probes=Path(tmp)/"probes.csv"
        with test_probes.open("w",newline="") as f:
            wr=csv.writer(f);wr.writerow(["time_s","x_m","y_m","z_m","temperature_K"])
            for t in (0.,3.,12.):
                for p in pts:
                    wr.writerow([t,*p,298+10*t+100*p[0]+150*p[1]-50*p[2]])
        result=r.verify_probes(test_probes,atol_K=1e-10)
        assert result["max_abs_error_K"]<1e-10
        report=r.inspect()
        assert report["number_of_snapshots"]==25
        print("PASS: XDMF/HDF5 source read-only, unordered nodes/tets, SI units")
        print("PASS: P1 temperature interpolation and independent analytic affine field")
        print("PASS: 0/3/12 s levels, I1/I2/I4 indexing, independent probe comparison")
        print("PASS: sparse transfer, cache reuse, point-change and quadrature separation")
        print("ALL SYNTHETIC TEMPERATURE-TRANSFER CHECKS PASSED")


def main():
    ap=argparse.ArgumentParser(description="Read and validate FEM7 temperature data (read-only)")
    ap.add_argument("--self-test",action="store_true",help="Run synthetic integration tests")
    ap.add_argument("--inspect",action="store_true",help="Inspect actual FEM7 XDMF/HDF5 files")
    ap.add_argument("--thermal-dir",type=Path,default=None,help="Existing FEM7 directory")
    ap.add_argument("--attribute",default=None,help="Exact XDMF temperature attribute name")
    ap.add_argument("--probe-csv",type=Path,default=None,
                    help="Optional independent probe CSV: time_s,x_m,y_m,z_m,temperature_K")
    args=ap.parse_args()
    if args.self_test:
        self_test()
    if args.inspect or args.probe_csv:
        r=FEMTemperatureReader(args.thermal_dir,attribute=args.attribute)
        print(json.dumps(r.inspect(),indent=2))
        for inc in (1,2,4):
            selected=r.select_levels(inc)
            print(f"I{inc}: {len(selected)-1} load increments, "
                  f"{len(selected)} temperature snapshots, "
                  f"first={r.times_s[selected[0]]:g} s, "
                  f"last={r.times_s[selected[-1]]:g} s")
        if args.probe_csv:
            print("Independent probe check:",r.verify_probes(args.probe_csv))
    if not (args.self_test or args.inspect or args.probe_csv):
        ap.print_help()

if __name__=="__main__":
    main()