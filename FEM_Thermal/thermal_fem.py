"""
Thermal FEM model for laser-based metal additive manufacturing.

Transient heat conduction in a 40 x 8 x 4 mm SS316L substrate with temperature-dependent k(T) and cp(T).
This model considers sensible heat only, without material deposition or latent heat.

P1 tetrahedral elements are used with backward Euler time integration.
The nonlinear equations are solved using Newton iterations with GMRES and Hypre preconditioning.

Three mesh resolutions are considered:
M1: (80, 20, 12)
M2: (160, 40, 24)
M3: (320, 80, 48)

The time steps for heating, early, intermediate and late cooling are:
T1: (0.025, 0.025, 0.1, 0.2) s
T2: (0.0125, 0.0125, 0.05, 0.1) s
T3: (0.00625, 0.00625, 0.025, 0.05) s

FEM1: M1, T1
FEM2: M1, T2
FEM3: M1, T3
FEM4: M2, T1
FEM5: M2, T2
FEM6: M2, T3
FEM7: M3, T2 (reference solution)

Quadrature degree 4 is used for FEM1-FEM7. FEM2_Q8 uses the same configuration as FEM2 with quadrature degree 8.

The temperature field is saved at each time level for the subsequent mechanical analysis.

USAGE:

List available arguments:
    python thermal_fem.py --help

Run a small test:
    python thermal_fem.py --smoke --no-plots

Run FEM1:
    python thermal_fem.py --nx 80 --ny 20 --nz 12 \
        --dt 0.025 --dt-cool-early 0.025 --dt-cool-mid 0.1 --dt-cool 0.2 \
        --laser-off-time 3.0 --cool-early-duration 0.5 --cool-mid-end 5.0 \
        --t-end 12 --cool-stop-excess-K 0 --quad-degree 4 --no-plots --out FEM1

Check an existing simulation:
    python thermal_fem.py --check FEM1
"""

import argparse
import csv
import json
import math
import os
import platform
import hashlib
import sys
import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mpi4py import MPI
from petsc4py import PETSc
import ufl
from dolfinx import mesh, fem, io
from dolfinx.fem import assemble_scalar
from dolfinx.nls.petsc import NewtonSolver
from dolfinx.fem.petsc import (
    assemble_vector, assemble_matrix, apply_lifting, set_bc
)

# Verify the integrity of saved FEM outputs.
def _audit_csv_rows(path):
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _audit_xdmf_h5_ref(element, parent):
    if element is None:
        raise ValueError("Missing expected XDMF element")
    for item in element.iter("DataItem"):
        if item.attrib.get("Format", "").upper() == "HDF" and item.text:
            ref = item.text.strip()
            filename, sep, dset = ref.rpartition(":")
            if not sep or not dset.startswith("/"):
                raise ValueError(f"Invalid XDMF HDF5 reference: {ref!r}")
            fpath = Path(filename)
            return (fpath if fpath.is_absolute() else parent / fpath).resolve(), dset
    raise ValueError("No HDF5 reference found in XDMF element")


def _audit_xdmf_fields(xdmf_path):
    tree = ET.parse(xdmf_path)
    grids = list(tree.getroot().iter("Grid"))
    geo = top = None
    fields = []
    for grid in grids:
        if geo is None:
            try:
                geo = _audit_xdmf_h5_ref(grid.find("Geometry"), xdmf_path.parent)
            except ValueError:
                pass
        if top is None:
            try:
                top = _audit_xdmf_h5_ref(grid.find("Topology"), xdmf_path.parent)
            except ValueError:
                pass
        stamp = grid.find("Time")
        if stamp is None or "Value" not in stamp.attrib:
            continue
        attrs = [a for a in grid.findall("Attribute")
                 if a.attrib.get("Center", "Node") == "Node"]
        if not attrs:
            continue
        attr = next((a for a in attrs if a.attrib.get("Name") == "Temperature"), attrs[0])
        try:
            field = _audit_xdmf_h5_ref(attr, xdmf_path.parent)
        except ValueError:
            continue
        fields.append((float(stamp.attrib["Value"]), field))
    if geo is None or top is None or not fields:
        raise ValueError("XDMF lacks mesh geometry, tetrahedral topology or time-indexed fields")
    fields.sort(key=lambda x: x[0])
    return geo, top, fields


def audit_saved_output(directory):
    """Read-only verification of outputs; no DOLFINx solve or query file needed.

    Checks one field per time level plus first/final actual HDF5 values,
    the time index, the complete probe CSV row counts, and laser shutoff.
    May be run after solving, or via `python THIS_SCRIPT.py --check DIR`.
    """
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("Integrated audit requires h5py in the fenicsx environment") from exc

    out = Path(directory).expanduser().resolve()
    meta = json.loads((out / "run_metadata.json").read_text())
    diag = _audit_csv_rows(out / "diagnostics.csv")
    levels = _audit_csv_rows(out / "time_levels.csv")
    if meta.get("status") != "completed":
        raise AssertionError(f"FEM run is not completed: {meta.get('status')}")
    n = int(meta["completed_steps"])
    if not diag or len(diag) != n or len(levels) != n + 1:
        raise AssertionError("Step-count mismatch: metadata, diagnostics and time index")
    step_ids = np.array([int(r["step"]) for r in diag])
    if not np.array_equal(step_ids, np.arange(1, n + 1)):
        raise AssertionError("Diagnostics step IDs are missing or out of order")
    times = np.array([float(r["time_s"]) for r in levels])
    if not np.isclose(times[0], 0.0, atol=1e-12, rtol=0) or not np.all(np.diff(times) > 0):
        raise AssertionError("Time index missing t=0 or not strictly increasing")
    np.testing.assert_allclose(
        [float(r["time_s"]) for r in diag], times[1:], atol=1e-10, rtol=0,
        err_msg="Diagnostics and saved time levels differ")
    if not np.isclose(times[-1], float(meta["actual_t_end_s"]), atol=1e-9, rtol=0):
        raise AssertionError("Final recorded time differs from metadata")

    off_time = float(meta["laser_off_time_s"])
    for r in diag:
        t, power = float(r["time_s"]), float(r["laser_FEM_W"])
        on = int(r["laser_on"])
        if t > off_time + 1e-9:
            if abs(power) >= 1e-9 or on != 0:
                raise AssertionError(f"Nonzero laser power after shutoff at t={t:g}s")
        elif on != 1 or power <= 0:
            raise AssertionError(f"Missing laser power during heating at t={t:g}s")
        for key in ("liquid_indicator_mm3", "fraction_T_above_primary_table_1573K"):
            if key not in r or not np.isfinite(float(r[key])):
                raise AssertionError(f"Invalid or absent diagnostic {key} at t={t:g}s")

    with (out / "probe_locations.csv").open(newline="") as fh:
        catalog = list(csv.DictReader(fh))
    points = {r["point_id"]: r for r in catalog}
    if not catalog or len(points) != len(catalog):
        raise AssertionError("Empty or duplicate probe location catalog")
    counts = meta["probe_category_counts"]
    if sum(int(v) for v in counts.values()) != len(catalog):
        raise AssertionError("Probe category counts disagree with the location catalog")
    for category, expected_points in counts.items():
        expected_points = int(expected_points)
        path = out / f"probes_{category}.csv"
        num_rows = 0
        final_ids = set()
        with path.open(newline="") as fh:
            for r in csv.DictReader(fh):
                num_rows += 1
                pid = r["point_id"]
                if pid not in points or points[pid]["category"] != category:
                    raise AssertionError(f"Unknown/wrong-category probe {pid}")
                if int(r["step"]) == n:
                    final_ids.add(pid)
        expected_rows = (n + 1) * expected_points
        if num_rows != expected_rows or len(final_ids) != expected_points:
            raise AssertionError(f"{category}: {num_rows} rows vs expected {expected_rows}, "
                                 f"final probes {len(final_ids)} vs {expected_points}")
        print(f"[AUDIT PASS] {category}: {expected_points:,} probes x {n+1:,} "
              f"time levels = {num_rows:,} records", flush=True)

    geom, topology, fields = _audit_xdmf_fields(out / "temperature_history.xdmf")
    if len(fields) != n + 1:
        raise AssertionError(f"XDMF contains {len(fields)} fields; expected {n+1}")
    np.testing.assert_allclose([r[0] for r in fields], times, atol=1e-10, rtol=0,
                               err_msg="XDMF and CSV timestamps differ")

    # Opening each HDF5 file once avoids repeatedly indexing large arrays.
    h5files = set([geom[0], topology[0]] + [ref[0] for _, ref in fields])
    for path in h5files:
        if not path.exists():
            raise FileNotFoundError(f"XDMF references missing HDF5 file: {path}")

    with h5py.File(geom[0], "r") as h5:
        xyz = h5[geom[1]]
        nverts = int(xyz.shape[0])
        if len(xyz.shape) != 2 or xyz.shape[1] != 3:
            raise AssertionError("Expected Nx3 mesh coordinates in HDF5")
    with h5py.File(topology[0], "r") as h5:
        cells = h5[topology[1]]
        if len(cells.shape) != 2 or cells.shape[1] != 4:
            raise AssertionError("Expected 4-vertex tetrahedral connectivity")
        if int(cells.shape[0]) != int(meta["tetrahedra"]):
            raise AssertionError("Tetrahedral connectivity count differs from metadata")
    if nverts != int(meta["nodes"]):
        raise AssertionError("Mesh-vertex count differs from metadata")

    # Verify all datasets exist with the correct size; only load two values arrays.
    by_h5 = {}
    for i, (_, (h5path, dset)) in enumerate(fields):
        by_h5.setdefault(h5path, []).append((i, dset))
    endpoints = {}
    for h5path, entries in by_h5.items():
        with h5py.File(h5path, "r") as h5:
            for idx, dset in entries:
                values = h5[dset]
                if int(np.prod(values.shape)) != nverts:
                    raise AssertionError(f"Unexpected field size at time index {idx}: {values.shape}")
                if idx in (0, n):
                    endpoints[idx] = np.asarray(values, dtype=np.float64).reshape(-1)
    start, end = endpoints[0], endpoints[n]
    np.testing.assert_allclose(start, float(meta["T_reference_K"]), atol=2e-10, rtol=0)
    last = diag[-1]
    np.testing.assert_allclose(float(end.max()), float(last["T_max_K"]), atol=1e-6, rtol=0)
    np.testing.assert_allclose(float(end.min()), float(last["T_min_K"]), atol=1e-6, rtol=0)
    print(f"[AUDIT PASS] XDMF/HDF5: {nverts:,} vertices, {len(fields):,} fields, "
          f"final Tmin={end.min():.6f}K Tmax={end.max():.6f}K", flush=True)
    print(f"[AUDIT PASS] Laser off after {off_time:g}s; "
          f"max liquid indicator={float(meta['max_liquid_indicator_mm3']):.9g} mm3; "
          f"wall time={float(meta['elapsed_wall_s']):.2f}s", flush=True)
    print("[AUDIT] All output checks passed.", flush=True)

## 1. Geometry, process parameters and material properties (SI units)
LX, LY, LZ = 40e-3, 8e-3, 4e-3  # Substrate dimensions [m]
POWER_W = 500.0  # Incident laser power [W]
ABSORPTIVITY = 0.4  # Laser absorptivity
BEAM_RADIUS_M = 1.5e-3  # Gaussian beam radius (1/e^2) [m]
SCAN_SPEED_M_S = 10e-3  # Laser scan speed [m/s]
LASER_X0_M = 5e-3  # Initial laser position along x [m]
LASER_Y_M = LY / 2.0  # Laser path along the top centerline
T_INF = 298.0  # Ambient, initial and bottom surface temperature [K]
H_CONV = 20.0  # Convection coefficient [W/(m^2 K)]
EMISSIVITY = 0.3  # Surface emissivity
SIGMA_SB = 5.670374419e-8  # Stefan-Boltzmann constant [W/(m^2 K^4)]

RHO0 = 7950.0  # Constant density of SS316L [kg/m^3]

# Temperature-dependent material properties.
# Values up to 1573.15 K are taken from Mills (2002), as tabulated
# by Nain et al. (2021). The last two entries are based on
# Pichler et al. (2020, 2022).

TABLE_KELVIN = np.array([298.15, 373.15, 473.15, 673.15, 873.15,
                         1073.15, 1273.15, 1473.15, 1573.15,
                         1675.0, 1708.0], dtype=float)

# Thermal conductivity [W/(m K)]
TABLE_K = np.array([13.4, 15.5, 17.6, 21.8, 24.5, 27.2, 29.1, 30.9, 31.1,
                    31.3312, 28.2758], dtype=float)

# Specific heat capacity [J/(kg K)]
TABLE_CP = np.array([470.0, 490.0, 520.0, 560.0, 590.0, 630.0, 660.0,
                     700.0, 710.0, 714.0, 847.0], dtype=float)

# Properties are held constant outside the tabulated temperature range.
# Solidus and liquidus temperatures are used for diagnostics only.
# Latent heat and melt flow are not included in the thermal model.
PROPERTY_MAX_K = float(TABLE_KELVIN[-1])
PRIMARY_TABLE_MAX_K = 1573.15
SOLIDUS_K = 1675.0
LIQUIDUS_K = 1708.0

# Piecewise linear interpolation between consecutive tabulated values:
# p(T) = y_lo + slope * (T - lo)
# The last coefficient is zero since quadratic terms are not used.
def _link(lo, hi, y_lo, y_hi):
    return (float(lo), float(hi), float(y_lo),
            float((y_hi-y_lo)/(hi-lo)), 0.0)

K_SEGMENTS = [_link(TABLE_KELVIN[i], TABLE_KELVIN[i+1], TABLE_K[i], TABLE_K[i+1])
              for i in range(len(TABLE_KELVIN)-1)]
CP_SEGMENTS = [_link(TABLE_KELVIN[i], TABLE_KELVIN[i+1], TABLE_CP[i], TABLE_CP[i+1])
               for i in range(len(TABLE_KELVIN)-1)]

# Time instants for optional temperature plots [s]
DEFAULT_SNAPSHOTS = (0.5, 1.5, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0)

# Boundary facet tags
TOP, SIDE, BOTTOM = 1, 2, 3

## 2. Material properties and analytical integrals
# Piecewise linear k(T) and cp(T), with analytical integrals for the Kirchhoff variable and sensible enthalpy.
def _val_numeric(T, seg):
    lo, hi, ylo, slope, quad = seg
    d = float(T) - lo
    return ylo + slope*d + quad*d*d


def _seg_integral(delta, seg):
    _, _, ylo, slope, quad = seg
    return ylo*delta + 0.5*slope*delta**2 + quad*delta**3/3.0


def _seg_integral_ufl(delta, seg):
    _, _, ylo, slope, quad = seg
    return ylo*delta + 0.5*slope*delta**2 + (quad/3.0)*delta**3


def property_numeric(temp, segments):
    """Exact scalar evaluation; endpoint holds outside the tabulated range."""
    if temp <= segments[0][0]:
        return segments[0][2]
    for seg in segments:
        if temp <= seg[1]:
            return _val_numeric(temp, seg)
    return _val_numeric(segments[-1][1], segments[-1])


def property_ufl(T, segments):
    expr = float(property_numeric(segments[-1][1], segments))
    for seg in reversed(segments):
        lo, hi, ylo, slope, quad = seg
        d = T - lo
        piece = ylo + slope*d + quad*d*d
        expr = ufl.conditional(ufl.le(T, hi), piece, expr)
    return ufl.conditional(ufl.le(T, segments[0][0]), float(segments[0][2]), expr)


def primitive_numeric(temp, segments):
    """Integrate p(s) from the first tabulated temperature to T, including endpoint holds."""
    temp = float(temp)
    low = segments[0][0]
    if temp <= low:
        return segments[0][2]*(temp-low)
    total = 0.0
    for seg in segments:
        lo, hi, *_ = seg
        if temp <= hi:
            return total + _seg_integral(temp-lo, seg)
        total += _seg_integral(hi-lo, seg)
    return total + property_numeric(segments[-1][1], segments)*(temp-segments[-1][1])


def primitive_ufl(T, segments):
    """Exact UFL primitive, consistent with property_ufl(T, segments)."""
    integral_through = [0.0]
    for seg in segments:
        integral_through.append(integral_through[-1]+_seg_integral(seg[1]-seg[0], seg))
    expr = float(integral_through[-1]) + float(property_numeric(
        segments[-1][1], segments))*(T-segments[-1][1])
    for i in reversed(range(len(segments))):
        seg=segments[i]
        expr=ufl.conditional(
            ufl.le(T,seg[1]),
            float(integral_through[i])+_seg_integral_ufl(T-seg[0],seg),
            expr)
    return ufl.conditional(
        ufl.le(T,segments[0][0]),float(segments[0][2])*(T-segments[0][0]),expr)


def sensible_enthalpy_J_kg(T):
    return primitive_numeric(T, CP_SEGMENTS) - primitive_numeric(T_INF, CP_SEGMENTS)


def liquid_fraction_ufl(T):
    """Estimate the liquid fraction for diagnostics only, without latent heat."""
    ramp = (T - SOLIDUS_K) / (LIQUIDUS_K - SOLIDUS_K)
    return ufl.conditional(ufl.le(T, SOLIDUS_K), 0.0,
                           ufl.conditional(ufl.ge(T, LIQUIDUS_K), 1.0, ramp))

def kirchhoff_variable_numeric(T):
    return primitive_numeric(T, K_SEGMENTS) - primitive_numeric(T_INF, K_SEGMENTS)

def property_self_checks():
    for name, segs in (("k",K_SEGMENTS),("cp",CP_SEGMENTS)):
        for i,seg in enumerate(segs):
            lo,hi=seg[:2]
            assert hi>lo
            for temp in (lo,(lo+hi)*0.5,hi):
                assert _val_numeric(temp,seg)>0, (name,temp)
            if i:
                prev=segs[i-1]
                assert np.isclose(prev[1],lo,rtol=0,atol=1e-12)
                assert np.isclose(_val_numeric(prev[1],prev),seg[2],rtol=1e-12,atol=1e-10), (name,lo)
            check=primitive_numeric(hi,segs)-primitive_numeric(lo,segs)
            actual=_seg_integral(hi-lo,seg)
            assert np.isclose(check,actual,rtol=1e-10,atol=1e-7), (name,lo,hi)
        # Check exact derivative of each polynomial integral numerically at interior points
        for seg in segs:
            lo,hi=seg[:2]
            t=0.5*(lo+hi); h=1e-3
            numerical=(primitive_numeric(t+h,segs)-primitive_numeric(t-h,segs))/(2*h)
            expected=property_numeric(t,segs)
            assert np.isclose(numerical,expected,rtol=2e-8,atol=1e-5), (name,t)
    assert abs(sensible_enthalpy_J_kg(T_INF))<1e-9
    assert np.isclose(property_numeric(1675,K_SEGMENTS),31.3312)
    assert np.isclose(property_numeric(1708,K_SEGMENTS),28.2758)
    assert np.isclose(property_numeric(1708,CP_SEGMENTS),847.0)

## 3. Laser power integration - Surface-integrated Gaussian power and its time average.
def gaussian_power_exact_W(xc):
    """Analytical integral of the Gaussian heat flux over the top surface."""
    c = math.sqrt(2.0) / BEAM_RADIUS_M
    ex = math.erf(c * (LX - xc)) - math.erf(c * (0.0 - xc))
    ey = math.erf(c * (LY - LASER_Y_M)) - math.erf(c * (0.0 - LASER_Y_M))
    return ABSORPTIVITY * POWER_W * ex * ey / 4.0


def gaussian_power_slab_W(x_start, x_end, npts=16):
    """Time-averaged laser power using Gauss-Legendre quadrature."""
    if x_end == x_start:
        return gaussian_power_exact_W(x_start)
    s, w = np.polynomial.legendre.leggauss(npts)
    xs = 0.5 * (x_start + x_end) + 0.5 * (x_end - x_start) * s
    return float(0.5 * np.sum(w * np.array([gaussian_power_exact_W(x) for x in xs])))

## 4. Time discretization and simulation arguments
# Separate time step sizes for heating and the three cooling stages.
def _segment_steps(t0, t1, delta, label):
    n=int(round((t1-t0)/delta))
    if n<0 or not np.isclose(t0+n*delta,t1,atol=1e-10,rtol=0):
        raise ValueError(f"{label}: segment {t0:g} to {t1:g} is not an integer multiple of dt={delta:g}")
    return [(round(t0+i*delta,12),float(delta)) for i in range(1,n+1)]

def get_args():
    parser=argparse.ArgumentParser(description="DED SS316L sensible-only FEM, hybrid Mills/Nain+Pichler properties, heating/cooling")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--nx",type=int,default=160)
    parser.add_argument("--ny",type=int,default=40)
    parser.add_argument("--nz",type=int,default=24)
    parser.add_argument("--dt",type=float,default=0.0125,help="Heating time step [s]")
    parser.add_argument("--dt-cool-early",type=float,default=None,help="Early cooling time step; default --dt")
    parser.add_argument("--dt-cool-mid",type=float,default=0.05,help="Mid cooling time step, 3.5-5 s [s]")
    parser.add_argument("--dt-cool",type=float,default=0.1,help="Late cooling time step, 5-12 s [s]")
    parser.add_argument("--cool-mid-end",type=float,default=5.0,help="End of intermediate cooling phase [s]")
    parser.add_argument("--laser-off-time",type=float,default=3.0)
    parser.add_argument("--cool-early-duration",type=float,default=0.5)
    parser.add_argument("--t-end",type=float,default=12.0,help="Fixed final physical time [s]")
    parser.add_argument("--cool-stop-excess-K",type=float,default=0.0,
                        help="Stop cooling when max|T-Tambient| is within this tolerance [K]; 0 disables")
    parser.add_argument("--cool-stop-consecutive",type=int,default=3)
    parser.add_argument("--out",type=str,default="Thermal_FEM")
    parser.add_argument("--no-plots",action="store_true")
    parser.add_argument("--laser-time",choices=("average","midpoint"),default="average")
    parser.add_argument("--quad-degree",type=int,default=4)
    args=parser.parse_args()
    # Small mesh and shorter time horizon for testing the solver.
    if args.smoke:
        args.nx,args.ny,args.nz=12,6,4
        args.dt=0.025
        args.dt_cool_early=0.025
        args.dt_cool_mid=0.05
        args.dt_cool=0.05
        args.cool_mid_end=0.15
        args.laser_off_time=0.05
        args.cool_early_duration=0.05
        args.t_end=0.2
        args.cool_stop_excess_K=0.0
        if args.out=="Thermal_FEM":
            args.out="Thermal_FEM_SMOKE"
    if args.dt_cool_early is None:
        args.dt_cool_early=args.dt
    # Check simulation arguments before constructing the time grid.
    if min(args.nx,args.ny,args.nz)<2 or args.quad_degree<2:
        parser.error("Mesh divisions >=2 and quadrature degree >=2 required")
    if min(args.dt,args.dt_cool_early,args.dt_cool_mid,args.dt_cool)<=0 or args.laser_off_time<=0 or args.cool_early_duration<0:
        parser.error("Time steps and laser-off time must be positive; early-cool duration >=0")
    if args.t_end<=args.cool_mid_end or args.cool_mid_end <= args.laser_off_time + args.cool_early_duration:
        parser.error("Require laser-off-time + cool-early-duration < cool-mid-end < t-end")
    if args.cool_stop_excess_K<0 or args.cool_stop_consecutive<1:
        parser.error("Invalid cooling stop conditions")
    # Construct the time grid for heating and cooling.
    try:
        time_grid=[]
        time_grid += _segment_steps(0.0,args.laser_off_time,args.dt,"heating")
        time_grid += _segment_steps(args.laser_off_time,
                      args.laser_off_time+args.cool_early_duration,args.dt_cool_early,"early cooling")
        time_grid += _segment_steps(args.laser_off_time+args.cool_early_duration,
                      args.cool_mid_end,args.dt_cool_mid,"mid cooling")
        time_grid += _segment_steps(args.cool_mid_end,args.t_end,args.dt_cool,"late cooling")
    except ValueError as exc:
        parser.error(str(exc))
    assert len(time_grid) and np.isclose(time_grid[-1][0],args.t_end)
    return args,time_grid

## 5. Temperature probes
# Common nodal locations across M1, M2 and M3 for convergence comparisons.
# Interior: 1755, top: 891, bottom: 451, sides: 500.
PROBE_CATEGORIES = ("interior", "top", "bottom", "sides")
PROBE_FILES = {c: f"probes_{c}.csv" for c in PROBE_CATEGORIES}
PROBE_HEADER = ["step", "time_s", "point_id", "x_m", "y_m", "z_m", "T_K"]

def make_probe_catalog(nx, ny, nz, smoke=False):
    if smoke:
        ref = (nx, ny, nz)
        ix = list(range(1, nx))
        jy = list(range(1, ny))
        kz = list(range(1, nz))
        xface = list(range(nx + 1))
        yface = list(range(ny + 1))
    else:
        # Use M1 as the reference grid for all probe coordinates.
        ref = (80, 20, 12)
        if nx % 80 or ny % 20 or nz % 12:
            raise ValueError("Probe coordinates require nx,ny,nz divisible by 80,20,12. "
                             "Use --smoke for the miniature mesh.")
        ix = list(range(2, 80, 2))
        jy = list(range(2, 20, 2))
        kz = list(range(2, 12, 2))
        xface = list(range(0, 81))
        yface = list(range(0, 21, 2))
    rx, ry, rz = ref
    entries = []
    seen = set()
    def add(category, i, j, k):
        key = (int(i), int(j), int(k))
        if key in seen:
            raise RuntimeError(f"Duplicate probe vertex {key}")
        seen.add(key)
        pid = f"{category[0].upper()}_{i:03d}_{j:03d}_{k:03d}"
        entries.append((category, pid, LX*i/rx, LY*j/ry, LZ*k/rz, *key))
    for i in ix:
        for j in jy:
            for k in kz:
                add("interior", i, j, k)
    for i in xface:
        for j in yface:
            add("top", i, j, rz)
    for i in range(0, rx + 1, 2 if not smoke else 1):
        for j in yface:
            add("bottom", i, j, 0)
    # Sides exclude top/bottom edges. Include the four vertical edges once.
    zside = kz
    if smoke:
        iside = list(range(0, rx+1))
        jside = list(range(1, ry))
    else:
        iside = list(range(0, rx+1, 2))
        jside = list(range(2, ry, 2))
    for i in iside:
        for j in (0, ry):
            for k in zside:
                add("sides", i, j, k)
    for i in (0, rx):
        for j in jside:
            for k in zside:
                add("sides", i, j, k)
    return ref, entries


def map_owned_probe_dofs(comm, owned_xyz, ref, catalog):
    """Map probe locations to P1 nodal DOFs without duplicating ghost nodes."""
    rx, ry, rz = ref
    lookup = {(e[5], e[6], e[7]): i for i, e in enumerate(catalog)}
    scales = np.array([rx/LX, ry/LY, rz/LZ])
    ints = np.rint(owned_xyz * scales).astype(np.int64)
    snapped = ints / scales
    is_grid_node = np.all(np.abs(owned_xyz-snapped) <= 2e-10, axis=1)
    probe_dofs = []
    probe_ids = []
    for dof in np.flatnonzero(is_grid_node):
        key = tuple(int(v) for v in ints[dof])
        which = lookup.get(key)
        if which is not None:
            probe_dofs.append(int(dof))
            probe_ids.append(int(which))
    probe_dofs = np.asarray(probe_dofs, dtype=np.int32)
    probe_ids = np.asarray(probe_ids, dtype=np.int32)
    found = comm.gather(probe_ids, root=0)
    problem = None
    if comm.rank == 0:
        combined = np.concatenate(found) if found else np.empty(0,dtype=np.int32)
        binc = np.bincount(combined, minlength=len(catalog))
        if len(combined) != len(catalog) or np.any(binc != 1):
            bad = np.flatnonzero(binc != 1)
            problem = (f"Probe mapping failed for {len(bad)} locations; "
                       f"first indices: {bad[:8].tolist()}. "
                       "M1 coordinates must be shared by every comparison mesh")
    problem = comm.bcast(problem, root=0)
    if problem is not None:
        raise RuntimeError(problem)
    return probe_dofs, probe_ids

## 6. Main Simulation setup
def main():
    comm = MPI.COMM_WORLD
    rank = comm.rank
    start_full_run_wall = time.perf_counter()
    args, time_grid = get_args()
    nsteps = len(time_grid)
    property_self_checks()
    snapshot_steps = {i for i,(tt,_) in enumerate(time_grid,1)
                      if any(abs(tt-t)<1e-9 for t in DEFAULT_SNAPSHOTS)}
    snapshot_steps.add(nsteps)

    # Create the output directory without overwriting existing results.
    out = Path(args.out).resolve()
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        old = any((out / fname).exists() for fname in (
            "temperature_history.xdmf", "diagnostics.csv", "run_metadata.json",
            "probes_interior.csv", "probes_top.csv", "probes_bottom.csv",
            "probes_sides.csv", "probe_locations.csv", "time_levels.csv"
        ))
    else:
        old = False
    if comm.bcast(old, root=0):
        raise FileExistsError(
            f"Output already exists: {out}. Set --out NEW_DIRECTORY; existing data preserved."
        )
    # Check available disk space for the mesh, temperature history and probe data.
    estimated_vertices = (args.nx+1)*(args.ny+1)*(args.nz+1)
    estimated_tetrahedra = 6*args.nx*args.ny*args.nz
    estimated_fields_b = estimated_vertices*(nsteps+1)*8
    estimated_mesh_b = estimated_tetrahedra*4*8 + estimated_vertices*3*8
    estimated_probe_b = (nsteps+1)*(455 if args.smoke else 3597)*115
    estimated_required_b = int(1.30*(estimated_fields_b+estimated_mesh_b+estimated_probe_b))
    if rank == 0:
        available_b = shutil.disk_usage(out).free
        print(f"[DISK CHECK] free={available_b/2**30:.2f} GiB; "
              f"conservative run estimate={estimated_required_b/2**30:.2f} GiB",flush=True)
        space_error=(f"Insufficient free disk for this FEM run: "
                     f"{available_b/2**30:.2f} GiB available, "
                     f"{estimated_required_b/2**30:.2f} GiB estimated. "
                     "Remove unneeded output or select another filesystem."
                     if available_b < estimated_required_b else None)
    else:
        space_error=None
    space_error=comm.bcast(space_error,root=0)
    if space_error:
        raise RuntimeError(space_error)
    comm.barrier()

    ## 7. Mesh and boundary facets
    # Generate the tetrahedral mesh and identify the top, bottom and lateral surfaces.
    domain = mesh.create_box(
        comm, [np.array([0., 0., 0.]), np.array([LX, LY, LZ])],
        [args.nx, args.ny, args.nz], cell_type=mesh.CellType.tetrahedron)
    tdim = domain.topology.dim
    fdim = tdim - 1
    top_facets = mesh.locate_entities_boundary(
        domain, fdim, lambda x: np.isclose(x[2], LZ, rtol=0., atol=1e-12))
    bottom_facets = mesh.locate_entities_boundary(
        domain, fdim, lambda x: np.isclose(x[2], 0., rtol=0., atol=1e-12))
    all_boundary = mesh.locate_entities_boundary(
        domain, fdim, lambda x: np.ones(x.shape[1], dtype=bool))
    side_facets = np.setdiff1d(all_boundary, np.union1d(top_facets, bottom_facets))
    # Assign boundary tags for surface integration.
    facets = np.concatenate((top_facets, side_facets, bottom_facets)).astype(np.int32)
    tag_values = np.concatenate((
        np.full(len(top_facets), TOP, dtype=np.int32),
        np.full(len(side_facets), SIDE, dtype=np.int32),
        np.full(len(bottom_facets), BOTTOM, dtype=np.int32)
    ))
    if len(facets) != len(all_boundary) or len(np.unique(facets)) != len(facets):
        raise RuntimeError("Exterior facet labels overlap or omit facets")
    ordering = np.argsort(facets)
    ftags = mesh.meshtags(domain, fdim, facets[ordering], tag_values[ordering])
    # Volume and surface integration measures with the specified quadrature degree.
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": args.quad_degree})
    ds = ufl.Measure("ds", domain=domain, subdomain_data=ftags,
                     metadata={"quadrature_degree": args.quad_degree})
    # Global mesh statistics across MPI ranks.
    ncells = comm.allreduce(domain.topology.index_map(tdim).size_local, op=MPI.SUM)
    nvertices = comm.allreduce(domain.topology.index_map(0).size_local, op=MPI.SUM)
    if rank == 0:
        print("[MODEL] SS316L temperature-dependent conduction; SENSIBLE HEAT ONLY; no phase change",flush=True)
        print(f"[MESH] {args.nx} x {args.ny} x {args.nz} => {ncells:,} tetrahedra, "
              f"{nvertices:,} nodes",flush=True)
        print(f"[TIME] heating dt={args.dt:g}s, switch-off t={args.laser_off_time:g}s, "
              f"early cooling dt={args.dt_cool_early:g}s for {args.cool_early_duration:g}s, "
              f"mid cooling dt={args.dt_cool_mid:g}s until t={args.cool_mid_end:g}s, "
              f"late cooling dt={args.dt_cool:g}s, final t={args.t_end:g}s, "
              f"max steps={nsteps}",flush=True)
        print(f"[COOLING] T_ambient={T_INF:g}K; early stop when max|T-Tambient| <= "
              f"{args.cool_stop_excess_K:g}K for "
              f"{args.cool_stop_consecutive} steps "
              f"({'disabled' if args.cool_stop_excess_K==0 else 'enabled'})",flush=True)
        print(f"[PROCESS] absorbed power={ABSORPTIVITY*POWER_W:g}W, "
              f"scan speed={SCAN_SPEED_M_S*1e3:g}mm/s, laser x=5 to "
              f"{(LASER_X0_M+SCAN_SPEED_M_S*args.laser_off_time)*1e3:g}mm, "
              f"laser flux per heating step={args.laser_time}",flush=True)
        print(f"[PROPERTIES] Mills/Nain 298.15-1573.15 K, Pichler endpoints 1675/1708 K; "
              f"rho0={RHO0:g}; held constant outside [{TABLE_KELVIN[0]:g},{PROPERTY_MAX_K:g}] K",flush=True)
        print(f"[ENTHALPY] h(1675K)={sensible_enthalpy_J_kg(SOLIDUS_K):.3f}J/kg; "
              f"h(1708K)={sensible_enthalpy_J_kg(LIQUIDUS_K):.3f}J/kg; "
              f"quadrature degree={args.quad_degree}",flush=True)
        print(f"[OUTPUT] {out}", flush=True)

    ## 8. Thermal weak formulation
    # Continuous P1 elements with temperature as the primary unknown.
    V = fem.functionspace(domain, ("CG", 1))
    T = fem.Function(V)
    T_old = fem.Function(V)
    T.name = "Temperature"
    T_old.name = "Temperature"
    # Initial temperature distribution.
    T.x.array[:] = T_INF
    T_old.x.array[:] = T_INF
    T.x.scatter_forward()
    T_old.x.scatter_forward()
    test = ufl.TestFunction(V)
    trial = ufl.TrialFunction(V)
    dt = fem.Constant(domain, PETSc.ScalarType(args.dt))
    laser_gate = fem.Constant(domain, PETSc.ScalarType(1.0))
    xc = fem.Constant(domain, PETSc.ScalarType(LASER_X0_M))       # midpoint mode
    x_start = fem.Constant(domain, PETSc.ScalarType(LASER_X0_M))  # laser x at t_n
    x_end = fem.Constant(domain, PETSc.ScalarType(LASER_X0_M))    # laser x at t_{n+1}
    yc = fem.Constant(domain, PETSc.ScalarType(LASER_Y_M))
    XYZ = ufl.SpatialCoordinate(domain)

    k = property_ufl(T, K_SEGMENTS)
    # Volumetric sensible enthalpy H(T) = rho * int(cp(s) ds) [J/m^3]. The integral is evaluated from T_INF to T.
    H_now = RHO0 * (primitive_ufl(T, CP_SEGMENTS) - primitive_numeric(T_INF,CP_SEGMENTS))
    H_old = RHO0 * (primitive_ufl(T_old, CP_SEGMENTS) - primitive_numeric(T_INF,CP_SEGMENTS))
    # Moving Gaussian laser heat flux [W/m^2].
    q_peak = 2.0 * ABSORPTIVITY * POWER_W / (np.pi * BEAM_RADIUS_M**2)
    g_y = ufl.exp(-2.0 * (XYZ[1] - yc)**2 / BEAM_RADIUS_M**2)
    if args.laser_time == "average":
        # Analytical time average of the moving Gaussian over a heating increment.
        c_erf = math.sqrt(2.0) / BEAM_RADIUS_M
        g_x = (math.sqrt(math.pi) / (2.0 * c_erf * SCAN_SPEED_M_S * args.dt)) * (
            ufl.erf(c_erf * (x_end - XYZ[0])) - ufl.erf(c_erf * (x_start - XYZ[0])))
    else:
        g_x = ufl.exp(-2.0 * (XYZ[0] - xc)**2 / BEAM_RADIUS_M**2)
    qlaser = laser_gate * q_peak * g_x * g_y
    # Convective and radiative heat losses [W/m^2].
    qconv = H_CONV * (T - T_INF)
    qrad = EMISSIVITY * SIGMA_SB * (T**4 - T_INF**4)
    surface_loss = qconv + qrad
    # Dirichlet boundary condition at the bottom surface.
    bottom_dofs = fem.locate_dofs_topological(V, fdim, bottom_facets)
    bottom_bc = fem.dirichletbc(PETSc.ScalarType(T_INF), bottom_dofs, V)
    bcs = [bottom_bc]

    # Weak form: transient storage + conduction + surface losses - laser input.
    # Backward Euler discretization using the exact enthalpy difference.
    F = ((H_now - H_old) / dt * test * dx
        + k * ufl.dot(ufl.grad(T), ufl.grad(test)) * dx
        + surface_loss * test * (ds(TOP) + ds(SIDE))
        - qlaser * test * ds(TOP))
    # Jacobian obtained by differentiating F with respect to T.
    J = ufl.derivative(F, T, trial)
    F_form = fem.form(F, dtype=PETSc.ScalarType)
    J_form = fem.form(J, dtype=PETSc.ScalarType)

    ## 9. Nonlinear solver
    class NonlinearThermalProblem:
        """Residual and Jacobian assembly for Newton iterations."""
        def __init__(self):
            self.u, self.a, self.L, self.bcs = T, J_form, F_form, bcs

        def form(self, x):
            x.ghostUpdate(addv=PETSc.InsertMode.INSERT,
                          mode=PETSc.ScatterMode.FORWARD)
            with self.u.x.petsc_vec.localForm() as u_local, x.localForm() as x_local:
                u_local.array[:] = x_local.array[:]
            self.u.x.scatter_forward()

        def F(self, x, b):
            self.form(x)
            with b.localForm() as b_local:
                b_local.set(0.0)
            assemble_vector(b, self.L)
            # Apply Dirichlet boundary conditions to the residual.
            apply_lifting(b, [self.a], [self.bcs], [x], -1.0)
            b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                          mode=PETSc.ScatterMode.REVERSE)
            set_bc(b, self.bcs, x, -1.0)

        def J(self, x, A):
            self.form(x)
            A.zeroEntries()
            assemble_matrix(A, self.a, bcs=self.bcs)
            A.assemble()

    newton = NewtonSolver(comm, NonlinearThermalProblem())
    newton.rtol = 1e-8
    newton.atol = 1e-10
    newton.max_it = 30
    newton.report = False
    # Retry failed increments using damped Newton iterations.
    newton.error_on_nonconvergence = False
    NEWTON_MAX_IT, DAMPED_MAX_IT, DAMPING = 30, 200, 0.5
    # Temperature-dependent k(T) gives a generally nonsymmetric Jacobian.
    # Use GMRES rather than conjugate gradient.
    ksp = newton.krylov_solver
    ksp.setType("gmres")
    ksp.getPC().setType("hypre")
    ksp.setTolerances(rtol=1e-9, atol=1e-12, max_it=500)

    ## 10. Energy diagnostics and output functions
    # Integrate stored enthalpy [J] and surface heat fluxes [W].
    stored_form = fem.form(H_now * dx, dtype=PETSc.ScalarType)
    input_form = fem.form(qlaser * ds(TOP), dtype=PETSc.ScalarType)
    conv_form = fem.form(qconv * (ds(TOP) + ds(SIDE)), dtype=PETSc.ScalarType)
    rad_form = fem.form(qrad * (ds(TOP) + ds(SIDE)), dtype=PETSc.ScalarType)
    # Volume fractions above the material temperature limits.
    threshold_forms = {
        "property": fem.form(ufl.conditional(ufl.gt(T, PRIMARY_TABLE_MAX_K), 1.0, 0.0)*dx,
                             dtype=PETSc.ScalarType),
        "solidus": fem.form(ufl.conditional(ufl.ge(T, SOLIDUS_K), 1.0, 0.0)*dx,
                            dtype=PETSc.ScalarType),
        "liquidus": fem.form(ufl.conditional(ufl.ge(T, LIQUIDUS_K), 1.0, 0.0)*dx,
                             dtype=PETSc.ScalarType),}

    liquid_indicator_form = fem.form(liquid_fraction_ufl(T) * dx, dtype=PETSc.ScalarType)

    def integrate(f):
        return comm.allreduce(float(assemble_scalar(f)), op=MPI.SUM)
    # Locally owned DOFs to avoid double counting across MPI ranks.
    n_owned = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    bottom_owned = np.unique(bottom_dofs[bottom_dofs < n_owned]).astype(np.int32)
    xyz_owned = V.tabulate_dof_coordinates()[:n_owned]
    top_owned = np.isclose(xyz_owned[:, 2], LZ, rtol=0., atol=1e-12)
    # Locate temperature probes on the current mesh.
    probe_ref, probe_catalog = make_probe_catalog(args.nx, args.ny, args.nz, args.smoke)
    probe_local_dofs, probe_local_ids = map_owned_probe_dofs(
        comm, xyz_owned, probe_ref, probe_catalog)
    probe_cat_indices = {
        c: [i for i, e in enumerate(probe_catalog) if e[0] == c]
        for c in PROBE_CATEGORIES
    }
    if rank == 0:
        with (out / "probe_locations.csv").open("w", newline="") as pf:
            pw = csv.writer(pf)
            pw.writerow(["category", "point_id", "x_m", "y_m", "z_m",
                         "reference_i", "reference_j", "reference_k"])
            pw.writerows(probe_catalog)
        print(f"[PROBES] {len(probe_catalog):,} fixed locations "
              f"({', '.join(f'{c}={len(probe_cat_indices[c])}' for c in PROBE_CATEGORIES)}); "
              "each sampled at EVERY saved time including t=0", flush=True)

    def gather_probe_values(current_temperature):
        local_values = current_temperature.x.array[probe_local_dofs].copy()
        gathered = comm.gather((probe_local_ids, local_values), root=0)
        if rank != 0:
            return None
        arr = np.full(len(probe_catalog), np.nan, dtype=np.float64)
        for ii, vv in gathered:
            arr[ii] = vv
        if np.any(~np.isfinite(arr)):
            raise RuntimeError("Non-finite or missing probe temperatures")
        return arr

    def temperature_range():
        v = T.x.array[:n_owned]
        local_min = float(np.min(v)) if v.size else float("inf")
        local_max = float(np.max(v)) if v.size else float("-inf")
        return (comm.allreduce(local_min, op=MPI.MIN),
                comm.allreduce(local_max, op=MPI.MAX))

    def bottom_outward_power():
        """Compute outward heat flow [W] from the FEM reactions at the bottom.
        This uses the assembled residual, not an independent flux integral.
        """
        rvec = T.x.petsc_vec.duplicate()
        try:
            with rvec.localForm() as rloc:
                rloc.set(0.0)
            assemble_vector(rvec, F_form)
            rvec.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                             mode=PETSc.ScatterMode.REVERSE)
            with rvec.localForm() as rloc:
                local_reaction = float(rloc.array[bottom_owned].sum())
            return -comm.allreduce(local_reaction, op=MPI.SUM)
        finally:
            rvec.destroy()

    def draw_top_temperature(t):
        """Plot the temperature distribution on the top surface."""
        points_local = xyz_owned[top_owned, :2].copy()
        values_local = T.x.array[:n_owned][top_owned].copy()
        points_parts = comm.gather(points_local, root=0)
        values_parts = comm.gather(values_local, root=0)
        if rank != 0:
            return
        xy = np.concatenate(points_parts)
        vals = np.concatenate(values_parts)
        if len(vals) < 3:
            print("[PLOT] Too few top nodes; skipped", flush=True)
            return
        fig, ax = plt.subplots(figsize=(9.0, 3.6))
        filled = ax.tricontourf(xy[:, 0] * 1e3, xy[:, 1] * 1e3,
                                vals, levels=40, cmap="inferno")
        fig.colorbar(filled, ax=ax, label="Temperature (K)")
        ax.set(xlabel="x (mm)", ylabel="y (mm)",
               xlim=(0, LX * 1e3), ylim=(0, LY * 1e3),
               title=f"Nonlinear thermal FEM: t={t:.3f} s")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(out / f"T_top_t{t:.3f}s.png", dpi=600)
        plt.close(fig)

    ## 11. Simulation metadata
    # Save physical parameters, discretization and solver settings for reproducibility.
    metadata = {
        "status":"started",
        "physics":"fixed-domain nonlinear sensible-heat conduction, no deposition/latent heat/melt physics",
        "primary_property_source":"Nain et al. (2021) Table 1 from Mills (2002), 298.15-1573.15 K",
        "high_T_k_source":"Pichler et al. 2022, Int J Thermophys 43:66 DOI 10.1007/s10765-022-02991-5",
        "high_T_cp_source":"Pichler et al. 2020, J Mater Sci 55:4081-4093 DOI 10.1007/s10853-019-04261-6",
        "material_table_kelvin":TABLE_KELVIN.tolist(),
        "material_table_k_W_mK":TABLE_K.tolist(),
        "material_table_cp_J_kgK":TABLE_CP.tolist(),
        "k_segments_local_polynomial":[list(s) for s in K_SEGMENTS],
        "cp_segments_local_polynomial":[list(s) for s in CP_SEGMENTS],
        "property_interpolation_note":"Continuous piecewise-linear interpolation. 1573.15-1675 K and 1675-1708 K are constructed numerical bridges, no latent heat.",
        "property_extrapolation_note":"Beyond 1708 K properties are endpoint-held for the numerical law; cp=847 J/(kg K) is Pichler's measured liquid-phase value, while k's continuation and the no-latent sensible-only physical model are not validated melt physics.",
        "rho0_kg_per_m3":RHO0,"T_reference_K":T_INF,
        "property_limit_K":PRIMARY_TABLE_MAX_K,
        "primary_table_limit_K":PRIMARY_TABLE_MAX_K,
        "highest_tabulated_temperature_K":PROPERTY_MAX_K,
        "latent_heat_in_PDE":False,
        "liquid_indicator_trigger_mm3":1e-3,
        "liquid_indicator_integral_note":"Quadrature of clipped linear f_l(T) on SENSIBLE-ONLY field; not a melt volume and can underestimate sub-element hot caps",
        "probe_reference_divisions":list(probe_ref),
        "probe_category_counts":{c:len(probe_cat_indices[c]) for c in PROBE_CATEGORIES},
        "saved_temperature_format":"XDMF/HDF5: complete CG1 mesh, vertex values, all BE times including t=0; use barycentric spatial and explicitly approximate linear temporal interpolation for off-grid queries",
        "mechanics_readback":"Use the same XDMF mesh and its HDF5 time-series CG1 vertex data, mapped to mechanics DOFs by coordinate. Do not assume raw DOLFINx Function arrays are in XDMF vertex order.",
        "solidus_reference_K":SOLIDUS_K,"liquidus_reference_K":LIQUIDUS_K,
        "phase_limit_note":"Temperatures above nominal solidus indicate the limits of this sensible-only thermal and solid mechanics benchmark",
        "geometry_m":[LX,LY,LZ],"mesh_divisions":[args.nx,args.ny,args.nz],
        "tetrahedra":int(ncells),"nodes":int(nvertices),
        "laser_power_W":POWER_W,"absorptivity":ABSORPTIVITY,
        "beam_radius_m":BEAM_RADIUS_M,"scan_speed_m_s":SCAN_SPEED_M_S,
        "laser_start_x_m":LASER_X0_M,"laser_off_time_s":args.laser_off_time,
        "laser_final_x_m":LASER_X0_M+SCAN_SPEED_M_S*args.laser_off_time,
        "cooldown_early_duration_s":args.cool_early_duration,
        "cooldown_mid_end_s":args.cool_mid_end,
        "heating_dt_s":args.dt,"cooldown_early_dt_s":args.dt_cool_early,
        "cooldown_mid_dt_s":args.dt_cool_mid,
        "cooldown_late_dt_s":args.dt_cool,"fixed_t_end_s":args.t_end,
        "scheduled_steps":nsteps,"cool_stop_excess_K":args.cool_stop_excess_K,
        "cool_stop_consecutive":args.cool_stop_consecutive,
        "convection_h_W_m2K":H_CONV,"emissivity":EMISSIVITY,
        "bottom_BC":"T=298 K fixed over full heating and cooling",
        "surface_BC":"top+sides convection+radiation; top moving laser only until laser_off_time",
        "time_integrator":"Backward Euler exact sensible enthalpy difference",
        "laser_time":"exact time-averaged Gaussian for laser-on slabs" if args.laser_time=="average" else "midpoint Gaussian",
        "quadrature_degree":args.quad_degree,"FE_space":"CG1 tetrahedra",
        "nonlinear_solver":"Newton (30 it); damped retry (200 it, relaxation=0.5)",
        "linear_solver":"GMRES+Hypre",
        "saved_fields":"3D P1 mesh and complete nodal temperature at every ACTUAL time level, including t=0; probe CSVs and times index",
        "volume_fraction_note":"Quadrature approximations; NOT physical melt volume; 1573 K indicator refers to primary (not augmented) table",
        "estimated_disk_requirement_b":estimated_required_b,
        "solver_source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "argv":sys.argv,
        "python_version":platform.python_version(),
        "local_host":platform.node() if rank==0 else "",
        "MPI_ranks":comm.size,"logical_CPUs":os.cpu_count(),
    }
    if rank == 0:
        (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (out / "README_OUTPUTS.txt").write_text(
            "Thermal FEM outputs\n"
            "temperature_history.xdmf + temperature_history.h5: COMPLETE P1 tetrahedral "
            "temperature at every BE level, including t=0. Preserve both files.\n"
            "time_levels.csv: actual physical timestamps; use linear time interpolation "
            "only as a documented approximation between solved levels.\n"
            "diagnostics.csv: peak, minimum, flux, enthalpy, quadrature indicators, wall time.\n"
            "probe_locations.csv: shared physical sampling coordinates for all mesh levels.\n"
            "probes_interior.csv / probes_top.csv / probes_bottom.csv / probes_sides.csv: "
            "one row per location per time level (including initial).\n"
            "The integrated output audit runs after a successful FEM solve, or can be repeated using this SAME solver script with --check OUTPUT_DIR.\n"
            "For mechanical analysis, map temperature data using physical coordinates rather than the stored array order.\n"
            "LIQUID INDICATOR: int(clip((T-1675)/33,0,1)) dV, not melt volume; "
            "may miss subelement hot regions under finite quadrature.\n"
        )

    ## 12. Time marching
    # Initialize output files and save the initial temperature field.
    xdmf = io.XDMFFile(comm, str(out / "temperature_history.xdmf"), "w")
    xdmf.write_mesh(domain)
    xdmf.write_function(T_old, 0.0)
    probe_files = {c:(out / PROBE_FILES[c]).open("w", newline="") if rank==0 else None
                   for c in PROBE_CATEGORIES}
    probe_writers = {c:csv.writer(probe_files[c]) if rank==0 else None
                     for c in PROBE_CATEGORIES}
    time_file = (out / "time_levels.csv").open("w", newline="") if rank==0 else None
    time_writer = csv.writer(time_file) if rank==0 else None
    if rank==0:
        for c in PROBE_CATEGORIES:
            probe_writers[c].writerow(PROBE_HEADER)
        time_writer.writerow(["step", "time_s", "dt_s", "phase", "laser_on"])
        time_writer.writerow([0, 0.0, 0.0, "INITIAL", 0])

    def write_probe_rowset(step, t, current_temperature):
        probes = gather_probe_values(current_temperature)
        if rank == 0:
            for c in PROBE_CATEGORIES:
                inds = probe_cat_indices[c]
                writer_c = probe_writers[c]
                writer_c.writerows((step, t, probe_catalog[i][1],
                                    probe_catalog[i][2], probe_catalog[i][3],
                                    probe_catalog[i][4], float(probes[i])) for i in inds)

    write_probe_rowset(0, 0.0, T_old)
    csv_file = (out / "diagnostics.csv").open("w", newline="") if rank == 0 else None
    writer = csv.writer(csv_file) if rank == 0 else None
    if rank == 0:
        writer.writerow([
            "step","time_s","phase","dt_s","laser_on","laser_x_mid_m",
            "T_min_K","T_max_K","max_excess_over_ambient_K",
            "newton_iterations","newton_damped_retry","stored_enthalpy_J",
            "laser_FEM_W","laser_analytic_W","convection_W","radiation_W",
            "bottom_out_W","discrete_energy_imbalance_W","relative_energy_imbalance",
            "fraction_T_above_primary_table_1573K","fraction_T_at_or_above_solidus",
            "fraction_T_at_or_above_liquidus","liquid_indicator_mm3","step_wall_time_s"
        ])
        csv_file.flush()
    tic = time.perf_counter()
    prev_stored = integrate(stored_form)
    completed = False
    first_property_warning = False
    first_solidus_warning = False
    first_liquidus_warning = False
    worst_energy_rel = 0.0
    worst_laser_rel = 0.0
    overall_Tmax = T_INF
    damped_retries = 0
    cool_consecutive = 0
    cooling_met = False
    last_time = 0.0
    last_step = 0
    max_liquidus_fraction = 0.0
    last_Tmax = T_INF
    Tmin = T_INF  # If step 1 fails, the finally block must preserve the original exception.
    max_liquid_indicator_mm3 = 0.0
    try:
        # Solve the nonlinear thermal problem at each time increment.
        for step,(t,dt_this) in enumerate(time_grid,1):
            step_tic=time.perf_counter()
            prev_t=last_time
            last_time=t
            last_step=step
            is_heating = t <= args.laser_off_time+1e-11
            phase = "HEATING" if is_heating else "COOLING"
            dt.value = PETSc.ScalarType(dt_this)
            laser_gate.value = PETSc.ScalarType(1.0 if is_heating else 0.0)
            x_n = LASER_X0_M+SCAN_SPEED_M_S*min(prev_t,args.laser_off_time)
            x_np1 = LASER_X0_M+SCAN_SPEED_M_S*min(t,args.laser_off_time)
            x_mid = 0.5*(x_n+x_np1)
            xc.value = PETSc.ScalarType(x_mid)
            x_start.value = PETSc.ScalarType(x_n)
            x_end.value = PETSc.ScalarType(x_np1)
            yc.value = PETSc.ScalarType(LASER_Y_M)
            # The laser is switched off after the last heating increment.
            if step==1 or (not is_heating and prev_t<=args.laser_off_time+1e-11):
                if rank==0:
                    print(f"[PHASE] {phase} starts at t={prev_t:.6f}s, "
                          f"dt={dt_this:g}s; laser gate={int(is_heating)}",flush=True)
            # Solve for the temperature at the current time level.
            newton.max_it = NEWTON_MAX_IT
            newton.relaxation_parameter = 1.0
            nit, converged = newton.solve(T)
            retried = 0
            if not converged:
                # Restart from the previous converged state with damped Newton.
                retried = 1
                damped_retries += 1
                T.x.array[:] = T_old.x.array[:]
                T.x.scatter_forward()
                newton.max_it = DAMPED_MAX_IT
                newton.relaxation_parameter = DAMPING
                nit_damped, converged = newton.solve(T)
                newton.max_it = NEWTON_MAX_IT
                newton.relaxation_parameter = 1.0
                nit += nit_damped
                if rank == 0:
                    print(f"[NEWTON] step {step}: plain Newton failed; damped retry "
                          f"{'converged' if converged else 'FAILED'} in {nit_damped} iterations",
                          flush=True)
            if not converged:
                raise RuntimeError(f"Newton failed at t={t:.6f}s, step {step}, even with damping")
            T.x.scatter_forward()

            Tmin, Tmax = temperature_range()
            if not np.isfinite(Tmin) or not np.isfinite(Tmax):
                raise FloatingPointError(f"Non-finite temperature at step {step}")
            overall_Tmax = max(overall_Tmax, Tmax)

            stored = integrate(stored_form)
            qlaser_FEM = integrate(input_form)
            if not is_heating and abs(qlaser_FEM)>1e-9:
                raise RuntimeError(f"Nonzero laser power during cooldown: {qlaser_FEM:.6e} W at t={t:g}s")
            qlaser_exact = ((gaussian_power_slab_W(x_n, x_np1) if args.laser_time == "average"
                            else gaussian_power_exact_W(x_mid)) if is_heating else 0.0)
            qcon = integrate(conv_form)
            qra = integrate(rad_form)
            qbottom = bottom_outward_power()
            # Discrete energy balance [W]: storage + heat losses - laser input.
            # The bottom reaction is obtained from the same FEM residual, so this is a consistency check rather than independent verification.
            storage_power = (stored-prev_stored)/dt_this
            balance = storage_power + qcon + qra + qbottom - qlaser_FEM
            relative_balance = abs(balance)/max(1.0,abs(qlaser_FEM),abs(storage_power),abs(qcon+qra+qbottom))
            laser_discretization_rel = abs(qlaser_FEM - qlaser_exact) / max(1.0, qlaser_exact)
            worst_energy_rel = max(worst_energy_rel, relative_balance)
            worst_laser_rel = max(worst_laser_rel, laser_discretization_rel)

            # Temperature-based volume indicators for diagnostics.
            fraction_hi = integrate(threshold_forms["property"])/(LX*LY*LZ)
            fraction_s = integrate(threshold_forms["solidus"])/(LX*LY*LZ)
            fraction_l = integrate(threshold_forms["liquidus"])/(LX*LY*LZ)
            liquid_indicator_mm3 = 1e9 * integrate(liquid_indicator_form)
            max_liquid_indicator_mm3 = max(max_liquid_indicator_mm3,liquid_indicator_mm3)
            max_liquidus_fraction = max(max_liquidus_fraction,fraction_l)
            last_Tmax = Tmax
            step_wall = comm.allreduce(time.perf_counter() - step_tic, op=MPI.MAX)

            if rank==0:
                writer.writerow([
                    step,t,phase,dt_this,int(is_heating),x_mid,Tmin,Tmax,Tmax-T_INF,
                    nit,retried,stored,qlaser_FEM,qlaser_exact,qcon,qra,qbottom,
                    balance,relative_balance,fraction_hi,fraction_s,fraction_l,
                    liquid_indicator_mm3,step_wall
                ])
                csv_file.flush()
                if step==1 or step%5==0 or step in snapshot_steps or (not is_heating and prev_t<=args.laser_off_time+1e-11):
                    print(f"[STEP {step:3d}/{nsteps}] {phase} t={t:.3f}s "
                          f"Tmax={Tmax:.2f}K excess={Tmax-T_INF:.2f}K "
                          f"Tmin={Tmin:.2f}K Newton={nit} qin={qlaser_FEM:.3f}W "
                          f"Vliq_ind={liquid_indicator_mm3:.8g}mm3 "
                          f"balance_rel={relative_balance:.2e} wall={step_wall:.2f}s",
                          flush=True)
                if Tmax>PRIMARY_TABLE_MAX_K and not first_property_warning:
                    print(f"[PROPERTY LIMIT] Tmax exceeds Mills/Nain table "
                          f"{PRIMARY_TABLE_MAX_K:g}K; high-T bridged Pichler "
                          "values are in use",flush=True)
                    first_property_warning=True
                if Tmax>=SOLIDUS_K and not first_solidus_warning:
                    print("[SOLIDUS CAUTION] Tmax is in nominal melting range, but "
                          "this is a SENSIBLE-ONLY thermal benchmark (no latent heat)",flush=True)
                    first_solidus_warning=True
                if Tmax>=LIQUIDUS_K and not first_liquidus_warning:
                    print("[LIQUIDUS CAUTION] Some nodes exceed liquidus; "
                          "solid-only elastoplastic mechanics is not physically valid there",flush=True)
                    first_liquidus_warning=True
                if laser_discretization_rel>0.03 and (step==1 or step%5==0):
                    print(f"[QUADRATURE WARNING] Laser FEM vs analytic power mismatch "
                          f"{100*laser_discretization_rel:.2f}%",flush=True)
                if relative_balance>1e-4 and (step==1 or step%5==0):
                    print(f"[ENERGY WARNING] internal discrete residual "
                          f"{relative_balance:.2e}",flush=True)

            # Save the temperature field for subsequent mechanical analysis.
            xdmf.write_function(T, t)
            write_probe_rowset(step, t, T)
            if rank==0:
                time_writer.writerow([step, t, dt_this, phase, int(is_heating)])
                if step%10==0 or step==nsteps:
                    for fh in probe_files.values():
                        fh.flush()
                    time_file.flush()
            if (step in snapshot_steps) and not args.no_plots:
                draw_top_temperature(t)
            # Update the previous state for the next increment.
            prev_stored = stored
            T_old.x.array[:] = T.x.array[:]
            T_old.x.scatter_forward()
            if not is_heating and args.cool_stop_excess_K>0.0:
                # Check both temperature extrema when early stopping is enabled.
                max_abs_excess = max(abs(Tmax-T_INF),abs(Tmin-T_INF))
                cool_consecutive = (cool_consecutive+1 if max_abs_excess <= args.cool_stop_excess_K else 0)
                if cool_consecutive >= args.cool_stop_consecutive:
                    cooling_met=True
                    if rank==0:
                        print(f"[COOLING COMPLETE] max |T-Tambient| <= {args.cool_stop_excess_K:g}K "
                              f"for {args.cool_stop_consecutive} consecutive levels; "
                              f"stop at t={t:.4f}s",flush=True)
                    break
        completed = True
    ## 13. Final diagnostics and output audit
    finally:
        xdmf.close()
        if csv_file is not None:
            csv_file.close()
        for fh in probe_files.values():
            if fh is not None:
                fh.close()
        if time_file is not None:
            time_file.close()
        elapsed = comm.allreduce(time.perf_counter() - start_full_run_wall, op=MPI.MAX)
        march_elapsed = comm.allreduce(time.perf_counter() - tic, op=MPI.MAX)
        if rank == 0:
            # Record final temperatures, convergence diagnostics and runtime.
            metadata.update({
                "status":"completed" if completed else "incomplete_or_failed",
                "elapsed_wall_s":elapsed,"time_marching_wall_s":march_elapsed,
                "overall_Tmax_K":float(overall_Tmax),
                "final_Tmax_K":float(last_Tmax),"actual_t_end_s":float(last_time),
                "completed_steps":int(last_step),"cooling_threshold_met":bool(cooling_met),
                "cooling_excess_K_at_end":float(last_Tmax-T_INF),
                "cooling_max_absolute_deviation_K_at_end":float(max(abs(last_Tmax-T_INF),abs(Tmin-T_INF))),
                "worst_relative_discrete_energy_imbalance":worst_energy_rel,
                "worst_relative_laser_flux_quadrature_difference":worst_laser_rel,
                "primary_table_exceeded":bool(overall_Tmax>PRIMARY_TABLE_MAX_K),
                "property_range_exceeded":bool(overall_Tmax>PROPERTY_MAX_K),
                "max_liquid_indicator_mm3":float(max_liquid_indicator_mm3),
                "latent_heat_rerun_triggered_by_quadrature_indicator":bool(max_liquid_indicator_mm3>1e-3),
                "solidus_exceeded":bool(overall_Tmax>=SOLIDUS_K),
                "liquidus_exceeded":bool(overall_Tmax>=LIQUIDUS_K),
                "max_quadrature_liquidus_fraction":float(max_liquidus_fraction),
                "newton_damped_retries":int(damped_retries)
            })
            (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            print(f"[WALL CLOCK] Total elapsed = {elapsed:.3f} seconds "
                  f"= {elapsed/60:.3f} minutes = {elapsed/3600:.3f} hours "
                  f"({comm.size} MPI ranks)",flush=True)
            if abs(args.t_end - 12.0) < 1e-10:
                excess12 = max(abs(last_Tmax-T_INF),abs(Tmin-T_INF))
                print(f"[HORIZON GATE] At 12 s, max |T-298 K| = {excess12:.6f} K; "
                      f"2-K criterion {'PASSED' if excess12<=2 else 'FAILED: extend every run to 15 s'}.",flush=True)
            print(f"[LIQUID INDICATOR] max int(f_l)dV = {max_liquid_indicator_mm3:.9g} mm3; "
                  f"rerun-latent screening threshold=1e-3 mm3 "
                  f"({'EXCEEDED' if max_liquid_indicator_mm3>1e-3 else 'not exceeded'}). "
                  "This is not a physically validated melt volume.",flush=True)
            print(f"[FINISH] {metadata['status']} in {elapsed/60:.2f} min; "
                  f"actual t={last_time:.4f}s ({last_step}/{nsteps} steps), "
                  f"overall Tmax={overall_Tmax:.3f}K, final Tmax={last_Tmax:.3f}K, "
                  f"cool threshold met={cooling_met}, damped retries={damped_retries}, "
                  f"max energy residual={worst_energy_rel:.2e}",flush=True)
            if last_time>=args.t_end-1e-9 and args.cool_stop_excess_K==0:
                print(f"[FIXED HORIZON] Reached t={last_time:g}s, "
                      f"Tmax-Tambient={last_Tmax-T_INF:.3f}K; "
                      "adaptive stop disabled for convergence comparisons", flush=True)
            elif not cooling_met and last_time>=args.t_end-1e-9:
                print(f"[COOLING THRESHOLD NOT MET] At t={last_time:g}s, "
                      f"Tmax-Tambient={last_Tmax-T_INF:.3f}K", flush=True)
            print(f"[OUTPUT] {out}", flush=True)

    # Verify the saved outputs after all MPI ranks have closed their files.
    if completed:
        comm.barrier()
        problem = None
        if rank == 0:
            try:
                print("[AUDIT] Verifying saved diagnostics, probes and XDMF/HDF5...", flush=True)
                audit_saved_output(out)
            except Exception as exc:
                problem = f"Integrated output audit failed: {type(exc).__name__}: {exc}"
                print(f"[AUDIT FAIL] {problem}", flush=True)
        problem = comm.bcast(problem, root=0)
        if problem is not None:
            raise RuntimeError(problem)


if __name__ == "__main__":
    # Check an existing simulation without rerunning the solver.
    # Usage: python thermal_fem.py --check FEM2
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        if len(sys.argv) != 3:
            raise SystemExit("Usage: python thermal_fem.py --check OUTPUT_DIRECTORY")
        if MPI.COMM_WORLD.size != 1:
            raise SystemExit("Run --check on one MPI rank (without mpirun)")
        audit_saved_output(sys.argv[2])
    else:
        main()
