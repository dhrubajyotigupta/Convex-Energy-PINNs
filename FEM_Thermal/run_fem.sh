#!/usr/bin/env bash
set -euo pipefail

## 1. Input configuration
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
output_root="${2:-${script_dir}/../_local_runs/thermal_fem}"

if [[ $# -eq 0 || "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "Usage: bash run_fem.sh CASE [OUTPUT_ROOT]"
    echo "Available cases: FEM1 FEM2 FEM3 FEM4 FEM5 FEM6 FEM7 FEM2_Q8 smoke"
    exit 0
fi

if [[ $# -gt 2 ]]; then
    echo "Too many arguments. Use bash run_fem.sh CASE [OUTPUT_ROOT]"
    exit 1
fi

run="$1"
quad=4

case "$run" in
    FEM1) mesh=M1; time_grid=T1 ;;
    FEM2) mesh=M1; time_grid=T2 ;;
    FEM3) mesh=M1; time_grid=T3 ;;
    FEM4) mesh=M2; time_grid=T1 ;;
    FEM5) mesh=M2; time_grid=T2 ;;
    FEM6) mesh=M2; time_grid=T3 ;;
    FEM7) mesh=M3; time_grid=T2 ;;
    FEM2_Q8) mesh=M1; time_grid=T2; quad=8 ;;
    smoke) ;;
    *)
        echo "Unknown FEM configuration: $run"
        exit 1
        ;;
esac

## 2. Output directory
mkdir -p "$output_root"
out="${output_root}/${run}"

# Protect existing simulation results.
if [[ -e "$out" || -L "$out" ]]; then
    echo "Output directory already exists: $out"
    exit 1
fi

# Use one computational thread by default.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-1}"

## 3. Smoke test
if [[ "$run" == "smoke" ]]; then
    python -u "$script_dir/thermal_fem.py" \
        --smoke \
        --no-plots \
        --out "$out"
    exit 0
fi

## 4. Spatial discretization
case "$mesh" in
    M1) nx=80; ny=20; nz=12 ;;
    M2) nx=160; ny=40; nz=24 ;;
    M3) nx=320; ny=80; nz=48 ;;
esac

## 5. Temporal discretization
# Time increments in seconds for heating and three cooling stages.
case "$time_grid" in
    T1)
        dt=0.025
        dt_early=0.025
        dt_mid=0.1
        dt_late=0.2
        ;;
    T2)
        dt=0.0125
        dt_early=0.0125
        dt_mid=0.05
        dt_late=0.1
        ;;
    T3)
        dt=0.00625
        dt_early=0.00625
        dt_mid=0.025
        dt_late=0.05
        ;;
esac

## 6. Thermal FEM simulation
echo "Running $run ($mesh, $time_grid, quadrature degree $quad)"
echo "Output directory: $out"

python -u "$script_dir/thermal_fem.py" \
    --nx "$nx" \
    --ny "$ny" \
    --nz "$nz" \
    --dt "$dt" \
    --dt-cool-early "$dt_early" \
    --dt-cool-mid "$dt_mid" \
    --dt-cool "$dt_late" \
    --laser-off-time 3.0 \
    --cool-early-duration 0.5 \
    --cool-mid-end 5.0 \
    --t-end 12.0 \
    --cool-stop-excess-K 0 \
    --laser-time average \
    --quad-degree "$quad" \
    --no-plots \
    --out "$out"

echo "Simulation and output audit completed: $run"