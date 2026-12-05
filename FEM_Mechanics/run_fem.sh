#!/usr/bin/env bash
set -euo pipefail

## 1. Input configuration
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -eq 0 || "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "Usage: bash run_fem.sh CASE [--resume] [OUTPUT_ROOT] [THERMAL_DIR]"
    echo "Available cases: P2_80_I1 P2_80_I1_FULL P2_120_I1 P2_120_I2 smoke smoke-full"
    exit 0
fi

run="$1"
shift

resume=false

if [[ "${1:-}" == "--resume" ]]; then
    resume=true
    shift
fi

if [[ $# -gt 2 ]]; then
    echo "Too many arguments."
    exit 1
fi

output_root="${1:-${script_dir}/../_local_runs/mechanical_fem}"
thermal_dir="${2:-${script_dir}/../_local_runs/thermal_fem/FEM7}"

case "$run" in
    P2_80_I1|P2_80_I1_FULL|P2_120_I1|P2_120_I2) ;;
    smoke|smoke-full) ;;
    *)
        echo "Unknown FEM configuration: $run"
        exit 1
        ;;
esac

## 2. Output directory
mkdir -p "$output_root"
out="${output_root}/${run}"

# Protect existing simulation results.
if [[ "$resume" == true ]]; then
    if [[ "$run" == "smoke" || "$run" == "smoke-full" ]]; then
        echo "Resume is only supported for production simulations."
        exit 1
    fi

    if [[ ! -f "$out/checkpoint.h5" ]]; then
        echo "Checkpoint not found: $out/checkpoint.h5"
        exit 1
    fi
else
    if [[ -e "$out" || -L "$out" ]]; then
        echo "Output directory already exists: $out"
        exit 1
    fi
fi

# Check the prescribed thermal history directory.
if [[ ! -d "$thermal_dir" ]]; then
    echo "Thermal reference directory not found: $thermal_dir"
    exit 1
fi

# Use one computational thread by default.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-1}"

## 3. Smoke tests
if [[ "$run" == "smoke" || "$run" == "smoke-full" ]]; then
    python -u "$script_dir/mechanical_verification.py" \
        "--$run" \
        --thermal-dir "$thermal_dir" \
        --output "$out"
    exit 0
fi

## 4. Mechanical FEM simulation
echo "Running $run"
echo "Thermal reference: $thermal_dir"
echo "Output directory: $out"

args=(
    --run "$run"
    --thermal-dir "$thermal_dir"
    --output "$out"
    --checkpoint-every 10
    --release-stages 20
)

if [[ "$resume" == true ]]; then
    args+=(--resume)
fi

python -u "$script_dir/mechanical_fem.py" "${args[@]}"

## 5. Output verification
python -u "$script_dir/mechanical_verification.py" \
    --validate-run "$run" \
    --run-dir "$out"

echo "Simulation and output verification completed: $run"