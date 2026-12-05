#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ "${1:-}" == "--all" ]]; then
    shift
    for seed in 0 1 2 3 4 5 6; do
        python -B mechanics_energy_train.py --seed "$seed" "$@"
    done
else
    python -B mechanics_energy_train.py "$@"
fi
