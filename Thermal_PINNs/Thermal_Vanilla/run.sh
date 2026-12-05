#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

## Run all seven seeds
if [[ "${1:-}" == "--all" ]]; then
    shift

    for seed in 101 202 303 404 505 606 707; do
        echo "Training seed ${seed}"
        python -u thermal_vanilla_train.py --seed "$seed" "$@"
    done

## Run a single seed
else
    python -u thermal_vanilla_train.py "$@"
fi