#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."

if [[ "${1:-}" == "--all" ]]; then
    shift
    for arg in "$@"; do
        case "$arg" in
            --seed|--seed=*) echo "Do not specify --seed with --all" >&2; exit 2 ;;
        esac
    done
    for seed in 0 1 2 3 4 5 6; do
        python -B "$HERE/mechanics_vanilla_train.py" --seed "$seed" "$@"
    done
else
    python -B "$HERE/mechanics_vanilla_train.py" "$@"
fi
