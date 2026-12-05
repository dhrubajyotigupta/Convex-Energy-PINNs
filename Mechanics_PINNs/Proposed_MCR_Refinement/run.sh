#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -B mcr_refinement.py "$@"
