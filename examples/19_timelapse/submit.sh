#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

export SWIT_NPROC=4
python3 00_run_all.py "$@"
