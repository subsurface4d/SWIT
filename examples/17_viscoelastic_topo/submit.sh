#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

torchrun --standalone --nproc_per_node=4 01_run.py "$@"
