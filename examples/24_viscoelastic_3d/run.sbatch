#!/bin/bash
#SBATCH --job-name=visco3d
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Regional 3-D viscoelastic modeling (examples/25_viscoelastic_3d).
#
# CPU-only variant: drop --gpus, use -p normal, and raise --time to 02:00:00.
# Everything the run writes goes next to the script (figures/, outputs/) —
# if you point those at $HOME-backed storage for a bigger sweep, move them
# to $SCRATCH instead.

set -euo pipefail

# Do NOT `ml purge` here: the SWIT stack is the cluster's own module builds
# (torch, scipy, h5py) rather than a self-contained venv, and purging drops
# the OpenBLAS that scipy links against.
ml load python/3.12.1 py-numpy/1.26.3_py312 py-scipy/1.12.0_py312
ml load py-pytorch/2.4.1_py312 py-h5py/3.10.0_py312

# keep package caches off $HOME
export PIP_CACHE_DIR="${SCRATCH}/.cache/pip"
export XDG_CACHE_DIR="${SCRATCH}/.cache"

cd "${SLURM_SUBMIT_DIR}"
python3 run.py
