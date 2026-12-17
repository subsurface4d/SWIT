# =====================================================================
# SWIT container images — two independent final stages.
#
# GPU image (default target; CUDA 12.4 runtime + torch cu124 wheels):
#   docker build -t swit .
#   docker run --gpus all -v $PWD:/work -w /work swit run config.yaml --task inversion
#
# Slim CPU image (CI / tutorials; torch CPU wheels):
#   docker build --target cpu -t swit:cpu .
#   docker run -v $PWD:/work -w /work swit:cpu check -c config.yaml
#
# The entrypoint is the `swit` CLI in both images; override with
# `--entrypoint` for a shell. Build context is kept small by
# .dockerignore.
# =====================================================================

# ---------------------------------------------------------------------
# Stage 1: slim CPU image for CI and tutorials
#   docker build --target cpu -t swit:cpu .
# ---------------------------------------------------------------------
FROM python:3.11-slim AS cpu

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# deepwave JIT needs a compiler; keep the rest slim
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ninja-build git \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch wheels (much smaller than the CUDA build)
RUN python3 -m pip install torch \
        --index-url https://download.pytorch.org/whl/cpu

WORKDIR /opt/swit
COPY . .
RUN python3 -m pip install ".[dev]"

ENTRYPOINT ["swit"]
CMD ["--help"]

# ---------------------------------------------------------------------
# Stage 2 (default): GPU runtime
# ---------------------------------------------------------------------
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS gpu

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# python 3.11 + build tooling (deepwave JIT-compiles its extension)
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-dev python3.11-venv \
        build-essential ninja-build git \
    && rm -rf /var/lib/apt/lists/* \
    && python3.11 -m ensurepip --upgrade \
    && python3.11 -m pip install --upgrade pip \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python3 \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python

# torch first, from the CUDA 12.4 wheel index (keeps layers cacheable)
RUN python3 -m pip install torch \
        --index-url https://download.pytorch.org/whl/cu124

WORKDIR /opt/swit
COPY . .
RUN python3 -m pip install "."

ENTRYPOINT ["swit"]
CMD ["--help"]
