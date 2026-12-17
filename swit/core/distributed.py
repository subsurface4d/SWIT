"""torch.distributed primitives for multi-process shot sharding.

Lives in ``core`` so ``Problem.value_and_grad`` can all-reduce without a
lower layer importing upward. Every function is a no-op or identity when
``torch.distributed`` is uninitialized, so single-process code paths never
branch on world size.

The scheme: ``torchrun`` launches one process per GPU; each rank evaluates
its static shot shard and all-reduces ``(J, m.grad)``; every rank then
runs the identical deterministic optimizer step on the identical reduced
values — models stay in sync with no per-iteration broadcast. That
lockstep invariant is verified cheaply by :func:`assert_in_sync`, and
rank-0 control decisions ride :func:`broadcast_object`.
"""

from __future__ import annotations

import math
import os
from datetime import timedelta
from typing import Any

import torch

from swit.core import runtime

__all__ = [
    "AllReduceSum",
    "all_reduce_",
    "all_reduce_scalar",
    "assert_in_sync",
    "barrier",
    "broadcast_object",
    "init",
    "is_available",
    "is_main",
    "rank",
    "shard_shots",
    "teardown",
    "world_size",
]


def _dist():
    import torch.distributed as dist

    return dist


def is_available() -> bool:
    """True when a process group is initialized (torchrun run)."""
    try:
        dist = _dist()
    except ImportError:  # pragma: no cover
        return False
    return dist.is_available() and dist.is_initialized()


def _cuda_wanted() -> bool:
    """CUDA usable *and* not overridden by an explicit CPU runtime device.

    Honors ``device: cpu`` in the config (the CLI sets the runtime device
    before :func:`init` runs): a CPU run on a CUDA-capable node gets gloo
    over CPU tensors instead of being silently forced onto NCCL/GPU.
    """
    if not torch.cuda.is_available():
        return False
    return runtime.get_device().type == "cuda"


def _local_rank() -> int:
    """``LOCAL_RANK`` from the environment, loudly defaulting to 0.

    torchrun always exports it; a custom launcher (e.g. bare ``srun``)
    that sets only ``RANK``/``WORLD_SIZE`` would silently pin every
    process on a node to GPU 0 — warn so that misconfiguration is
    visible.
    """
    if "LOCAL_RANK" not in os.environ:
        runtime.logger.warning(
            "RANK/WORLD_SIZE are set but LOCAL_RANK is not (non-torchrun "
            "launcher?) — defaulting to GPU 0, so every rank on this node "
            "will share cuda:0; export LOCAL_RANK per process or launch "
            "with torchrun"
        )
    return int(os.environ.get("LOCAL_RANK", 0))


def _pin_local_gpu() -> None:
    """Pin this process to GPU ``LOCAL_RANK`` and align the runtime device.

    Warns when the pin overrides an explicitly configured *indexed* CUDA
    device (e.g. ``device: cuda:2`` in the config) — under torchrun the
    launcher's placement wins, but silently ignoring the config would be
    confusing.
    """
    local_rank = _local_rank()
    dev = runtime.get_device()
    if dev.type == "cuda" and dev.index is not None and dev.index != local_rank:
        runtime.logger.warning(
            "configured device %s is overridden to cuda:%d under torchrun "
            "(LOCAL_RANK decides per-process GPU placement)",
            dev,
            local_rank,
        )
    torch.cuda.set_device(local_rank)
    runtime.set_device(f"cuda:{local_rank}")


def _warn_heterogeneous(dist: Any, backend: str) -> None:
    """Warn (on every init) when ranks run on different GPU models.

    The no-broadcast lockstep design assumes locally recomputed steps
    are bitwise-identical on every rank; heterogeneous GPUs can break
    that silently. Runs one ``all_gather_object`` (all ranks call this
    inside :func:`init`, so the collective is aligned).
    """
    if "nccl" not in backend or dist.get_world_size() < 2:
        return
    names: list[str | None] = [None] * dist.get_world_size()
    dist.all_gather_object(names, torch.cuda.get_device_name())
    kinds = sorted({n for n in names if n})
    if len(kinds) > 1 and dist.get_rank() == 0:
        runtime.logger.warning(
            "heterogeneous GPUs across ranks (%s): the no-broadcast "
            "lockstep design assumes bitwise-identical arithmetic on "
            "every rank — locally recomputed steps may drift; "
            "assert_in_sync() will abort the run if they do",
            ", ".join(kinds),
        )


def init(backend: str | None = None) -> int:
    """Initialize the process group from torchrun environment variables.

    Selects NCCL when CUDA is available and the runtime device is not an
    explicit CPU override (pinning this process to device
    ``LOCAL_RANK``), gloo otherwise. No-op (returns rank 0) when not
    launched under torchrun. The collective timeout defaults to 30
    minutes and can be tuned via the ``SWIT_DIST_TIMEOUT_MIN``
    environment variable (a wedged rank then fails the job instead of
    hanging it indefinitely).

    Parameters
    ----------
    backend : str, optional
        Override the backend ("nccl" or "gloo").

    Returns
    -------
    int
        This process's rank (0 in single-process runs).
    """
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return 0
    dist = _dist()
    if dist.is_initialized():
        # Externally initialized process group (e.g. an outer framework):
        # still pin this process to its LOCAL_RANK device, or every rank
        # lazily resolves the runtime default to cuda:0.
        if _cuda_wanted():
            _pin_local_gpu()
        return dist.get_rank()
    if backend is None:
        backend = "nccl" if _cuda_wanted() else "gloo"
    # Pin whenever this process will drive a GPU — also for an explicitly
    # passed non-NCCL backend (e.g. gloo over CUDA tensors) and for
    # composite backend strings, which the previous `== "nccl"` test
    # would silently skip.
    if torch.cuda.is_available() and ("nccl" in backend or _cuda_wanted()):
        _pin_local_gpu()
    raw_timeout = os.environ.get("SWIT_DIST_TIMEOUT_MIN", "30")
    try:
        timeout = timedelta(minutes=float(raw_timeout))
    except (ValueError, OverflowError):
        raise ValueError(
            f"SWIT_DIST_TIMEOUT_MIN must be a number of minutes, got {raw_timeout!r}"
        ) from None
    dist.init_process_group(backend=backend, timeout=timeout)
    runtime.logger.info(
        "distributed: rank %d/%d (%s)",
        dist.get_rank(),
        dist.get_world_size(),
        backend,
    )
    _warn_heterogeneous(dist, backend)
    return dist.get_rank()


def teardown() -> None:
    """Destroy the process group (no-op when uninitialized)."""
    if is_available():
        _dist().destroy_process_group()


def world_size() -> int:
    """Number of ranks (1 when uninitialized)."""
    return _dist().get_world_size() if is_available() else 1


def rank() -> int:
    """This process's rank (0 when uninitialized)."""
    return _dist().get_rank() if is_available() else 0


def is_main() -> bool:
    """True on rank 0 — the guard for logging / saving / QC."""
    return rank() == 0


def shard_shots(nsrc: int) -> list[int]:
    """Round-robin shot indices for this rank (static, balanced).

    Returns ``list(range(nsrc))`` when uninitialized, so single-process
    paths see every shot.
    """
    if not is_available():
        return list(range(nsrc))
    return list(range(rank(), nsrc, world_size()))


def all_reduce_(*tensors: torch.Tensor) -> None:
    """SUM-reduce tensors across ranks, in place (no-op single-process)."""
    if not is_available():
        return
    dist = _dist()
    for t in tensors:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)


def all_reduce_scalar(value: float) -> float:
    """SUM-reduce a python scalar across ranks."""
    if not is_available():
        return value
    t = torch.as_tensor([value], dtype=torch.float64)
    if _dist().get_backend() == "nccl":  # pragma: no cover — GPU path
        t = t.cuda()
    all_reduce_(t)
    return float(t.item())


def barrier() -> None:
    """Synchronize all ranks (no-op single-process)."""
    if is_available():
        _dist().barrier()


def broadcast_object(obj: Any, src: int = 0) -> Any:
    """Broadcast a small picklable object from ``src`` to every rank.

    Returns ``obj`` unchanged when uninitialized. Serves rank-0 control
    decisions and arrays that must be identical everywhere (e.g. a
    re-estimated wavelet), so per-rank filesystem views (e.g. NFS
    attribute-cache lag over files rank 0 wrote) can never split the ranks
    across different code paths with mismatched collective schedules.

    Parameters
    ----------
    obj : Any
        The value to broadcast; only ``src``'s value is used, other
        ranks' arguments are ignored.
    src : int, optional
        Source rank (default 0).

    Returns
    -------
    Any
        ``src``'s ``obj`` on every rank.
    """
    if not is_available():
        return obj
    dist = _dist()
    buf: list[Any] = [obj if dist.get_rank() == src else None]
    dist.broadcast_object_list(buf, src=src)
    return buf[0]


def assert_in_sync(t: torch.Tensor, label: str = "model") -> None:
    """Abort when ``t`` is no longer identical across ranks.

    Cheap drift detector for the no-broadcast lockstep design: every
    rank contributes ``float64(t.sum())`` and the MIN/MAX across ranks
    are compared (one tiny all-reduce). A mismatch means locally
    recomputed state has drifted — nondeterministic kernels,
    heterogeneous GPUs, mismatched library versions — and the SUM-reduce
    of shard gradients would silently mix different models from here on,
    so the run aborts loudly on every rank instead.

    Call it only at points every rank reaches together (e.g. accepted
    optimizer iterates), never inside rank-conditional code. No-op
    single-process. NaN handling: a NaN sum is tracked through separate
    finite 0/1 flags (NCCL's MAX follows ``fmax`` semantics, which can
    silently absorb a single rank's NaN) — NaN on *some* ranks is drift
    and raises; NaN on *every* rank is in sync and returns (the driver's
    own non-finite handling owns that case).
    """
    if not is_available():
        return
    dist = _dist()
    s = float(t.detach().sum())
    bad = 1.0 if math.isnan(s) else 0.0
    # MAX-reduce of [s, -s, bad, -bad] yields max(s), -min(s), any-NaN,
    # -all-NaN in one collective; the flags are finite so MAX is exact
    # for them even when s itself is NaN on some ranks.
    probe = torch.tensor([s, -s, bad, -bad], dtype=torch.float64)
    if dist.get_backend() == "nccl":  # pragma: no cover — GPU path
        probe = probe.cuda()
    dist.all_reduce(probe, op=dist.ReduceOp.MAX)
    smax, smin = float(probe[0]), -float(probe[1])
    nan_any, nan_all = float(probe[2]) > 0.0, -float(probe[3]) > 0.0
    if nan_any:
        if nan_all:
            return
        raise RuntimeError(
            f"rank {rank()}: {label} drifted across ranks — its sum is "
            "NaN on some ranks but finite on others; ranks are no longer "
            "in lockstep (check for nondeterministic kernels, "
            "heterogeneous GPUs, or mismatched torch/CUDA versions)"
        )
    if smax != smin:
        raise RuntimeError(
            f"rank {rank()}: {label} drifted across ranks (sum spans "
            f"[{smin!r}, {smax!r}]) — ranks are no longer in lockstep; "
            "check for nondeterministic kernels, heterogeneous GPUs, or "
            "mismatched torch/CUDA versions across ranks"
        )


class AllReduceSum(torch.autograd.Function):
    """Differentiable SUM all-reduce of a scalar/tensor.

    Forward sums the value across ranks; backward passes the (identical)
    upstream gradient through to the local subgraph. Used by
    ``Problem.log_prob`` so Bayesian potentials see the global misfit
    while each rank backpropagates only its own shard — the caller (or a
    gradient hook installed by ``solver.bayes``) all-reduces parameter
    gradients afterwards.
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        if not is_available():
            return x
        y = x.clone()
        all_reduce_(y)
        return y

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:
        return grad
