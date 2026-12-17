r"""Spectral-element assembly and time-march helpers (torch).

The element gather/scatter that moves fields between the global node vector and
the per-element GLL layout, and the chunked, gradient-checkpointed driver that
runs the explicit Newmark march. The physical-gradient contraction and its
weak-form transpose are element kernels defined alongside each propagator's
physics.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable

import torch
from torch.utils.checkpoint import checkpoint

# torch <= 2.4's own checkpoint implementation calls the deprecated
# ``torch.cpu.amp.autocast``, so the FutureWarning fires once per segment
# per backward and reports nothing actionable about this code. Filtered
# by exact message, so a genuine deprecation from our own call sites is
# still reported. ``viscoelastic`` imports ``checkpoint`` from here to
# pick the filter up as well.
warnings.filterwarnings(
    "ignore",
    message=r".*torch\.cpu\.amp\.autocast.*",
    category=FutureWarning,
)

__all__ = ["gather", "run_march", "scatter_add"]


def gather(field: torch.Tensor, ibool: torch.Tensor) -> torch.Tensor:
    """Global ``(B, C, n_nodes)`` -> element-local ``(B, C, E, *p1)``.

    Pure advanced indexing; its autograd adjoint is exactly ``scatter_add``.
    The ``ibool`` shape sets the per-element node layout.
    """
    return field[..., ibool]


def scatter_add(
    local: torch.Tensor, like: torch.Tensor, ibool_flat: torch.Tensor
) -> torch.Tensor:
    """Assemble element contributions back onto shared global nodes.

    ``local`` is ``(B, C, E, *p1)``; it is flattened over the element/GLL axes
    and ``index_add``-ed onto a zero tensor shaped like ``like``
    (``(B, C, n_nodes)``). Adjoint of :func:`gather`.
    """
    out = torch.zeros_like(like)
    out.index_add_(2, ibool_flat, local.reshape(*local.shape[:2], -1))
    return out


def run_march(
    march_fn: Callable,
    nt: int,
    segments: int,
    u_prev: torch.Tensor,
    u_cur: torch.Tensor,
    w: torch.Tensor,
    march_in,
    *,
    offload: bool = False,
) -> torch.Tensor:
    """Run the explicit march, optionally split into checkpointed time chunks.

    ``march_fn(it0, it1, u_prev, u_cur, w, march_in) -> (u_prev, u_cur, samples)``
    advances ``[it0, it1)`` and returns the recorded samples with time last.
    With ``segments <= 0`` the whole march runs in one call (full tape); with
    ``segments > 0`` it is divided into ``segments`` equal chunks wrapped in
    non-reentrant :func:`torch.utils.checkpoint.checkpoint` (nested tensors in
    ``march_in`` get gradients precisely *because* the call is non-reentrant —
    do not flip ``use_reentrant``), so only chunk boundaries and traces stay
    resident and each interior is recomputed once in backward. The chunked path
    runs the *same operations in the same order* as the plain one: results are
    bitwise identical on CPU, and identical up to floating-point reduction
    order on CUDA (the assembly ``index_add_`` uses atomic adds, so summation
    order — and the last ulp — can vary between runs).

    With ``offload=True`` (chunked path on an accelerator only) the
    chunk-boundary wavefield states are staged through host memory: the
    device-to-host move happens *inside* each checkpointed call, so between
    forward and backward only CPU copies of the boundaries stay alive — with
    non-reentrant checkpointing the boundaries are held as the recompute
    closure's inputs, which plain ``save_on_cpu`` hooks would *not* catch.
    Costs one D2H + one H2D transfer of the state per chunk (forward and
    again in backward); results are unchanged.
    """
    if segments <= 0:
        _, _, data = march_fn(0, nt, u_prev, u_cur, w, march_in)
        return data
    device = u_cur.device
    fn = march_fn
    if offload and device.type != "cpu":

        def fn(it0, it1, up, uc, w_, c_):
            up_o, uc_o, part = march_fn(
                it0,
                it1,
                up.to(device, non_blocking=True),
                uc.to(device, non_blocking=True),
                w_,
                c_,
            )
            return up_o.to("cpu"), uc_o.to("cpu"), part

        u_prev, u_cur = u_prev.cpu(), u_cur.cpu()
    edges = [nt * k // segments for k in range(segments + 1)]
    chunks = []
    for it0, it1 in itertools.pairwise(edges):
        if it1 == it0:
            continue
        u_prev, u_cur, part = checkpoint(
            fn,
            it0,
            it1,
            u_prev,
            u_cur,
            w,
            march_in,
            use_reentrant=False,
            preserve_rng_state=False,
        )
        chunks.append(part)
    return torch.cat(chunks, dim=-1)
