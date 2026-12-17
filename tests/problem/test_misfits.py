"""Contract, gradient, and regression tests for ``swit.problem.misfits``.

Covers the uniform misfit contract (identity zero, mask semantics,
mean/sum/none reduction consistency, registry lookup), finite-difference
vs autograd gradients for the differentiable misfits, the CC adjoint's
mean-reduction ``1/N`` scaling (with a descent-direction check), the GC
old-vs-new formula equivalence, and W2's monotone growth with time shift
(the cycle-skip-robustness property).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from swit.problem.misfits import (
    CC,
    DD,
    GC,
    L1,
    L2,
    W2,
    Envelope,
    Phase,
    get,
)

# ---------------------------------------------------------------------------
# Helpers and shared data
# ---------------------------------------------------------------------------
SHAPE = (2, 3, 4, 48)  # (ncomp, nsrc, nrec, nt)
NT = SHAPE[-1]


def _smooth(seed: int, shape: tuple = SHAPE) -> torch.Tensor:
    """Smooth random float64 data (integrated white noise)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g, dtype=torch.float64)
    return torch.cumsum(x, dim=-1) * 0.1


def _ricker(t0: float, nt: int = 200, f: float = 0.04) -> torch.Tensor:
    """Ricker-like pulse centered at sample ``t0`` (float64, unit shape)."""
    t = torch.arange(nt, dtype=torch.float64)
    a = (np.pi * f) ** 2 * (t - t0) ** 2
    return (1 - 2 * a) * torch.exp(-a)


def _fd_vs_ad(misfit, syn, obs, h=1e-6, seed=1):
    """(autograd, finite-difference) directional derivatives along one v."""
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(syn.shape, generator=g, dtype=syn.dtype)
    v = v / v.norm()
    x = syn.clone().requires_grad_(True)
    misfit(x, obs).backward()
    ad = float((x.grad * v).sum())
    fd = (float(misfit(syn + h * v, obs)) - float(misfit(syn - h * v, obs))) / (2 * h)
    return ad, fd


ALL_MISFITS = [
    pytest.param(L2(), id="l2"),
    pytest.param(L1(), id="l1"),
    pytest.param(GC(), id="gc"),
    pytest.param(CC(), id="cc"),
    pytest.param(W2(), id="w2-softplus"),
    pytest.param(W2("square"), id="w2-square"),
    pytest.param(W2("shift"), id="w2-shift"),
    pytest.param(W2("envelope"), id="w2-envelope"),
    pytest.param(Envelope(), id="envelope"),
    pytest.param(Envelope(log=True), id="envelope-log"),
    pytest.param(Phase(), id="phase"),
    pytest.param(DD(), id="dd"),
]

# Sample-wise misfits reduce over (slot, time); per-trace ones over slots.
PER_TRACE = (GC, CC, W2)


# ---------------------------------------------------------------------------
# Identity contract
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("misfit", ALL_MISFITS)
def test_identity_is_zero(misfit) -> None:
    """J(d, d) vanishes for every misfit."""
    d = _smooth(0)
    assert abs(float(misfit(d, d))) < 1e-14


# ---------------------------------------------------------------------------
# Finite-difference vs autograd gradients
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "misfit",
    [
        pytest.param(L2(), id="l2"),
        pytest.param(GC(), id="gc"),
        pytest.param(W2(), id="w2-softplus"),
        pytest.param(W2("square"), id="w2-square"),
        pytest.param(W2("shift"), id="w2-shift"),
        pytest.param(W2("envelope"), id="w2-envelope"),
        pytest.param(Envelope(), id="envelope"),
        pytest.param(Envelope(log=True), id="envelope-log"),
        pytest.param(Phase(), id="phase"),
        pytest.param(DD(), id="dd"),
    ],
)
def test_fd_gradient(misfit) -> None:
    """Autograd matches a central finite difference (float64)."""
    syn, obs = _smooth(0), _smooth(1)
    ad, fd = _fd_vs_ad(misfit, syn, obs)
    assert fd != 0.0
    assert ad == pytest.approx(fd, rel=1e-3)


def test_fd_gradient_l1() -> None:
    """L1 gradient (sign-based) away from the residual kink."""
    syn = _smooth(0)
    obs = syn + 0.5 + torch.rand(SHAPE, dtype=torch.float64)  # |r| >= 0.5
    ad, fd = _fd_vs_ad(L1(), syn, obs)
    assert ad == pytest.approx(fd, rel=1e-3)


# ---------------------------------------------------------------------------
# CC adjoint: mean/sum consistency and descent direction
# ---------------------------------------------------------------------------
def _cc_shifted_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Six Ricker traces, synthetic lagging observed by 5 samples."""
    nt = 128
    syn = torch.stack([_ricker(50 + 5 * k, nt=nt, f=0.05) for k in range(6)])
    obs = torch.stack([_ricker(45 + 5 * k, nt=nt, f=0.05) for k in range(6)])
    return syn.reshape(1, 2, 3, nt), obs.reshape(1, 2, 3, nt)


def test_cc_mean_sum_gradient_consistency() -> None:
    """Under 'mean' the adjoint carries 1/N: g_mean == g_sum / N.

    Regression for the missing mean-reduction scaling: the old adjoint
    returned the gradient of the *sum* for both reductions, making
    (J, g) inconsistent by a factor N in Wolfe line searches.
    """
    syn, obs = _cc_shifted_batch()
    cc = CC()

    x = syn.clone().requires_grad_(True)
    j_mean = cc._evaluate(x, obs, None, "mean")
    j_mean.backward()
    g_mean = x.grad.clone()

    x = syn.clone().requires_grad_(True)
    j_sum = cc._evaluate(x, obs, None, "sum")
    j_sum.backward()
    g_sum = x.grad.clone()

    n = int(np.prod(syn.shape[:-1]))
    assert float(g_sum.abs().max()) > 0  # nonzero lags -> nonzero adjoint
    assert float(j_mean.detach()) == pytest.approx(float(j_sum.detach()) / n)
    torch.testing.assert_close(g_mean, g_sum / n)


def test_cc_descent_direction() -> None:
    """A step along -g reduces the CC traveltime loss on shifted traces."""
    syn, obs = _cc_shifted_batch()
    cc = CC()
    x = syn.clone().requires_grad_(True)
    j0 = cc(x, obs)
    j0.backward()
    j1 = cc(syn - 10.0 * x.grad, obs)
    assert float(j0.detach()) > 0
    assert float(j1) < float(j0.detach())


def test_cc_none_reduction_backward_raises() -> None:
    """The hand-written adjoint refuses reduction='none'."""
    syn, obs = _cc_shifted_batch()
    x = syn.clone().requires_grad_(True)
    loss_map = CC()._evaluate(x, obs, None, "none")
    with pytest.raises(RuntimeError, match=r"mean.*sum"):
        loss_map.sum().backward()


# ---------------------------------------------------------------------------
# Mask semantics
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("misfit", ALL_MISFITS)
def test_masked_traces_contribute_zero(misfit) -> None:
    """J is invariant to arbitrary changes in masked-out traces."""
    syn, obs = _smooth(3), _smooth(4)
    mask = torch.ones(SHAPE[1], SHAPE[2])
    mask[1, 2] = 0.0
    mask[0, 0] = 0.0
    pert = syn.clone()
    pert[:, 1, 2] += 5.0 * _smooth(5)[:, 1, 2]
    pert[:, 0, 0] -= 3.0
    j_ref = float(misfit(syn, obs, mask=mask))
    j_pert = float(misfit(pert, obs, mask=mask))
    assert j_pert == pytest.approx(j_ref, rel=1e-12, abs=1e-12)


def test_l2_mask_keeps_denominator() -> None:
    """'mean' zeroes masked terms but keeps them in the denominator."""
    syn, obs = _smooth(6), _smooth(7)
    mask = torch.ones(SHAPE[1], SHAPE[2])
    mask[0, :] = 0.0
    live = mask.bool().expand(SHAPE[0], -1, -1)
    expected = ((syn - obs) ** 2 * live.unsqueeze(-1)).sum() / syn.numel()
    torch.testing.assert_close(L2()(syn, obs, mask=mask), expected)


def test_dd_pair_live_only_if_both_members_live() -> None:
    """Masking one receiver kills every pair containing it."""
    shape = (1, 2, 4, 32)
    g = torch.Generator().manual_seed(8)
    syn = torch.cumsum(torch.randn(shape, generator=g, dtype=torch.float64), -1)
    obs = torch.cumsum(torch.randn(shape, generator=g, dtype=torch.float64), -1)
    mask = torch.ones(2, 4)
    mask[:, 2] = 0.0  # kills adjacent pairs (1, 2) and (2, 3)
    r01 = (syn[..., 0, :] - syn[..., 1, :]) - (obs[..., 0, :] - obs[..., 1, :])
    npairs, nt = 3, shape[-1]
    expected = (r01**2).sum() / (shape[0] * shape[1] * npairs * nt)
    torch.testing.assert_close(DD()(syn, obs, mask=mask), expected)


# ---------------------------------------------------------------------------
# Reduction consistency
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("misfit", ALL_MISFITS)
def test_reduction_consistency(misfit) -> None:
    """'mean'/'sum'/'none' agree: mean == none.mean(), sum == N * mean."""
    syn, obs = _smooth(9), _smooth(10)
    j_mean = misfit(syn, obs)
    j_sum = misfit._evaluate(syn, obs, None, "sum")
    j_none = misfit.trace_map(syn, obs)
    torch.testing.assert_close(j_mean, j_none.mean())
    if isinstance(misfit, PER_TRACE):  # per-trace loss map
        torch.testing.assert_close(j_sum, j_none.sum())
    else:  # sample-wise: 'none' is the per-slot time-mean
        torch.testing.assert_close(j_sum, j_none.sum() * NT)


@pytest.mark.parametrize("misfit", ALL_MISFITS)
def test_trace_map_shape(misfit) -> None:
    """trace_map covers the trace grid (pair axis for DD)."""
    syn, obs = _smooth(11), _smooth(12)
    expected = (*SHAPE[:-2], SHAPE[-2] - 1) if isinstance(misfit, DD) else SHAPE[:-1]
    assert tuple(misfit.trace_map(syn, obs).shape) == expected


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def test_registry_resolves_every_name() -> None:
    expected = {
        "l2": L2,
        "l1": L1,
        "gc": GC,
        "cc": CC,
        "w2": W2,
        "envelope": Envelope,
        "phase": Phase,
        "dd": DD,
    }
    for name, cls in expected.items():
        assert get(name) is cls
        assert get(name.upper()) is cls  # case-insensitive


def test_registry_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="unknown misfit"):
        get("does-not-exist")


# ---------------------------------------------------------------------------
# GC regression: single cosine_similarity == old normalize + cosine pass
# ---------------------------------------------------------------------------
def test_gc_matches_old_double_normalization() -> None:
    """Removing the redundant F.normalize leaves the loss unchanged."""
    eps = 1e-12
    syn, obs = _smooth(13), _smooth(14)
    syn[0, 1, 2] *= 1e-18  # near-zero trace -> dead in both formulas
    obs[1, 2, 3] *= 1e-18
    nt = syn.shape[-1]
    syn_flat, obs_flat = syn.reshape(-1, nt), obs.reshape(-1, nt)
    syn_amp = syn_flat.abs().sum(-1)
    obs_amp = obs_flat.abs().sum(-1)
    valid = ((syn_amp > eps) & (obs_amp > eps)).float()
    syn_n = F.normalize(syn_flat, dim=-1, eps=eps)  # the old redundant pass
    obs_n = F.normalize(obs_flat, dim=-1, eps=eps)
    corr = F.cosine_similarity(syn_n, obs_n, dim=-1, eps=eps)
    old_map = ((-1.0 * corr + 1) * 0.5 * valid).view(syn.shape[:-1])
    new_map = GC(eps=eps).trace_map(syn, obs)
    torch.testing.assert_close(new_map, old_map)
    torch.testing.assert_close(GC(eps=eps)(syn, obs), old_map.mean())


# ---------------------------------------------------------------------------
# W2 behavior
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["softplus", "square", "shift"])
def test_w2_grows_monotonically_with_time_shift(method) -> None:
    """W2 tracks the shift of a Ricker pulse — no cycle-skipping plateau."""
    w2 = W2(method)
    obs = _ricker(80).reshape(1, 1, 1, -1)
    losses = [
        float(w2(_ricker(80 + s).reshape(1, 1, 1, -1), obs))
        for s in (0, 2, 4, 6, 8, 10)
    ]
    assert losses[0] == pytest.approx(0.0, abs=1e-14)
    assert all(a < b for a, b in itertools.pairwise(losses))


def test_w2_square_transform_recovers_shift_squared() -> None:
    """For the square transform, W2^2 of a pure shift is the shift squared."""
    w2 = W2("square")
    obs = _ricker(80).reshape(1, 1, 1, -1)
    for s in (2, 6, 10):
        syn = _ricker(80 + s).reshape(1, 1, 1, -1)
        assert float(w2(syn, obs)) == pytest.approx(s**2, rel=1e-3)


def test_w2_invalid_method_raises() -> None:
    with pytest.raises(ValueError, match="unknown method"):
        W2(method="abs")


# ---------------------------------------------------------------------------
# DD (double-difference) specifics
# ---------------------------------------------------------------------------
def test_dd_explicit_pairs_match_manual() -> None:
    syn, obs = _smooth(15), _smooth(16)
    dd = DD(pairs=[[0, 1], [2, 3]])
    r02 = (syn[..., 0, :] - syn[..., 2, :]) - (obs[..., 0, :] - obs[..., 2, :])
    r13 = (syn[..., 1, :] - syn[..., 3, :]) - (obs[..., 1, :] - obs[..., 3, :])
    expected = torch.stack([r02, r13], dim=-2).pow(2).mean()
    torch.testing.assert_close(dd(syn, obs), expected)


def test_dd_rejects_bad_pairs_and_shapes() -> None:
    syn, obs = _smooth(17), _smooth(18)
    with pytest.raises(ValueError, match=r"\(2, npairs\)"):
        DD(pairs=[[0, 1, 2]])
    with pytest.raises(ValueError, match="pair indices"):
        DD(pairs=[[0], [99]])(syn, obs)
    with pytest.raises(ValueError, match="receiver axis"):
        DD()(syn[0, 0, 0], obs[0, 0, 0])


@pytest.mark.parametrize("misfit", [L2(), L1(), Envelope(), DD()])
@pytest.mark.parametrize("zero_observed", [False, True])
def test_residual_losses_do_not_discard_zero_signals(misfit, zero_observed):
    """Only an explicit mask may turn a nonzero residual into zero loss."""
    signal = torch.tensor(
        [[[[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]]]], dtype=torch.float64
    )
    zeros = torch.zeros_like(signal)
    syn, obs = (signal, zeros) if zero_observed else (zeros, signal)
    syn = syn.clone().requires_grad_()
    loss = misfit(syn, obs)
    assert loss.item() > 0
    (grad,) = torch.autograd.grad(loss, syn)
    assert torch.isfinite(grad).all()
    if isinstance(misfit, (L2, L1, DD)):
        assert grad.abs().max().item() > 0
    masked = misfit(syn, obs, mask=torch.zeros(1, 2))
    assert masked.item() == 0
