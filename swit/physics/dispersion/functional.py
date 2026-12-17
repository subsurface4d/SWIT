r"""Differentiable functional API for surface-wave dispersion.

Thin, stateless entry points over :mod:`~swit.physics.dispersion.kernels` and
:mod:`~swit.physics.dispersion.roots`.  No operator, no acquisition, no runtime
globals — so the same code serves the propagator, the tests and the benchmarks,
and a caller who wants a dispersion curve inside a larger autograd graph never
has to build an :class:`~swit.operators.base.Operator`.

All four model arguments (``thickness``, ``vp``, ``vs``, ``rho``) are
differentiable, broadcast over arbitrary leading dimensions, and consumed in SI
units (m, m/s, kg/m^3).  Outputs are ``(*batch, nmode, nperiod)`` together with
a boolean mask marking modes that do not exist at a given period.

Quantities
----------
``phase_velocity``
    Root :math:`c(T)` of the dispersion function.
``group_velocity``
    :math:`U = c/(1 + (T/c)\,\partial_T c)` with
    :math:`\partial_T c = -F_{,T}/F_{,c}` from the implicit function theorem,
    both partials taken by autograd.  This is *exact*: no second dispersion
    solve at a neighbouring period and no finite difference, which is where
    surf96-style group velocities lose their last digits.
``ellipticity``
    Rayleigh surface H/V ratio, signed (positive = retrograde).

Notes
-----
Water layers (``vs = 0``) are not supported: the P-SV system matrix contains
``1/mu``.  Feed a fluid layer as a very slow solid, or use the
acoustic-elastic propagators in :mod:`swit.physics.deepsem`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from swit.physics.dispersion import kernels
from swit.physics.dispersion.roots import bracket_modes, implicit_refine, partials

__all__ = [
    "QUANTITIES",
    "WAVES",
    "dispersion",
    "ellipticity",
    "group_velocity",
    "phase_velocity",
    "secular_function",
]

#: Supported wave types.
WAVES: tuple[str, ...] = ("rayleigh", "love")

#: Supported observables.  ``ellipticity`` is Rayleigh-only.
QUANTITIES: tuple[str, ...] = ("phase", "group", "ellipticity")

#: Rayleigh phase velocity never falls below this multiple of the slowest shear
#: velocity: c_R/vs ranges over [0.874, 0.955] for Poisson ratios in [0, 0.5],
#: so 0.80 brackets the fundamental with margin.
_RAYLEIGH_FLOOR = 0.80

# Keeps the search strictly inside the half-space evanescence condition.
_EDGE = 1.0e-9

_SECULAR = {
    "rayleigh": kernels.rayleigh_secular,
    "love": lambda c, w, th, vp, vs, rho: kernels.love_secular(c, w, th, vs, rho),
}


def _check_stack(
    thickness: torch.Tensor,
    vp: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
) -> None:
    """Validate a layered stack, in one device synchronisation rather than four."""
    n = {t.shape[-1] for t in (thickness, vp, vs, rho)}
    if len(n) != 1:
        raise ValueError(
            "thickness, vp, vs and rho must share their layer axis, got "
            f"{thickness.shape[-1]}, {vp.shape[-1]}, {vs.shape[-1]}, {rho.shape[-1]}"
        )
    tests = (
        (
            "vs must be strictly positive; water layers (vs = 0) are not supported "
            "by the P-SV/SH propagators",
            vs <= 0.0,
        ),
        ("vp must exceed vs in every layer", vp <= vs),
        ("rho must be strictly positive", rho <= 0.0),
        (
            "layer thicknesses must be positive (the last entry is the half-space "
            "and is ignored)",
            thickness[..., :-1] <= 0.0,
        ),
    )
    flags = torch.stack([t.any() for _, t in tests])
    if bool(flags.any()):  # one sync, then decode on the host
        raise ValueError(
            next(msg for (msg, _), f in zip(tests, flags.tolist(), strict=False) if f)
        )


def secular_function(
    c: torch.Tensor,
    period: torch.Tensor,
    thickness: torch.Tensor,
    vp: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
    *,
    wave: str = "rayleigh",
) -> torch.Tensor:
    """Dispersion function whose roots in ``c`` are the modes.

    Exposed because it is the object every diagnostic actually wants: mode
    counting, bracketing studies and root-density plots all read sign changes of
    this function rather than the curves derived from it.

    Parameters
    ----------
    c, period : torch.Tensor
        Trial phase velocity (m/s) and period (s), broadcast together.
    thickness, vp, vs, rho : torch.Tensor
        Layer stack, shape ``(*B, nlayer)``, broadcastable against ``c``.
    wave : str, optional
        ``'rayleigh'`` or ``'love'``.  Default ``'rayleigh'``.

    Returns
    -------
    torch.Tensor
        Broadcast shape of ``c`` and ``period``.
    """
    if wave not in WAVES:
        raise ValueError(f"wave must be one of {WAVES}, got {wave!r}")
    return _SECULAR[wave](c, 2.0 * torch.pi / period, thickness, vp, vs, rho)


def dispersion(
    thickness: torch.Tensor,
    vp: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
    periods: torch.Tensor,
    *,
    quantity: str = "phase",
    wave: str = "rayleigh",
    modes: Sequence[int] = (0,),
    dc: float = 5.0,
    nc_max: int = 8192,
    refine_iters: int = 24,
    fill_value: float = 0.0,
    secular=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispersion observable of the requested modes — the one implementation.

    :func:`phase_velocity`, :func:`group_velocity` and :func:`ellipticity` are
    named views of this function; it exists so the solve, the masking and the
    option handling are written once.

    Parameters
    ----------
    thickness, vp, vs, rho : torch.Tensor
        Layer stack in SI units, shape ``(*B, nlayer)``.  The final entry is the
        half-space; its thickness is ignored.
    periods : torch.Tensor
        Periods in seconds, shape ``(nperiod,)``.
    quantity : str, optional
        One of :data:`QUANTITIES`.  Default ``'phase'``.
    wave : str, optional
        ``'rayleigh'`` or ``'love'``.  Default ``'rayleigh'``.
    modes : sequence of int, optional
        Mode indices, 0 = fundamental.  Default ``(0,)``.
    dc : float, optional
        Phase-velocity increment of the bracketing scan at the fast end of the
        search interval, m/s.  Default 5.0 (disba's 0.005 km/s).  Two modes
        closer than ``dc`` may be merged; halve it if higher modes crowd.
    nc_max : int, optional
        Hard cap on the scan length.  Default 8192.
    refine_iters : int, optional
        Bisection steps after bracketing.  Default 24, i.e. the bracket shrinks
        by 1.7e7 before the Newton polish in ``implicit_refine`` finishes the
        job at machine precision.
    fill_value : float, optional
        Value written where a mode does not exist.  Default 0.0.
    secular : callable, optional
        Override the dispersion kernel, e.g. a ``torch.compile``-d copy.

    Returns
    -------
    tuple of torch.Tensor
        ``(value, valid)``, both ``(*B, nmode, nperiod)``.
    """
    if quantity not in QUANTITIES:
        raise ValueError(f"quantity must be one of {QUANTITIES}, got {quantity!r}")
    if wave not in WAVES:
        raise ValueError(f"wave must be one of {WAVES}, got {wave!r}")
    if quantity == "ellipticity" and wave != "rayleigh":
        raise ValueError(
            "ellipticity is defined for Rayleigh waves only; Love waves are "
            "purely transverse"
        )
    _check_stack(thickness, vp, vs, rho)

    # The model gains two trailing broadcast axes: period and trial velocity.
    th, mp, ms, mr = (t[..., None, None, :] for t in (thickness, vp, vs, rho))
    omega = (2.0 * torch.pi / periods)[..., None]  # (nperiod, 1)
    kernel = secular if secular is not None else _SECULAR[wave]

    vs_min = vs.min(dim=-1).values[..., None, None]
    vs_hs = vs[..., -1][..., None, None]
    floor = _RAYLEIGH_FLOOR if wave == "rayleigh" else 1.0 + _EDGE
    c_lo, c_hi = floor * vs_min, (1.0 - _EDGE) * vs_hs
    if bool(torch.any(c_hi <= c_lo)):
        raise ValueError(
            "no guided modes exist: the half-space shear velocity must exceed "
            f"the slowest layer (got vs_halfspace {float(vs_hs.max()):.1f} m/s "
            f"vs vs_min {float(vs_min.min()):.1f} m/s)"
        )

    # Geometric grid: fix the *relative* increment so `dc` is honoured at the
    # fast end, where cells are widest, and the slow end is sampled finer.
    span = float((c_hi * torch.log(c_hi / c_lo)).max())
    nc = int(min(max(math.ceil(span / dc) + 1, 64), nc_max))
    mode_idx = torch.as_tensor(list(modes), dtype=torch.int64, device=vs.device)

    c_star, valid, bracket = bracket_modes(
        lambda c: kernel(c, omega, th, mp, ms, mr),
        c_lo,
        c_hi,
        mode_idx,
        nc=nc,
        iters=refine_iters,
    )
    # Park non-existent modes at a benign in-range velocity so no NaN or
    # infinity ever enters the tape; they are masked out at the very end.
    c_star = torch.where(valid, c_star, 0.5 * (c_lo + c_hi))
    c = implicit_refine(lambda cc: kernel(cc, omega, th, mp, ms, mr), c_star, bracket)

    if quantity == "phase":
        value = c
    elif quantity == "group":
        period_b = periods[..., None].expand_as(c)
        f_c, f_t = partials(
            lambda cc, tt: kernel(cc, 2.0 * torch.pi / tt, th, mp, ms, mr),
            c,
            period_b,
        )
        tiny = torch.finfo(c.dtype).tiny
        f_c = torch.where(f_c.abs() > tiny, f_c, torch.full_like(f_c, tiny))
        value = c / (1.0 - (period_b / c) * (f_t / f_c))
    else:
        value = kernels.rayleigh_ellipticity(
            c, 2.0 * torch.pi / periods[..., None].expand_as(c), th, mp, ms, mr
        )

    value = torch.where(valid, value, torch.full_like(value, fill_value))
    return value.transpose(-1, -2), valid.transpose(-1, -2)


def _named(quantity: str, doc: str):
    """Build a named view of :func:`dispersion` with the quantity fixed."""

    def view(thickness, vp, vs, rho, periods, **kwargs):
        return dispersion(thickness, vp, vs, rho, periods, quantity=quantity, **kwargs)

    view.__name__ = {"phase": "phase_velocity", "group": "group_velocity"}.get(
        quantity, "ellipticity"
    )
    view.__qualname__ = view.__name__
    view.__doc__ = doc
    return view


phase_velocity = _named(
    "phase",
    """Phase velocity of the requested modes, ``(*B, nmode, nperiod)`` in m/s.

    Takes ``(thickness, vp, vs, rho, periods)`` positionally and every keyword
    of :func:`dispersion` except ``quantity``.
    """,
)

group_velocity = _named(
    "group",
    """Group velocity of the requested modes, ``(*B, nmode, nperiod)`` in m/s.

    Uses ``U = c/(1 + (T/c) dc/dT)`` with ``dc/dT = -F_T/F_c`` from the implicit
    function theorem, both partials by automatic differentiation at the
    converged root — analytic, not a difference of two phase-velocity solves,
    and differentiable in the model.

    Takes ``(thickness, vp, vs, rho, periods)`` positionally and every keyword
    of :func:`dispersion` except ``quantity``.
    """,
)

ellipticity = _named(
    "ellipticity",
    """Rayleigh surface ellipticity (signed H/V), ``(*B, nmode, nperiod)``.

    Positive values mean retrograde particle motion, the usual sense of the
    fundamental mode; the H/V *amplitude* ratio reported by most software is the
    absolute value.  ``wave`` is fixed to ``'rayleigh'``.

    Takes ``(thickness, vp, vs, rho, periods)`` positionally and every keyword
    of :func:`dispersion` except ``quantity``.
    """,
)
