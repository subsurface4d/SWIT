r"""Gradient preconditioners: plain linear operators on model space.

A preconditioner is an ordinary linear
:class:`~swit.operators.base.Operator` ``P`` on model space, applied
explicitly to the reduced gradient — $g \leftarrow P(g)$. Every operator
returned here passes the standard law tests and is reusable anywhere in
the operator algebra; where the optimizer exposes a native preconditioned
path, the same ``P`` plumbs straight into it.

The factories here assemble preconditioners from the operator catalog;
the underlying math lives in :mod:`swit.operators.filtering` and
:mod:`swit.operators.basic`.

Two tiers, by how the preconditioner is selected
------------------------------------------------
* **Config-resolvable** — :func:`smoothing`, :func:`depth_scaling`,
  :func:`wavenumber`. Their options are scalars or dicts, so the
  ``swit.workflow`` layer builds them by name straight from a config file
  (they are registered in the workflow factory and validated against its
  known-preconditioner list). To expose a new one to configs, add it here
  *and* register it there.
* **API-only** — :func:`mask`, :func:`illumination`, and
  :class:`GradientClip`. Each needs an input a config scalar cannot
  carry — a ``keep`` tensor, an ``energy`` map, or (for ``GradientClip``)
  nonlinearity — so they are *deliberately* not config-resolvable:
  construct them in code and pass the result to
  ``Problem(preconditioner=...)``. This is why they are exported here but
  absent from the workflow registry.

Anisotropic (structure-oriented) smoothing recipe: pass per-axis widths,
``smoothing(space, {"z": 20.0, "x": 200.0})``, to smear updates along
the dominant layering; for weighting aligned with an arbitrary dip
field, build a :class:`~swit.operators.basic.Diagonal` weight from the
dip and pass it as ``Tikhonov(space, weight_op=...)`` on the
regularization side.

:class:`GradientClip` is doubly special: a **nonlinear** gradient
transform that is *not* an operator (no adjoint), so beyond being
API-only it can act only on the plain $g \leftarrow P(g)$ path — never on
an optimizer's native preconditioned path; see its docstring.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from swit.core import runtime
from swit.core.spaces import VectorSpace
from swit.operators.base import Operator
from swit.operators.basic import Diagonal
from swit.operators.filtering import GaussianSmoother, WavenumberFilter

__all__ = [
    "GradientClip",
    "available",
    "depth_scaling",
    "get",
    "illumination",
    "mask",
    "smoothing",
    "wavenumber",
]


def smoothing(
    space: VectorSpace, sigma: float | dict[str, float] | list[float]
) -> Operator:
    """Gaussian gradient smoothing ``P = GaussianSmoother(space, sigma)``.

    Suppresses short-wavelength gradient noise (acquisition footprint,
    source imprints). ``sigma`` is in physical units on sampled axes; see
    :class:`~swit.operators.filtering.GaussianSmoother` for the scalar /
    dict / per-axis forms.

    Parameters
    ----------
    space : VectorSpace
        Model space the gradient lives in.
    sigma : float or dict or sequence of float
        Smoothing width per axis.

    Returns
    -------
    Operator
        A linear, law-tested smoothing operator.
    """
    return GaussianSmoother(space, sigma)


def depth_scaling(space: VectorSpace, power: float = 1.0, z0: float = 0.0) -> Operator:
    r"""Depth weighting ``P = Diagonal(w)``, normalized to $[0, 1]$.

    $w(z) = \left(\max(z - z_0, 0) / \max_z \max(z - z_0, 0)\right)^p$.

    Counteracts the geometric amplitude decay of FWI gradients with depth:
    rows at or above ``z0`` (e.g. a water column) are zeroed, deeper rows
    are boosted polynomially. Weights are built from the ``z``
    :class:`~swit.core.spaces.Axis` coordinates and broadcast over all
    remaining axes (fields, x, [y]).

    The weights are **always renormalized so the deepest row is exactly
    1**, whatever ``power`` and ``z0`` are: this operator sets the depth
    BALANCE of the gradient, never its overall magnitude (which belongs
    to the optimizer's ``grad_scale``). Without it a weight of
    $z^p$ would reach the model depth raised to $p$ — thousands on a
    kilometre-scale grid — and silently fight the step-length
    calibration.

    Parameters
    ----------
    space : VectorSpace
        Space with a ``"z"`` axis (typically a
        :class:`~swit.core.spaces.ModelSpace`).
    power : float, optional
        Exponent ``p >= 0`` (default 1.0; 0 gives unit weights). Larger
        ``p`` pushes more of the update to the deep part.
    z0 : float, optional
        Reference depth in axis units (default 0.0).

    Returns
    -------
    Operator
        A linear :class:`~swit.operators.basic.Diagonal` weighting with
        ``max(w) == 1`` (all-zero only if every row is at or above
        ``z0``).

    Raises
    ------
    ValueError
        If ``power`` is negative (clamped rows would map to infinity).
    KeyError
        If the space has no ``"z"`` axis.
    """
    if power < 0:
        raise ValueError(f"power must be >= 0, got {power}")
    z_dim = space.axis_index("z")
    z = torch.as_tensor(
        space.axis("z").coords,
        dtype=runtime.get_dtype(),
        device=runtime.get_device(),
    )
    w_1d = torch.clamp(z - z0, min=0.0) ** power
    peak = torch.max(w_1d)
    if peak > 0:  # every row above z0 -> leave the zeros
        w_1d = w_1d / peak
    shape = [1] * space.ndim
    shape[z_dim] = space.axis("z").n
    w = w_1d.view(shape).expand(space.shape).contiguous()
    return Diagonal(w, space, label="depth_scaling")


def wavenumber(
    space: VectorSpace,
    kmax: float | dict[str, float] | list[float] | None = None,
    kmin: float | dict[str, float] | list[float] | None = None,
) -> Operator:
    """Wavenumber filter ``P = WavenumberFilter(space, kmax, kmin)``.

    Restricts gradient updates to the spatial wavelengths the current
    frequency band can resolve (multiscale continuation). Pass ``kmax``
    for a low-pass (the usual multiscale use), ``kmin`` for a high-pass,
    or both for a band-pass. Cutoffs are in cycles per axis unit; see
    :class:`~swit.operators.filtering.WavenumberFilter`.

    Parameters
    ----------
    space : VectorSpace
        Model space the gradient lives in.
    kmax : float or dict or sequence of float, optional
        Upper cutoff wavenumber per filtered axis (the low-pass edge).
    kmin : float or dict or sequence of float, optional
        Lower cutoff wavenumber per filtered axis (the high-pass edge).
        At least one of ``kmax``/``kmin`` is required.

    Returns
    -------
    Operator
        A linear, self-adjoint spectral filter.
    """
    return WavenumberFilter(space, kmax, kmin)


def mask(space: VectorSpace, keep: torch.Tensor) -> Operator:
    """Freeze-region weighting ``P = Diagonal(keep)``.

    Zeroes (or down-weights) the gradient in regions that must not
    update — a water column, a well-constrained overburden, the model
    edges. The complement of ``keep`` is frozen exactly; fractional
    values down-weight smoothly. API-only: the ``keep`` array cannot come
    from a config scalar, so build this in code and pass it to
    ``Problem(preconditioner=...)``.

    Parameters
    ----------
    space : VectorSpace
        Model space the gradient lives in.
    keep : torch.Tensor
        Bool or float weights broadcastable to ``space.shape`` — ``True``/
        ``1.0`` updates freely, ``False``/``0.0`` freezes.

    Returns
    -------
    Operator
        A linear :class:`~swit.operators.basic.Diagonal` weighting.
    """
    w = torch.as_tensor(keep, device=runtime.get_device()).to(runtime.get_dtype())
    w = w.broadcast_to(space.shape).contiguous()
    return Diagonal(w, space, label="mask")


def illumination(
    space: VectorSpace,
    energy: torch.Tensor,
    *,
    power: float = 1.0,
    eps: float = 1e-6,
) -> Operator:
    r"""Illumination compensation ``P = Diagonal(1 / (E^p + eps'))``.

    The standard FWI diagonal pseudo-Hessian approximation (Shin,
    Jang & Min, 2001): dividing the gradient by a source-illumination
    map ``E`` (e.g. the time-integrated forward-wavefield energy
    :math:`E(x) = \sum_s \int u_s^2(x, t)\,dt`, or any diagonal
    Hessian estimate) compensates geometric spreading so deep and
    poorly illuminated regions update on the same footing as the
    near-surface. The stabilization is relative:
    ``eps' = eps * max(E^p)``.

    ``E`` is supplied by the caller — compute it with a physics
    backend that exposes wavefield energies, or use any positive
    proxy of comparable decay. API-only for the same reason: the
    ``energy`` map is a runtime array, not a config scalar.

    Parameters
    ----------
    space : VectorSpace
        Model space the gradient lives in.
    energy : torch.Tensor
        Nonnegative illumination map broadcastable to ``space.shape``.
    power : float, optional
        Exponent ``p > 0`` on the energy (default 1.0; 0.5 for a
        gentler amplitude balance).
    eps : float, optional
        Relative water level (default 1e-6 of the peak of ``E^p``).

    Returns
    -------
    Operator
        A linear :class:`~swit.operators.basic.Diagonal` weighting.

    Raises
    ------
    ValueError
        If ``power <= 0``, ``eps <= 0``, or ``energy`` has negative
        entries.

    References
    ----------
    Shin, C., Jang, S., & Min, D.-J. (2001). Improved amplitude
    preservation for prestack depth migration by inverse scattering
    theory. Geophysical Prospecting, 49(5), 592-606.
    """
    if power <= 0:
        raise ValueError(f"power must be > 0, got {power}")
    if eps <= 0:
        raise ValueError(f"eps must be > 0, got {eps}")
    e = torch.as_tensor(energy, device=runtime.get_device()).to(runtime.get_dtype())
    if bool((e < 0).any()):
        raise ValueError("energy must be nonnegative")
    ep = e.broadcast_to(space.shape) ** power
    w = 1.0 / (ep + eps * ep.max())
    return Diagonal(w.contiguous(), space, label="illumination")


class GradientClip:
    r"""Percentile/absolute gradient clipping — a **nonlinear** transform.

    Clamps the gradient to ``[-val, val]``, where ``val`` is either the
    fixed ``limit`` or the ``percentile``-th percentile of ``|g|``
    (percentile takes precedence when both are given).

    This is deliberately *not* an :class:`~swit.operators.base.Operator`:
    clipping is nonlinear and data-dependent, so it has no adjoint and
    fails the dot-product test by construction; it therefore cannot plumb
    into an optimizer's native preconditioned path, which requires a fixed
    linear map. Use it only where the driver applies preconditioning as a
    plain $g \leftarrow P(g)$ transform.

    Parameters
    ----------
    percentile : float, optional
        Percentile of ``|g|`` (e.g. ``99.0``) used as the dynamic clip
        threshold per call.
    limit : float, optional
        Fixed absolute threshold, used when ``percentile`` is ``None``.

    Raises
    ------
    ValueError
        If neither ``percentile`` nor ``limit`` is provided.

    Examples
    --------
    >>> clip = GradientClip(percentile=99.0)
    >>> g_clipped = clip(g)                # doctest: +SKIP
    """

    def __init__(self, percentile: float | None = None, limit: float | None = None):
        if percentile is None and limit is None:
            raise ValueError("provide 'percentile' or 'limit'")
        self.percentile = percentile
        self.limit = limit

    def __call__(self, g: torch.Tensor) -> torch.Tensor:
        """Return ``g`` clamped to the configured absolute threshold."""
        val = self.limit
        if self.percentile is not None:
            flat = g.detach().abs().reshape(-1)
            # kthvalue, not torch.quantile: quantile fails above 2**24
            # elements, which real 3-D models exceed.
            k = round(self.percentile / 100.0 * (flat.numel() - 1)) + 1
            val = flat.kthvalue(k).values
        return torch.clamp(g, min=-val, max=val)

    def __repr__(self) -> str:
        return f"GradientClip(percentile={self.percentile!r}, limit={self.limit!r})"


# The registry holds only the config-resolvable tier (see the module
# docstring); the API-only factories (mask, illumination) and GradientClip
# are constructed directly and are intentionally absent.
_REGISTRY: dict[str, Callable[..., Operator]] = {
    "smoothing": smoothing,
    "depth_scaling": depth_scaling,
    "wavenumber": wavenumber,
}


def get(name: str) -> Callable[..., Operator]:
    """Look up a config-resolvable preconditioner factory by name.

    Only the config-resolvable tier is in the registry; the API-only
    :func:`mask`/:func:`illumination` factories and :class:`GradientClip`
    are constructed directly (see the module docstring).

    Parameters
    ----------
    name : str
        One of ``"smoothing"``, ``"depth_scaling"``, ``"wavenumber"``
        (case-insensitive).

    Returns
    -------
    Callable[..., Operator]
        The preconditioner factory — call it with a space and
        hyperparameters, e.g. ``get("smoothing")(space, sigma=20.0)``.

    Raises
    ------
    ValueError
        If ``name`` is unknown.
    """
    try:
        return _REGISTRY[name.lower()]
    except KeyError:
        raise ValueError(
            f"unknown preconditioner {name!r}; available: {sorted(_REGISTRY)}"
        ) from None


def available() -> tuple[str, ...]:
    """Registry names resolvable by :func:`get` (and by the workflow config)."""
    return tuple(sorted(_REGISTRY))
