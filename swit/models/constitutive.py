"""Constitutive maps: multi-parameter field conversions.

Coordinate transforms between physical parameterizations for acoustic,
elastic, anisotropic and attenuating multi-parameter inversion.
Optimizing in a transformed space — impedance, Vp/Vs ratio, Alkhalifah's
``(vp, vnmo, eta)``, inverse quality factor — reduces inter-parameter
crosstalk or improves conditioning; each map converts the optimization
fields back to the solver fields (``(vp[, vs], ro)`` for the wave
equations, ``(epsilon, delta)`` for the Thomsen-parameterized
propagators, ``(qp, qs)`` for the viscoelastic ones);
each class docstring states its domain → range fields and conversion
formulas.

Three kinds of map live here:

- **Identity / impedance / ratio** — same field count in and out, the
  classical multi-parameter FWI reparameterizations.
- **Block maps** (:class:`VpVnmoEtaMap`, :class:`InvQMap`) — transform a
  contiguous block of fields and pass every other field through
  untouched, so they drop into a full ``(vp, vs, ro, ...)`` model space
  without wrapping.
- **Empirical expansions** (:class:`VsEmpiricalMap`,
  :class:`VpEmpiricalMap`) — invert for *one* velocity and derive the
  remaining fields from an empirical relation, the standard reduction
  for surface-wave FWI.

Field names are validated case-insensitively against
``ModelSpace.fields`` (``"rho"`` is accepted as an alias of ``"ro"``).
The nonlinear maps default their Jacobian test to a physical
linearization point (positive velocities/densities).

Every division by an inverted quantity goes through :func:`_safe_div`,
which floors the denominator at ``eps * max(1, ||den||_inf)`` computed
on a *detached* copy. Inside the physical regime the gradient is exact;
at a line-search trial point that drives a velocity, ratio or ``1/Q`` to
zero or negative the result stays finite instead of returning ``inf`` or
``NaN`` and poisoning the whole gradient. ``eps`` is a constructor
keyword on every map.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace
from swit.models.base import Map
from swit.models.empirical import (
    make_brocher_vp_to_ro,
    make_brocher_vp_to_vs,
    make_brocher_vs_to_vp,
)

__all__ = [
    "InvQMap",
    "IpIsRhoMap",
    "VpEmpiricalMap",
    "VpIpMap",
    "VpMap",
    "VpRatioIpMap",
    "VpRhoMap",
    "VpVnmoEtaMap",
    "VpVsIpMap",
    "VpVsRhoMap",
    "VsEmpiricalMap",
]

#: Accepted alias spellings, normalized before comparison.
_FIELD_ALIASES = {"RHO": "RO"}

#: Default relative floor for guarded divisions (see :func:`_safe_div`).
_DEFAULT_EPS = 1.0e-9

#: Typical physical magnitude per canonical field, used to build the
#: default Jacobian-test linearization point for nonlinear maps whose
#: domain fields are not fixed at class-definition time (block maps).
#: The velocity/density/impedance entries are mutually consistent:
#: ``ip = vp * ro``, ``is = vs * ro``, ``ratio = vp / vs``.
_TYPICAL_VALUES: dict[str, float] = {
    "VP": 2500.0,
    "VS": 1389.0,
    "RO": 2200.0,
    "IP": 5.5e6,
    "IS": 3.056e6,
    "RATIO": 1.8,
    "VNMO": 2600.0,
    "ETA": 0.1,
    "EPSILON": 0.15,
    "DELTA": 0.05,
    "THETA": 0.0,
    "GAMMA": 0.1,
    "QP": 100.0,
    "QS": 50.0,
    "INVQP": 0.01,
    "INVQS": 0.02,
}


def _canon(fields: Sequence[str]) -> list[str]:
    """Upper-case field names with aliases normalized."""
    up = [str(f).upper() for f in fields]
    return [_FIELD_ALIASES.get(f, f) for f in up]


def _validate_fields(
    actual: Sequence[str], expected: Sequence[str], context: str
) -> None:
    """Validate field names ignoring case (``rho`` aliases ``ro``)."""
    if _canon(actual) != _canon(expected):
        raise ValueError(
            f"{context} fields must be {list(expected)}, got {list(actual)}"
        )


def _validate_same_shape(domain: ModelSpace, range: ModelSpace) -> None:
    """Validate that domain and range spaces have identical shapes."""
    if domain.shape != range.shape:
        raise ValueError(
            f"Domain and Range shapes must match: "
            f"got domain {tuple(domain.shape)} vs range {tuple(range.shape)}"
        )


def _validate_spatial_shape(domain: ModelSpace, range: ModelSpace) -> None:
    """Validate matching grids where the field counts legitimately differ.

    Used by the empirical expansion maps, whose domain carries one field
    and whose range carries three on the *same* grid.
    """
    if domain.spatial_shape != range.spatial_shape:
        raise ValueError(
            f"Domain and Range spatial shapes must match: got domain "
            f"{tuple(domain.spatial_shape)} vs range "
            f"{tuple(range.spatial_shape)}"
        )


def _find_block(fields: Sequence[str], block: Sequence[str]) -> int | None:
    """First index where ``block`` appears contiguously in ``fields``."""
    n = len(block)
    for i in range(len(fields) - n + 1):
        if list(fields[i : i + n]) == list(block):
            return i
    return None


def _safe_div(
    num: torch.Tensor, den: torch.Tensor, eps: float = _DEFAULT_EPS
) -> torch.Tensor:
    r"""Divide with a detached relative floor on the denominator.

    The denominator is replaced by ``max(den, floor)`` with

    .. math:: \mathrm{floor} =
        \varepsilon \cdot \max\!\left(1, \|den\|_\infty\right),

    the norm taken on a **detached** copy so the floor contributes no
    gradient of its own and the division stays exact wherever
    ``den > floor`` — which is everywhere in the physical regime, since
    the floor sits ~9 orders of magnitude below the field's own
    magnitude. The ``max(1, ·)`` guard keeps the floor from collapsing
    to zero when the whole field is small (dimensionless ``1/Q``,
    Thomsen parameters) or when a line search drives the field to zero.

    Below the floor the output is finite and the gradient with respect
    to ``den`` is zero, so a nonphysical trial point produces a large
    misfit the line search rejects rather than a ``NaN`` that
    contaminates every subsequent gradient.

    Parameters
    ----------
    num, den : torch.Tensor
        Numerator and denominator, broadcastable.
    eps : float, optional
        Relative floor (default ``1e-9``).

    Returns
    -------
    torch.Tensor
        ``num / max(den, floor)``.
    """
    scale = den.detach().abs().amax().clamp_min(1.0)
    return num / torch.maximum(den, eps * scale)


class _ConstitutiveMap(Map):
    """Shared plumbing: field validation, shape check, physical test point.

    Subclasses set ``_domain_fields``/``_range_fields`` (expected names)
    and, for nonlinear maps, ``_m0_values`` — one physical background
    value per domain field, used as the default Jacobian-test point.
    When ``_m0_values`` is left ``None`` the point is assembled from
    :data:`_TYPICAL_VALUES` by field name, which is what the block maps
    need since their domain fields are only known at construction.

    Parameters
    ----------
    domain, range : ModelSpace
        Optimization and solver spaces.
    label : str, optional
        Descriptive name (defaults to the subclass ``_default_label``).
    eps : float, optional
        Relative floor for the guarded divisions (see :func:`_safe_div`);
        must be positive. Default ``1e-9``.
    """

    _domain_fields: tuple[str, ...] = ()
    _range_fields: tuple[str, ...] = ()
    _m0_values: tuple[float, ...] | None = None
    #: Default label when the caller passes none (set per subclass).
    _default_label: str = "constitutive"
    #: ``"full"`` compares domain/range shapes, ``"spatial"`` only grids.
    _shape_check: str = "full"

    def __init__(
        self,
        domain: ModelSpace,
        range: ModelSpace,
        label: str | None = None,
        *,
        eps: float = _DEFAULT_EPS,
    ):
        if not isinstance(domain, ModelSpace):
            raise TypeError(
                f"{type(self).__name__} domain must be a ModelSpace, got "
                f"{type(domain).__name__}"
            )
        if not eps > 0.0:
            raise ValueError(f"eps must be positive, got {eps}")
        super().__init__(domain, range, label=label or self._default_label)
        self.eps = float(eps)
        self._validate_spaces(domain, range)
        runtime.logger.debug("using %s parameterization", self.label)

    def _validate_spaces(self, domain: ModelSpace, range: ModelSpace) -> None:
        """Validate field names and grid compatibility."""
        _validate_fields(domain.fields, self._domain_fields, "Domain")
        _validate_fields(range.fields, self._range_fields, "Range")
        if self._shape_check == "full":
            _validate_same_shape(domain, range)
        else:
            _validate_spatial_shape(domain, range)

    def _default_m0_values(self) -> tuple[float, ...] | None:
        """One physical background value per domain field, or ``None``."""
        if self._m0_values is not None:
            return self._m0_values
        if self.linearity == "linear":
            return None  # linear maps get the pure dot-product test
        return tuple(_TYPICAL_VALUES.get(f, 1.0) for f in _canon(self.domain.fields))

    def dot_product_test(
        self,
        m0: torch.Tensor | None = None,
        *,
        rtol: float = 1e-5,
        scale: float = 1.0,
        seed: int | None = None,
        verbose: bool = False,
    ) -> bool:
        """Adjoint/Jacobian law test; nonlinear maps default ``m0`` to a
        physical background instead of random noise.

        See :meth:`swit.operators.base.Operator.dot_product_test`.
        """
        values = self._default_m0_values() if m0 is None else None
        if values is not None:
            if seed is not None:
                torch.manual_seed(seed)
                seed = None  # base must not reseed after m0 is drawn
            m0 = torch.zeros(
                self.domain.shape,
                dtype=runtime.get_dtype(),
                device=runtime.get_device(),
            )
            for i, value in enumerate(values):
                # Perturb by 1% *of the field's own magnitude*: an
                # absolute 0.01 is negligible on a velocity but would
                # swamp a dimensionless field like 1/Q ~ 0.01 and push
                # it negative, landing the test point on the guard.
                amp = abs(value) if value != 0.0 else 1.0
                m0[i, ...] = value + torch.randn_like(m0[i]) * amp * scale * 0.01
        return super().dot_product_test(
            m0, rtol=rtol, scale=scale, seed=seed, verbose=verbose
        )


class _BlockMap(_ConstitutiveMap):
    """Transform one contiguous block of fields, pass the rest through.

    Subclasses declare ``_block_domain``/``_block_range`` (equal length)
    and implement :meth:`_transform` on just that block. The block is
    located in ``domain.fields`` at construction; every field outside it
    must be identical between domain and range and is forwarded
    untouched. That is what lets, say, :class:`InvQMap` sit inside a full
    ``("vp", "vs", "ro", "invqp", "invqs")`` space without a wrapper.
    """

    _block_domain: tuple[str, ...] = ()
    _block_range: tuple[str, ...] = ()

    def _validate_spaces(self, domain: ModelSpace, range: ModelSpace) -> None:
        """Locate the transformed block; require the rest to pass through."""
        _validate_same_shape(domain, range)
        d, r = _canon(domain.fields), _canon(range.fields)
        blk_d, blk_r = _canon(self._block_domain), _canon(self._block_range)

        start = _find_block(d, blk_d)
        if start is None:
            raise ValueError(
                f"Domain fields must contain {list(self._block_domain)} "
                f"contiguously and in order, got {list(domain.fields)}"
            )
        stop = start + len(blk_d)
        if r[start:stop] != blk_r:
            raise ValueError(
                f"Range fields must be {list(self._block_range)} at "
                f"positions {start}-{stop - 1} to match the domain block, "
                f"got {list(range.fields)}"
            )
        if d[:start] != r[:start] or d[stop:] != r[stop:]:
            raise ValueError(
                f"Fields outside the transformed block must match: domain "
                f"{list(domain.fields)} vs range {list(range.fields)}"
            )
        self._block_slice = slice(start, stop)

    def _transform(self, block: torch.Tensor) -> torch.Tensor:
        """Convert the block from domain fields to range fields."""
        raise NotImplementedError(f"{type(self).__name__} must implement _transform()")

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Transform the block in place within the full field stack.

        Parameters
        ----------
        m : torch.Tensor
            Parameter tensor ``(nfields, nz, [ny,] nx)``.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Solver model with the block converted and all other fields
            passed through unchanged.
        """
        sl = self._block_slice
        out = self._transform(m[sl])
        if sl.start == 0 and sl.stop == m.shape[0]:
            return out
        return torch.cat([m[: sl.start], out, m[sl.stop :]], dim=0)


# ---------------------------------------------------------------------------
# Identity parameterizations (linear)
# ---------------------------------------------------------------------------
class VpMap(_ConstitutiveMap):
    """Scalar acoustic parameterization ``[vp] → [vp]`` (identity)."""

    linearity = "linear"
    _domain_fields = ("VP",)
    _range_fields = ("VP",)
    _default_label = "Vp"

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Identity transform."""
        return m


class VpRhoMap(_ConstitutiveMap):
    """Acoustic parameterization ``[vp, ro] → [vp, ro]`` (identity).

    Maps velocity and density directly to the solver, untransformed.
    """

    linearity = "linear"
    _domain_fields = ("VP", "RO")
    _range_fields = ("VP", "RO")
    _default_label = "Vp-Ro"

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Identity transform."""
        return m


class VpVsRhoMap(_ConstitutiveMap):
    """Isotropic elastic ``[vp, vs, ro] → [vp, vs, ro]`` (identity)."""

    linearity = "linear"
    _domain_fields = ("VP", "VS", "RO")
    _range_fields = ("VP", "VS", "RO")
    _default_label = "Vp-Vs-Ro"

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Identity transform."""
        return m


# ---------------------------------------------------------------------------
# Impedance / ratio parameterizations (nonlinear)
# ---------------------------------------------------------------------------
class VpIpMap(_ConstitutiveMap):
    """Acoustic velocity–impedance map ``[vp, ip] → [vp, ro]``.

    Optimizing Vp and P-impedance reduces crosstalk; the solver density
    is recovered as ``ro = ip / vp``, guarded by :func:`_safe_div`.
    """

    linearity = "nonlinear"
    _domain_fields = ("VP", "IP")
    _range_fields = ("VP", "RO")
    _m0_values = (2000.0, 2000.0 * 2000.0)
    _default_label = "Vp-Ip"

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Transform ``[vp, ip] -> [vp, ro]`` with ``ro = ip / vp``."""
        vp, ip = m[0], m[1]
        ro = _safe_div(ip, vp, self.eps)
        return torch.stack([vp, ro], dim=0)


class VpVsIpMap(_ConstitutiveMap):
    """Elastic velocity–impedance map ``[vp, vs, ip] → [vp, vs, ro]``.

    The solver density is recovered as ``ro = ip / vp``, guarded by
    :func:`_safe_div`.
    """

    linearity = "nonlinear"
    _domain_fields = ("VP", "VS", "IP")
    _range_fields = ("VP", "VS", "RO")
    _m0_values = (3000.0, 1500.0, 3000.0 * 2200.0)
    _default_label = "Vp-Vs-Ip"

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Transform ``[vp, vs, ip] -> [vp, vs, ro]``."""
        vp, vs, ip = m[0], m[1], m[2]
        ro = _safe_div(ip, vp, self.eps)
        return torch.stack([vp, vs, ro], dim=0)


class IpIsRhoMap(_ConstitutiveMap):
    """Full impedance map ``[ip, is, ro] → [vp, vs, ro]``.

    Optimizes P- and S-impedance directly; velocities are recovered as
    ``vp = ip / ro`` and ``vs = is / ro``, guarded by :func:`_safe_div`.
    """

    linearity = "nonlinear"
    _domain_fields = ("IP", "IS", "RO")
    _range_fields = ("VP", "VS", "RO")
    _m0_values = (6e6, 3e6, 2200.0)
    _default_label = "Ip-Is-Ro"

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Transform ``[ip, is, ro] -> [vp, vs, ro]``."""
        ip, is_, ro = m[0], m[1], m[2]
        vp = _safe_div(ip, ro, self.eps)
        vs = _safe_div(is_, ro, self.eps)
        return torch.stack([vp, vs, ro], dim=0)


class VpRatioIpMap(_ConstitutiveMap):
    """Velocity–ratio–impedance map ``[vp, ratio, ip] → [vp, vs, ro]``.

    With ``ratio = vp / vs`` and ``ip = vp * ro``:
    ``vs = vp / ratio`` and ``ro = ip / vp``, both guarded by
    :func:`_safe_div`.
    """

    linearity = "nonlinear"
    _domain_fields = ("VP", "RATIO", "IP")
    _range_fields = ("VP", "VS", "RO")
    _m0_values = (2500.0, 1.7, 5.5e6)
    _default_label = "Vp-Ratio-Ip"

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Transform ``[vp, ratio, ip] -> [vp, vs, ro]``."""
        vp, ratio, ip = m[0], m[1], m[2]
        vs = _safe_div(vp, ratio, self.eps)  # ratio = vp / vs
        ro = _safe_div(ip, vp, self.eps)  # ip = vp * ro
        return torch.stack([vp, vs, ro], dim=0)


# ---------------------------------------------------------------------------
# Anisotropy and attenuation (block maps)
# ---------------------------------------------------------------------------
class VpVnmoEtaMap(_BlockMap):
    r"""VTI map ``[vp, vnmo, eta] → [vp, epsilon, delta]``.

    Alkhalifah & Tsvankin's parameterization for anisotropic FWI: the
    NMO velocity and the anellipticity ``eta`` are what surface
    reflection data actually constrain, and they decouple far better
    than the Thomsen pair. With

    .. math:: v_{nmo} = v_p\sqrt{1 + 2\delta}, \qquad
        \eta = \frac{\epsilon - \delta}{1 + 2\delta},

    the inverse used here is

    .. math:: \delta = \tfrac{1}{2}\left(r^2 - 1\right), \qquad
        \epsilon = \eta\, r^2 + \delta, \qquad
        r = v_{nmo} / v_p .

    Writing ``epsilon`` in terms of :math:`r^2` rather than
    :math:`1 + 2\delta` avoids re-forming a quantity that has just been
    differenced, which costs precision in float32.

    ``vp`` is both an input to the conversion and a range field, so it
    is part of the transformed block; ``vs``, ``ro`` and any other
    fields on either side of it pass through untouched — the field
    layout used by the Thomsen-parameterized ``deepsem`` propagators
    (``vp, vs, rho, epsilon, delta``) is therefore addressed directly.

    Parameters
    ----------
    domain : ModelSpace
        Must contain ``("vp", "vnmo", "eta")`` contiguously.
    range : ModelSpace
        Same fields elsewhere, ``("vp", "epsilon", "delta")`` in the
        block's place.
    label : str, optional
        Descriptive name (default ``"Vp-Vnmo-Eta"``).
    eps : float, optional
        Relative floor for the ``vnmo / vp`` division.

    Examples
    --------
    >>> dom = ModelSpace(n=(101, 201), d=(10.0, 10.0),
    ...                  fields=("vp", "vnmo", "eta", "vs", "ro"))
    >>> rng = dom.with_fields(("vp", "epsilon", "delta", "vs", "ro"))
    >>> M = VpVnmoEtaMap(dom, rng)

    References
    ----------
    Alkhalifah, T., & Tsvankin, I. (1995). Velocity analysis for
    transversely isotropic media. Geophysics, 60(5), 1550-1566.
    """

    linearity = "nonlinear"
    _block_domain = ("VP", "VNMO", "ETA")
    _block_range = ("VP", "EPSILON", "DELTA")
    _default_label = "Vp-Vnmo-Eta"

    def _transform(self, block: torch.Tensor) -> torch.Tensor:
        """Transform ``[vp, vnmo, eta] -> [vp, epsilon, delta]``."""
        vp, vnmo, eta = block[0], block[1], block[2]
        r2 = _safe_div(vnmo, vp, self.eps) ** 2  # = 1 + 2 delta
        delta = 0.5 * (r2 - 1.0)
        epsilon = eta * r2 + delta
        return torch.stack([vp, epsilon, delta], dim=0)


class InvQMap(_BlockMap):
    r"""Attenuation map ``[invqp, invqs] → [qp, qs]``.

    Inverting for the *inverse* quality factor is the standard
    conditioning fix for viscoelastic FWI. ``Q`` spans four orders of
    magnitude (~1 in gas clouds to ~10\ :sup:`4` in hard rock) and the
    data respond to ``1/Q``, so a gradient in ``Q`` is dominated by the
    weakly-attenuating cells where it matters least. In ``1/Q`` the
    unknown is dimensionless, ranges over roughly ``0`` to ``0.1``, and
    ``1/Q = 0`` — the elastic limit — is an ordinary interior point
    rather than a singularity at infinity.

    The conversion is ``qp = 1 / invqp``, ``qs = 1 / invqs``, guarded by
    :func:`_safe_div`. With the default ``eps`` the floor lands at
    ``1e-9``, so ``1/Q = 0`` maps to ``Q = 1e9`` — exactly the sentinel
    :mod:`swit.physics.deepsem.viscoelastic` already uses for "no
    attenuation", which makes the elastic limit exact rather than
    merely large.

    ``vp``, ``vs``, ``ro`` and any other fields outside the two-field
    block pass through untouched, so the propagator's
    ``("vp", "vs", "rho", "qp", "qs")`` layout is addressed directly.

    Parameters
    ----------
    domain : ModelSpace
        Must contain ``("invqp", "invqs")`` contiguously.
    range : ModelSpace
        Same fields elsewhere, ``("qp", "qs")`` in the block's place.
    label : str, optional
        Descriptive name (default ``"1/Q"``).
    eps : float, optional
        Relative floor for the reciprocal; also sets the maximum ``Q``
        reachable from ``1/Q = 0``.

    Examples
    --------
    >>> dom = ModelSpace(n=(101, 201), d=(10.0, 10.0),
    ...                  fields=("vp", "vs", "ro", "invqp", "invqs"))
    >>> rng = dom.with_fields(("vp", "vs", "ro", "qp", "qs"))
    >>> M = InvQMap(dom, rng)
    """

    linearity = "nonlinear"
    _block_domain = ("INVQP", "INVQS")
    _block_range = ("QP", "QS")
    _default_label = "1/Q"

    def _transform(self, block: torch.Tensor) -> torch.Tensor:
        """Transform ``[invqp, invqs] -> [qp, qs]`` by reciprocal."""
        return _safe_div(torch.ones_like(block), block, self.eps)


# ---------------------------------------------------------------------------
# Empirical expansions (nonlinear, field count grows)
# ---------------------------------------------------------------------------
class _EmpiricalMap(_ConstitutiveMap):
    """Shared plumbing for the one-velocity empirical expansions.

    Domain carries a single velocity field, range carries the full
    elastic triple on the same grid, so only the *spatial* shapes are
    compared. The relations are plain callables, injected at
    construction and stored as attributes — swapping in a site-specific
    regression, or a constant Vp/Vs ratio, is a one-liner.
    """

    linearity = "nonlinear"
    _range_fields = ("VP", "VS", "RO")
    _shape_check = "spatial"


class VsEmpiricalMap(_EmpiricalMap):
    """Surface-wave parameterization ``[vs] → [vp, vs, ro]``.

    Surface waves constrain ``vs`` an order of magnitude better than
    ``vp`` or density, so inverting all three independently spends
    degrees of freedom on parameters the data barely see and invites
    crosstalk artifacts. This map makes ``vs`` the only unknown and
    derives the rest from empirical relations, which both stabilizes
    the inversion and removes two thirds of the model vector.

    Defaults are the Brocher (2005) regressions — eq. 9 for
    ``vs → vp`` and the Nafe-Drake fit eq. 1 for ``vp → ro`` — which
    stay calibrated through the shallow low-velocity zone where surface
    waves put their sensitivity. Both are differentiable, so the
    gradient chains through to ``vs`` correctly.

    Parameters
    ----------
    domain : ModelSpace
        Single-field space with fields ``("vs",)``.
    range : ModelSpace
        Three-field space ``("vp", "vs", "ro")`` on the same grid.
    label : str, optional
        Descriptive name (default ``"Vs (empirical)"``).
    vs_to_vp : callable, optional
        ``vs -> vp`` in SI units (default
        :func:`~swit.models.empirical.make_brocher_vs_to_vp`). A fixed
        ratio is ``lambda vs: 1.8 * vs``; the mudrock line is
        :func:`~swit.models.empirical.make_castagna_eq`.
    vp_to_ro : callable, optional
        ``vp -> ro`` in SI units, called as ``vp_to_ro(vp)`` (default
        :func:`~swit.models.empirical.make_brocher_vp_to_ro`).
    eps : float, optional
        Unused by the default relations; accepted for interface
        symmetry and available to injected ones.

    Examples
    --------
    >>> dom = ModelSpace(n=(101, 201), d=(5.0, 5.0), fields=("vs",))
    >>> rng = ModelSpace(n=(101, 201), d=(5.0, 5.0),
    ...                  fields=("vp", "vs", "ro"))
    >>> M = VsEmpiricalMap(dom, rng)
    >>> M_castagna = VsEmpiricalMap(dom, rng,
    ...                             vs_to_vp=make_castagna_eq())
    """

    _domain_fields = ("VS",)
    _default_label = "Vs (empirical)"

    def __init__(
        self,
        domain: ModelSpace,
        range: ModelSpace,
        label: str | None = None,
        *,
        vs_to_vp: Callable[[torch.Tensor], torch.Tensor] | None = None,
        vp_to_ro: Callable[..., torch.Tensor] | None = None,
        eps: float = _DEFAULT_EPS,
    ):
        super().__init__(domain, range, label=label, eps=eps)
        self.vs_to_vp = vs_to_vp or make_brocher_vs_to_vp()
        self.vp_to_ro = vp_to_ro or make_brocher_vp_to_ro()

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Expand ``[vs] -> [vp, vs, ro]`` through the relations."""
        vs = m[0]
        vp = self.vs_to_vp(vs)
        ro = self.vp_to_ro(vp)
        return torch.stack([vp, vs, ro], dim=0)


class VpEmpiricalMap(_EmpiricalMap):
    """Single-velocity parameterization ``[vp] → [vp, vs, ro]``.

    The body-wave counterpart of :class:`VsEmpiricalMap`: invert for
    ``vp`` alone and tie ``vs`` and density to it. Useful when elastic
    modelling is needed for the physics but the acquisition constrains
    only the P-wave field, and as a starting-model builder that produces
    a self-consistent elastic triple from a Vp tomogram.

    Defaults are Brocher (2005) eq. 8 for ``vp → vs`` and the
    Nafe-Drake fit eq. 1 for ``vp → ro``; pass
    :func:`~swit.models.empirical.make_gardner_eq` for the classical
    density trend.

    Parameters
    ----------
    domain : ModelSpace
        Single-field space with fields ``("vp",)``.
    range : ModelSpace
        Three-field space ``("vp", "vs", "ro")`` on the same grid.
    label : str, optional
        Descriptive name (default ``"Vp (empirical)"``).
    vp_to_vs : callable, optional
        ``vp -> vs`` in SI units (default
        :func:`~swit.models.empirical.make_brocher_vp_to_vs`).
    vp_to_ro : callable, optional
        ``vp -> ro`` in SI units, called as ``vp_to_ro(vp)`` (default
        :func:`~swit.models.empirical.make_brocher_vp_to_ro`). Gardner
        also fits: ``make_gardner_eq()`` takes ``(vp, vs)`` and ignores
        ``vs``, so wrap it as ``lambda vp: make_gardner_eq()(vp, None)``.
    eps : float, optional
        Unused by the default relations; accepted for interface
        symmetry and available to injected ones.
    """

    _domain_fields = ("VP",)
    _default_label = "Vp (empirical)"

    def __init__(
        self,
        domain: ModelSpace,
        range: ModelSpace,
        label: str | None = None,
        *,
        vp_to_vs: Callable[[torch.Tensor], torch.Tensor] | None = None,
        vp_to_ro: Callable[..., torch.Tensor] | None = None,
        eps: float = _DEFAULT_EPS,
    ):
        super().__init__(domain, range, label=label, eps=eps)
        self.vp_to_vs = vp_to_vs or make_brocher_vp_to_vs()
        self.vp_to_ro = vp_to_ro or make_brocher_vp_to_ro()

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Expand ``[vp] -> [vp, vs, ro]`` through the relations."""
        vp = m[0]
        vs = self.vp_to_vs(vp)
        ro = self.vp_to_ro(vp)
        return torch.stack([vp, vs, ro], dim=0)
