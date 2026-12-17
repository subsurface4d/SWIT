"""Elementwise reparameterization transforms with exact inverses.

Nonlinear changes of variables used to improve conditioning and impose
bounds in inversion:

:class:`Log`
    ``y = log(x)`` — positivity reparameterization; inverse is ``exp``.
:class:`SymLog`
    ``y = sign(x) * log1p(|x| / linthresh)`` — sign-symmetric
    dynamic-range compression for data spanning zero.
:class:`Sigmoid`
    ``y = lo + (hi - lo) * sigmoid(x)`` — box bounds on ``(lo, hi)``.
:class:`Affine`
    ``y = scale * x + shift`` — scaling/normalization; ``"linear"`` when
    the shift is zero, ``"affine"`` otherwise.

All transforms are elementwise with ``domain == range == space`` and
provide ``.inverse()`` returning the exact inverse operator. No clamping
is applied anywhere: domain restrictions (positivity for :class:`Log`,
the open interval for the sigmoid inverse) are the caller's contract,
since clamping silently breaks adjoint/Jacobian tests.
"""

from __future__ import annotations

from typing import Any

import torch

from swit.core.spaces import VectorSpace
from swit.operators.base import Operator
from swit.operators.basic import _pointwise_tensor

__all__ = [
    "Affine",
    "Log",
    "Sigmoid",
    "SymLog",
]


class Log(Operator):
    """Elementwise natural logarithm ``y = log(x)``.

    Positivity of the input is the caller's contract: non-positive values
    produce ``-inf``/``nan`` exactly as ``torch.log`` does — no clamping,
    which would silently break adjoint/Jacobian tests.

    Parameters
    ----------
    space : VectorSpace
        Domain and range.
    label : str, optional
        Descriptive name (defaults to the class name).
    """

    linearity = "nonlinear"

    def __init__(self, space: VectorSpace, label: str | None = None):
        super().__init__(space, space, label=label)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """``log(x)`` (input positivity is the caller's contract)."""
        return torch.log(x)

    def inverse(self) -> Operator:
        """The exact inverse ``y -> exp(y)``.

        Returns
        -------
        Operator
            An elementwise exponential on the same space.
        """
        return _Exp(self.domain, label=f"{self.label}.inverse")


class _Exp(Operator):
    """Elementwise exponential ``y = exp(x)`` — the inverse of :class:`Log`.

    Private: obtained via ``Log(space).inverse()``.
    """

    linearity = "nonlinear"

    def __init__(self, space: VectorSpace, label: str | None = None):
        super().__init__(space, space, label=label or "Exp")

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """``exp(x)``."""
        return torch.exp(x)

    def inverse(self) -> Operator:
        """The exact inverse ``y -> log(y)``."""
        return Log(self.domain)


class SymLog(Operator):
    """Sign-symmetric log compression ``y = sign(x) * log1p(|x| / t)``.

    With ``t = linthresh``: approximately linear with slope ``1/t`` for
    ``|x| << t`` and logarithmic beyond — for quantities that span zero
    across orders of magnitude (moment-tensor components, velocity
    perturbations). The map is odd and differentiable everywhere,
    including 0 (slope ``1/t``); the forward is implemented as branch-wise
    ``log1p`` so autograd matches the true derivative at 0 exactly.

    Parameters
    ----------
    space : VectorSpace
        Domain and range.
    linthresh : float, optional
        Positive transition scale between the linear and logarithmic
        regimes (default 1.0).
    label : str, optional
        Descriptive name (defaults to the class name).

    Raises
    ------
    ValueError
        If ``linthresh`` is not positive.
    """

    linearity = "nonlinear"

    def __init__(
        self,
        space: VectorSpace,
        linthresh: float = 1.0,
        label: str | None = None,
    ):
        linthresh = float(linthresh)
        if linthresh <= 0:
            raise ValueError(f"SymLog requires linthresh > 0, got {linthresh}")
        super().__init__(space, space, label=label)
        self.linthresh = linthresh

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """``sign(x) * log1p(|x| / linthresh)``, branch-wise.

        Not written as ``sign(x) * log1p(abs(x) / t)``: both ``sign`` and
        ``abs`` have zero autograd derivative at 0, which would make the
        composite gradient exactly 0 there instead of the true ``1/t``.
        The ``where``-selected magnitude keeps every branch (and its
        derivative) finite, so no masked-NaN gradients arise either.
        """
        pos = x >= 0
        z = torch.log1p(torch.where(pos, x, -x) / self.linthresh)
        return torch.where(pos, z, -z)

    def inverse(self) -> Operator:
        """The exact inverse ``y -> sign(y) * linthresh * expm1(|y|)``.

        Returns
        -------
        Operator
            The symmetric exponential on the same space.
        """
        return _SymExp(self.domain, self.linthresh, label=f"{self.label}.inverse")


class _SymExp(Operator):
    """Symmetric exponential ``y = sign(x) * linthresh * expm1(|x|)``.

    Private: the exact inverse of :class:`SymLog`, obtained via
    ``SymLog(space, linthresh).inverse()``.
    """

    linearity = "nonlinear"

    def __init__(
        self,
        space: VectorSpace,
        linthresh: float = 1.0,
        label: str | None = None,
    ):
        linthresh = float(linthresh)
        if linthresh <= 0:
            raise ValueError(f"_SymExp requires linthresh > 0, got {linthresh}")
        super().__init__(space, space, label=label or "SymExp")
        self.linthresh = linthresh

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """``sign(x) * linthresh * expm1(|x|)``, branch-wise.

        Same construction as :meth:`SymLog.forward`: the ``sign * f(abs)``
        spelling has autograd derivative 0 at ``x = 0`` (true slope is
        ``linthresh``).
        """
        pos = x >= 0
        z = self.linthresh * torch.expm1(torch.where(pos, x, -x))
        return torch.where(pos, z, -z)

    def inverse(self) -> Operator:
        """The exact inverse — the corresponding :class:`SymLog`."""
        return SymLog(self.domain, self.linthresh)


class Sigmoid(Operator):
    """Bounded reparameterization ``y = lo + (hi - lo) * sigmoid(x)``.

    Maps the real line onto the open interval ``(lo, hi)`` — the standard
    box-constraint change of variables. The inverse (a scaled logit) is
    exact and defined strictly inside ``(lo, hi)``; no clamping is applied
    at either end (caller's contract).

    Parameters
    ----------
    space : VectorSpace
        Domain and range.
    lo, hi : float, optional
        Bounds with ``hi > lo`` (defaults 0 and 1).
    label : str, optional
        Descriptive name (defaults to the class name).

    Raises
    ------
    ValueError
        If ``hi <= lo``.
    """

    linearity = "nonlinear"

    def __init__(
        self,
        space: VectorSpace,
        lo: float = 0.0,
        hi: float = 1.0,
        label: str | None = None,
    ):
        lo, hi = float(lo), float(hi)
        if hi <= lo:
            raise ValueError(f"Sigmoid requires hi > lo, got lo={lo}, hi={hi}")
        super().__init__(space, space, label=label)
        self.lo = lo
        self.hi = hi

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """``lo + (hi - lo) * sigmoid(x)``."""
        return self.lo + (self.hi - self.lo) * torch.sigmoid(x)

    def inverse(self) -> Operator:
        """The exact inverse ``y -> logit((y - lo) / (hi - lo))``.

        Returns
        -------
        Operator
            A scaled logit defined on the open interval ``(lo, hi)``.
        """
        return _Logit(self.domain, self.lo, self.hi, label=f"{self.label}.inverse")


class _Logit(Operator):
    """Scaled logit ``y = logit((x - lo) / (hi - lo))``.

    Private: the exact inverse of :class:`Sigmoid`, obtained via
    ``Sigmoid(space, lo, hi).inverse()``. Defined on the open interval
    ``(lo, hi)``; values at or beyond the bounds yield $\\pm$``inf``/``nan``
    exactly as ``torch.logit`` does (no clamping).
    """

    linearity = "nonlinear"

    def __init__(
        self,
        space: VectorSpace,
        lo: float = 0.0,
        hi: float = 1.0,
        label: str | None = None,
    ):
        lo, hi = float(lo), float(hi)
        if hi <= lo:
            raise ValueError(f"_Logit requires hi > lo, got lo={lo}, hi={hi}")
        super().__init__(space, space, label=label or "Logit")
        self.lo = lo
        self.hi = hi

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """``logit((x - lo) / (hi - lo))`` — no clamping."""
        return torch.logit((x - self.lo) / (self.hi - self.lo))

    def inverse(self) -> Operator:
        """The exact inverse — the corresponding :class:`Sigmoid`."""
        return Sigmoid(self.domain, self.lo, self.hi)


class Affine(Operator):
    """Elementwise affine map ``y = scale * x + shift``.

    The linearity class is derived at construction: ``"linear"`` when
    every shift entry is zero (so ``Affine(space, 2.0).T`` works), else
    ``"affine"`` (whose adjoint correctly raises). The hand-written
    adjoint of the linear case is ``conj(scale) * y``.

    Parameters
    ----------
    space : VectorSpace
        Domain and range.
    scale, shift : float or torch.Tensor, optional
        Scalars or tensors broadcastable to ``space.shape`` (registered
        as buffers). Complex values require a ``kind="complex"`` space.
    label : str, optional
        Descriptive name (defaults to the class name).

    Raises
    ------
    ValueError
        On non-broadcastable coefficients or complex coefficients over a
        real-kind space.
    """

    def __init__(
        self,
        space: VectorSpace,
        scale: torch.Tensor | float = 1.0,
        shift: torch.Tensor | float = 0.0,
        label: str | None = None,
    ):
        scale_t = _pointwise_tensor(scale, space, "Affine scale")
        shift_t = _pointwise_tensor(shift, space, "Affine shift")
        # Instance attribute must be set before the base __init__ validates
        # the declared linearity class.
        self.linearity = "affine" if bool((shift_t != 0).any()) else "linear"
        super().__init__(space, space, label=label)
        self.register_buffer("scale", scale_t)
        self.register_buffer("shift", shift_t)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """``scale * x + shift``."""
        return self.scale * x + self.shift

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """``conj(scale) * y`` — reachable only in the linear case."""
        return self.scale.conj() * y

    def inverse(self) -> Affine:
        """The exact inverse ``y -> (y - shift) / scale``.

        Returns
        -------
        Affine
            ``Affine(space, scale=1/scale, shift=-shift/scale)``; its
            linearity class is derived from its own shift.

        Raises
        ------
        ValueError
            If any scale entry is zero (the map is not invertible).
        """
        if bool((self.scale == 0).any()):
            raise ValueError(f"[{self.label}] not invertible: scale has zeros")
        return Affine(
            self.domain,
            scale=1.0 / self.scale,
            shift=-self.shift / self.scale,
            label=f"{self.label}.inverse",
        )
