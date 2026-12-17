"""Basic linear and affine building-block operators.

Contents
--------
:class:`Identity`
    Pass-through ``y = x``.
:class:`Zero`
    Zero map into a (possibly different) range space.
:class:`Diagonal`
    Pointwise weighting/masking ``y = w * x``.
:class:`Matrix`
    Dense or torch-sparse matrix map ``vec(y) = A @ vec(x)``.
:class:`Bias`
    Standalone affine shift ``y = x + b`` with an exact inverse.

Every operator declares its linearity class, provides a hand-written
adjoint where that saves autograd work, and passes
:meth:`swit.operators.base.Operator.dot_product_test`.
"""

from __future__ import annotations

from typing import Any

import torch

from swit.core import runtime
from swit.core.spaces import VectorSpace
from swit.operators.base import Operator

__all__ = [
    "Bias",
    "Diagonal",
    "Identity",
    "Matrix",
    "Zero",
]


# ---------------------------------------------------------------------------
# Shared coefficient handling (also used by swit.operators.transform)
# ---------------------------------------------------------------------------
def _as_float_or_complex(value: Any) -> torch.Tensor:
    """Convert to a tensor, casting integer/bool data to the runtime dtype."""
    t = torch.as_tensor(value)
    if not (t.dtype.is_floating_point or t.dtype.is_complex):
        t = t.to(runtime.get_dtype())
    return t


def _pointwise_tensor(value: Any, space: VectorSpace, what: str) -> torch.Tensor:
    """Validate a pointwise coefficient (shift/scale) against ``space``.

    Converts ``value`` to a floating/complex tensor and checks that it
    broadcasts to ``space.shape`` without exceeding it, and that complex
    coefficients only appear on ``kind="complex"`` spaces.

    Parameters
    ----------
    value : torch.Tensor or scalar or array-like
        Coefficient to validate (converted via ``torch.as_tensor``).
    space : VectorSpace
        Space the coefficient applies to pointwise.
    what : str
        Human-readable name used in error messages.

    Returns
    -------
    torch.Tensor
        The validated coefficient tensor.

    Raises
    ------
    TypeError
        If ``space`` is not a :class:`VectorSpace`.
    ValueError
        On broadcast failure or a complex coefficient over a real space.
    """
    if not isinstance(space, VectorSpace):
        raise TypeError(
            f"{what}: space must be a VectorSpace, got {type(space).__name__}"
        )
    t = _as_float_or_complex(value)
    try:
        bshape = torch.broadcast_shapes(tuple(t.shape), space.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"{what} of shape {tuple(t.shape)} does not broadcast to the "
            f"space shape {space.shape}"
        ) from exc
    if bshape != space.shape:
        raise ValueError(
            f"{what} of shape {tuple(t.shape)} broadcasts to {bshape}, "
            f"exceeding the space shape {space.shape}"
        )
    if t.dtype.is_complex and space.kind != "complex":
        raise ValueError(f'{what} is complex but the space kind is "real"')
    return t


def _connected_zeros(ref: torch.Tensor, space: VectorSpace) -> torch.Tensor:
    """Zeros of ``space`` on ``ref``'s device, autograd-connected to ``ref``.

    ``ref.sum() * 0`` keeps the result attached to the autograd graph, so
    ``torch.autograd.grad`` through a :class:`Zero` forward yields a zero
    tensor instead of ``None`` (the base dot-product test requires a
    connected graph). ``nan_to_num`` guards non-finite inputs — an inf/NaN
    entry (or a float32 sum overflow) would otherwise turn ``sum() * 0``
    into NaN; zeroing it is exact, since the true Jacobian of the zero map
    is 0. The output dtype follows ``space.kind``; real/complex
    conversions preserve the connection.
    """
    tie = torch.nan_to_num(ref.sum() * 0)
    if space.kind == "complex" and not tie.dtype.is_complex:
        cplx = torch.complex128 if tie.dtype == torch.float64 else torch.complex64
        tie = tie.to(cplx)
    elif space.kind == "real" and tie.dtype.is_complex:
        tie = tie.real
    return tie + torch.zeros(space.shape, device=ref.device, dtype=tie.dtype)


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------
class Identity(Operator):
    """Identity map ``y = x``.

    A placeholder/pass-through for operator chains and block structures.

    Parameters
    ----------
    space : VectorSpace
        Domain and range.
    label : str, optional
        Descriptive name (defaults to the class name).
    """

    linearity = "linear"

    def __init__(self, space: VectorSpace, label: str | None = None):
        super().__init__(space, space, label=label)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Return ``x`` unchanged (the same tensor object; no copy)."""
        return x

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """Hand-written adjoint: the identity again."""
        return y


class Zero(Operator):
    """Zero map ``y = 0`` from ``domain`` into ``range``.

    Useful as a placeholder block in operator matrices.
    The output is *autograd-connected* to the input through an exact-zero
    graph tie, so autograd-derived adjoints and the dot-product test work
    like for any other linear operator. Mixed real/complex domain-range
    pairs are supported; the output dtype follows the range kind.

    Parameters
    ----------
    domain : VectorSpace
        Input space.
    range : VectorSpace, optional
        Output space (defaults to ``domain``).
    label : str, optional
        Descriptive name (defaults to the class name).
    """

    linearity = "linear"

    def __init__(
        self,
        domain: VectorSpace,
        range: VectorSpace | None = None,
        label: str | None = None,
    ):
        super().__init__(domain, domain if range is None else range, label=label)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Zeros in ``range``, graph-connected to ``x``.

        A ``shot_idxs`` batched call returns zeros of the corresponding
        batch-axis subset of ``range``, matching the batched-call contract.
        """
        space = self.range
        shot_idxs = kwargs.get("shot_idxs")
        if shot_idxs is not None:
            space = space.subset(shot_idxs, dim=self.batch_dim)
        return _connected_zeros(x, space)

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """Hand-written adjoint: zeros in ``domain``."""
        return _connected_zeros(y, self.domain)


class Diagonal(Operator):
    """Pointwise weighting ``y = w * x`` (a diagonal linear operator).

    The canonical masking/weighting primitive: pointwise weighting of any
    operator is ``Diagonal(w) @ A``.

    Parameters
    ----------
    w : torch.Tensor or array-like
        Weights, one entry per element of the space; registered as a
        buffer (moves with ``.to()`` / device changes).
    space : VectorSpace, optional
        Domain and range. Inferred from ``w.shape`` when omitted, with
        ``kind="complex"`` iff ``w`` is complex. When given, its shape
        must equal ``w.shape`` exactly, and complex weights require a
        ``kind="complex"`` space.
    label : str, optional
        Descriptive name (defaults to the class name).

    Raises
    ------
    ValueError
        On a shape mismatch or complex weights over a real-kind space.
    """

    linearity = "linear"

    def __init__(
        self,
        w: torch.Tensor,
        space: VectorSpace | None = None,
        label: str | None = None,
    ):
        w = _as_float_or_complex(w)
        if space is None:
            kind = "complex" if w.dtype.is_complex else "real"
            space = VectorSpace(tuple(w.shape), label="diagonal", kind=kind)
        else:
            if not isinstance(space, VectorSpace):
                raise TypeError(
                    f"space must be a VectorSpace, got {type(space).__name__}"
                )
            if tuple(w.shape) != space.shape:
                raise ValueError(
                    f"Diagonal weights of shape {tuple(w.shape)} must equal "
                    f"the space shape {space.shape}"
                )
            if w.dtype.is_complex and space.kind != "complex":
                raise ValueError(
                    'complex Diagonal weights require a kind="complex" space'
                )
        super().__init__(space, space, label=label)
        self.register_buffer("w", w)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """``w * x``."""
        return self.w * x

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """``conj(w) * y`` (conjugation is a no-op for real weights)."""
        return self.w.conj() * y


class Matrix(Operator):
    """Matrix-backed linear map ``vec(y) = A @ vec(x)``.

    The input is flattened, multiplied, and the product reshaped into the
    range space — the workhorse for small explicit linear problems.

    Parameters
    ----------
    A : torch.Tensor or array-like
        2-D matrix of shape ``(range.size, domain.size)``; dense
        (``torch.strided``) or torch sparse (COO/CSR). Array-likes are
        converted with ``torch.as_tensor``. Dense matrices are registered
        as buffers; sparse ones are stored as plain attributes (sparse
        tensors cannot be buffers in older torch), so they do not follow
        ``.to()`` moves and are absent from ``state_dict``.
    domain : VectorSpace
        Input space.
    range : VectorSpace
        Output space. Both space kinds must match the dtype category of
        ``A`` (complex matrix on complex spaces, real on real).
    label : str, optional
        Descriptive name (defaults to the class name).

    Raises
    ------
    ValueError
        If ``A`` is not 2-D, its shape does not equal
        ``(range.size, domain.size)``, or its dtype category disagrees
        with the space kinds.
    """

    linearity = "linear"

    def __init__(
        self,
        A: torch.Tensor,
        domain: VectorSpace,
        range: VectorSpace,
        label: str | None = None,
    ):
        if not isinstance(domain, VectorSpace) or not isinstance(range, VectorSpace):
            raise TypeError("domain and range must be VectorSpace instances")
        A = _as_float_or_complex(A)
        if A.dim() != 2:
            raise ValueError(
                f"Matrix expects a 2-D matrix, got shape {tuple(A.shape)}"
            )
        expected = (range.size, domain.size)
        if tuple(A.shape) != expected:
            raise ValueError(
                f"Matrix shape {tuple(A.shape)} does not match "
                f"(range.size, domain.size) = {expected}"
            )
        a_kind = "complex" if A.dtype.is_complex else "real"
        if domain.kind != a_kind or range.kind != a_kind:
            raise ValueError(
                f"Matrix dtype {A.dtype} requires domain/range of kind "
                f"{a_kind!r}; got {domain.kind!r}/{range.kind!r}"
            )
        super().__init__(domain, range, label=label)
        if A.layout is torch.strided:
            self.register_buffer("A", A)
        else:
            # Sparse layouts cannot be registered as buffers (older torch);
            # kept as a plain attribute — excluded from state_dict/.to().
            self.A = A

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Flatten, multiply, reshape: ``vec(y) = A @ vec(x)``."""
        y = torch.mm(self.A, x.reshape(-1).unsqueeze(-1))
        return y.squeeze(-1).reshape(self.range.shape)

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor | None:
        """Dense: $vec(x) = A^H vec(y)$; sparse defers to autograd.

        Returning ``None`` for sparse layouts makes
        :class:`~swit.operators.base.AdjointOperator` fall back to the
        autograd vector-Jacobian product, which supports sparse ``mm``
        robustly across torch versions.
        """
        if self.A.layout is not torch.strided:
            return None
        x = torch.mm(self.A.t().conj(), y.reshape(-1).unsqueeze(-1))
        return x.squeeze(-1).reshape(self.domain.shape)


class Bias(Operator):
    """Standalone affine shift ``y = x + b``.

    The operator-algebra spelling ``A + tensor`` produces a
    :class:`~swit.operators.base.BiasOperator` wrapping ``A``; this class
    is the shift by itself, with an exact inverse.

    Parameters
    ----------
    space : VectorSpace
        Domain and range.
    b : torch.Tensor or float or array-like
        Shift, broadcastable to ``space.shape``; registered as a buffer.
    label : str, optional
        Descriptive name (defaults to the class name).

    Raises
    ------
    ValueError
        If ``b`` does not broadcast to the space shape, or is complex on
        a real-kind space.
    """

    linearity = "affine"

    def __init__(
        self,
        space: VectorSpace,
        b: torch.Tensor | float,
        label: str | None = None,
    ):
        b = _pointwise_tensor(b, space, "Bias shift")
        super().__init__(space, space, label=label)
        self.register_buffer("b", b)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """``x + b``."""
        return x + self.b

    def inverse(self) -> Bias:
        """The exact inverse shift ``y -> y - b``.

        Returns
        -------
        Bias
            ``Bias(space, -b)``.
        """
        return Bias(self.domain, -self.b, label=f"{self.label}.inverse")
