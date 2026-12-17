"""Operator base classes: spaces, algebra, adjoints, linearization, tests.

Everything in SWIT that maps one vector space to another is an
:class:`Operator` — a ``torch.nn.Module`` with explicit ``domain``/``range``
spaces. Physics, parameterizations, transforms, and
filters share this one interface and one algebra:

- ``A @ B`` — composition; ``A + B`` — operator sum; ``A + t`` — affine bias
- ``c * A``, ``A / c`` — **scalar** scaling only (pointwise weighting is
  ``Diagonal(w) @ A``; there is deliberately no elementwise ``A * B``)
- ``A.T`` / ``A.adjoint()`` — conjugate-transpose adjoint (linear only)
- ``A.linearize(m0)`` — Jacobian as a linear operator (``torch.func``)
- ``A.simulate(x)`` — the explicit no-autograd forward path
- ``A.dot_product_test()`` — adjoint/Jacobian law verification

Every operator declares a **linearity class** (``"linear"``, ``"affine"``,
``"nonlinear"``); algebra results derive theirs, which drives test dispatch
and adjoint rules.

Adjoint convention
------------------
Adjoint means *conjugate* transpose. PyTorch's autograd computes exactly
$J^H v$ for complex operators (conjugate Wirtinger convention), so the
autograd-derived adjoint is the mathematical adjoint on both real and
complex spaces; the dot-product test uses conjugated inner products
(``torch.vdot``) on ``kind="complex"`` spaces.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from swit.core import runtime
from swit.core.spaces import VectorSpace

__all__ = [
    "AdditiveOperator",
    "AdjointOperator",
    "BiasOperator",
    "CompositeOperator",
    "LinearizedOperator",
    "Operator",
    "ScaledOperator",
]

_LINEARITIES = ("linear", "affine", "nonlinear")


def _combine_linearity(*classes: str) -> str:
    """Linearity of a composition/sum of operators with given classes."""
    if any(c == "nonlinear" for c in classes):
        return "nonlinear"
    if any(c == "affine" for c in classes):
        return "affine"
    return "linear"


class Operator(nn.Module):
    """Abstract operator ``A: domain -> range``.

    Parameters
    ----------
    domain : VectorSpace
        Input space.
    range : VectorSpace
        Output space. (The linear-algebra term is kept even though it
        shadows the builtin ``range`` — use ``builtins.range`` locally if
        needed.)
    label : str, optional
        Descriptive name.

    Attributes
    ----------
    linearity : {"linear", "affine", "nonlinear"}
        Declared linearity class (class attribute; subclasses override).
        Drives adjoint availability and test dispatch.
    batch_dim : int
        Axis of the source/shot dimension in this operator's spaces used
        for ``shot_idxs`` batched validation (default 1, matching
        data-shaped ``(ncomp, nsrc, nrec, nt)`` ranges).

    Notes
    -----
    Subclasses implement :meth:`forward`; hand-written adjoints (preferred
    where memory matters) are provided by overriding :meth:`_adjoint`.
    Validation at ``__call__`` follows ``runtime.validation()`` — strict by
    default, elidable in hot loops.
    """

    linearity: str = "nonlinear"
    batch_dim: int = 1

    def __init__(
        self, domain: VectorSpace, range: VectorSpace, label: str | None = None
    ):
        super().__init__()
        if not isinstance(domain, VectorSpace) or not isinstance(range, VectorSpace):
            raise TypeError("domain and range must be VectorSpace instances")
        self.domain = domain
        self.range = range
        self.label = label or type(self).__name__
        if self.linearity not in _LINEARITIES:
            raise ValueError(
                f"[{self.label}] linearity must be one of {_LINEARITIES}, "
                f"got {self.linearity!r}"
            )

    # ------------------------------------------------------------------
    # Call + validation
    # ------------------------------------------------------------------
    def __call__(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Apply the operator with space validation per runtime policy.

        With ``shot_idxs`` in ``kwargs``, inputs/outputs may match the
        subset of the batch axis (``batch_dim``) instead of the full space
        — the contract batched physics evaluation relies on.
        """
        if runtime.validation() == "off":
            return super().__call__(x, *args, **kwargs)

        shot_idxs = kwargs.get("shot_idxs")
        self._check_in_space(x, self.domain, shot_idxs)
        y = super().__call__(x, *args, **kwargs)
        self._check_in_space(y, self.range, shot_idxs)
        return y

    def _check_in_space(self, t: torch.Tensor, space: VectorSpace, shot_idxs) -> None:
        if shot_idxs is None:
            space.check_vector(t)
            return
        shape = tuple(t.shape) if isinstance(t, torch.Tensor) else None
        if shape == space.shape:
            space.check_vector(t)
        else:
            space.subset(shot_idxs, dim=self.batch_dim).check_vector(t)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Compute ``y = A(x)``. Subclasses must implement."""
        raise NotImplementedError(f"{type(self).__name__} must implement forward()")

    # ------------------------------------------------------------------
    # No-autograd path
    # ------------------------------------------------------------------
    def simulate(
        self,
        x: torch.Tensor,
        *,
        chunk: int | None = None,
        chunk_dim: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Forward evaluation that never builds an autograd tape.

        The common case in QC, survey design, and forward studies: "give
        me data, don't build a tape". Output is detached; evaluation runs
        under ``torch.no_grad``, optionally chunked over a batch axis to
        bound memory. Backends override this with tuned implementations.

        Parameters
        ----------
        x : torch.Tensor
            Input in ``domain``.
        chunk : int, optional
            Batch-axis chunk size; ``None`` evaluates in one pass.
        chunk_dim : int, optional
            Axis to chunk over (default: ``self.batch_dim``). The axis
            must exist with equal length in domain and range.
        **kwargs
            Forwarded to :meth:`forward`.

        Returns
        -------
        torch.Tensor
            Detached result in ``range``.
        """
        with torch.no_grad():
            if chunk is None:
                return self(x, **kwargs).detach()
            dim = self.batch_dim if chunk_dim is None else chunk_dim
            if "shot_idxs" in kwargs:
                raise ValueError(
                    f"[{self.label}] generic chunked simulate() cannot combine "
                    "with shot_idxs; backends provide tuned overrides"
                )
            if (
                dim >= self.domain.ndim
                or dim >= self.range.ndim
                or self.domain.shape[dim] != self.range.shape[dim]
            ):
                raise ValueError(
                    f"[{self.label}] cannot chunk over dim {dim}: domain "
                    f"{self.domain.shape} and range {self.range.shape} do not "
                    "share this batch axis; override simulate() in the backend"
                )
            outs = [
                self._forward_unvalidated(piece, **kwargs)
                for piece in torch.split(x, chunk, dim=dim)
            ]
            return torch.cat(outs, dim=dim).detach()

    def _forward_unvalidated(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """forward() through nn.Module machinery without space validation
        (chunked pieces intentionally violate the declared spaces)."""
        return nn.Module.__call__(self, x, **kwargs)

    # ------------------------------------------------------------------
    # Adjoint and linearization
    # ------------------------------------------------------------------
    def _adjoint(self, y: torch.Tensor) -> torch.Tensor | None:
        """Hand-written adjoint hook: return $A^H y$ or ``None`` to use
        the autograd-derived adjoint. Linear operators only. The hook is
        kwargs-free by contract: adjoints of kwarg-modified forwards
        (e.g. shot-batched calls) are not supported."""
        return None

    def adjoint(self) -> Operator:
        """The adjoint (conjugate-transpose) operator $A^H$.

        Raises
        ------
        TypeError
            If this operator is not linear — use
            ``op.linearize(m0).T`` for the adjoint of the local
            linearization instead.
        """
        if self.linearity != "linear":
            raise TypeError(
                f"[{self.label}] adjoint is defined for linear operators only "
                f"(this one is {self.linearity}); use op.linearize(m0).T"
            )
        return AdjointOperator(self)

    @property
    def T(self) -> Operator:
        """Adjoint operator (alias of :meth:`adjoint`)."""
        return self.adjoint()

    def linearize(self, m0: torch.Tensor) -> Operator:
        """The Jacobian of this operator at ``m0`` as a linear operator.

        Built on ``torch.func`` forward/reverse AD — generic Born-style
        linearization for imaging/LSRTM and the machinery behind
        Hessian-vector products. For an already
        linear operator this returns ``self``.
        """
        if self.linearity == "linear":
            return self
        return LinearizedOperator(self, m0)

    # ------------------------------------------------------------------
    # Algebra (semantics pinned)
    # ------------------------------------------------------------------
    def __matmul__(self, other: Operator) -> Operator:
        if not isinstance(other, Operator):
            return NotImplemented
        return CompositeOperator(self, other)

    def __add__(self, other: Any) -> Operator:
        if isinstance(other, Operator):
            return AdditiveOperator(self, other)
        if isinstance(other, torch.Tensor | float | int):
            return BiasOperator(self, other)
        return NotImplemented

    def __radd__(self, other: Any) -> Operator:
        return self.__add__(other)

    def __sub__(self, other: Any) -> Operator:
        if isinstance(other, Operator):
            return AdditiveOperator(self, ScaledOperator(other, -1.0))
        if isinstance(other, torch.Tensor | float | int):
            return BiasOperator(self, -torch.as_tensor(other))
        return NotImplemented

    def __rsub__(self, other: Any) -> Operator:
        return ScaledOperator(self, -1.0).__add__(other)

    def __neg__(self) -> Operator:
        return ScaledOperator(self, -1.0)

    def __mul__(self, scalar: Any) -> Operator:
        if isinstance(scalar, Operator):
            raise TypeError(
                "A * B has no operator meaning; pointwise "
                "weighting is Diagonal(w) @ A, composition is A @ B"
            )
        if isinstance(scalar, int | float | complex):
            return ScaledOperator(self, scalar)
        return NotImplemented

    def __rmul__(self, scalar: Any) -> Operator:
        return self.__mul__(scalar)

    def __truediv__(self, scalar: Any) -> Operator:
        if isinstance(scalar, int | float | complex):
            return ScaledOperator(self, 1.0 / scalar)
        return NotImplemented

    # ------------------------------------------------------------------
    # Law tests
    # ------------------------------------------------------------------
    def dot_product_test(
        self,
        m0: torch.Tensor | None = None,
        *,
        rtol: float = 1e-5,
        scale: float = 1.0,
        seed: int | None = None,
        verbose: bool = False,
    ) -> bool:
        """Verify the adjoint/Jacobian law for this operator.

        Dispatches on the declared linearity class: linear operators get
        the (conjugated) dot-product test
        $\\langle Ax, y\\rangle = \\langle x, A^H y\\rangle$;
        affine/nonlinear operators get the Jacobian test
        $\\langle J\\,dm, dd\\rangle = \\langle dm, J^H dd\\rangle$ at
        ``m0`` (random when omitted). The adjoint side uses the
        production path — the hand-written :meth:`_adjoint` when one is
        provided (falling back to autograd) — so the test validates what
        ``A.T`` actually applies.

        Parameters
        ----------
        m0 : torch.Tensor, optional
            Linearization point for the Jacobian test.
        rtol : float, optional
            Relative-error tolerance (default ``1e-5``).
        scale : float, optional
            Multiplier for random test vectors.
        seed : int, optional
            Seed the RNG for reproducible vectors.
        verbose : bool, optional
            Print the classic test block (tutorial-friendly); the details
            are always logged.

        Returns
        -------
        bool
            ``True`` on success.

        Raises
        ------
        ValueError
            If the relative error exceeds ``rtol``.
        """
        if seed is not None:
            torch.manual_seed(seed)
        if self.linearity == "linear" and m0 is None:
            return self._dot_test_linear(rtol=rtol, scale=scale, verbose=verbose)
        if m0 is None:
            m0 = self.domain.randn() * scale
        return self._dot_test_jacobian(m0, rtol=rtol, scale=scale, verbose=verbose)

    def _report_test(
        self, kind: str, lhs: complex, rhs: complex, err: float, rtol: float,
        verbose: bool,
    ) -> bool:
        msg = (
            f"{kind} test [{self.label}]: <lhs>={lhs:.6e} <rhs>={rhs:.6e} "
            f"rel_err={err:.3e} rtol={rtol:.1e}"
        )
        runtime.logger.info(msg)
        if verbose:
            print(msg)
        if not (err < rtol) or math.isnan(err):
            raise ValueError(f"{kind} test FAILED — {msg}")
        return True

    def _dot_test_linear(self, rtol: float, scale: float, verbose: bool) -> bool:
        x = (self.domain.randn() * scale).requires_grad_(True)
        y = self.range.randn() * scale
        with torch.enable_grad():
            ax = self.forward(x)
            aty = torch.autograd.grad(ax, x, grad_outputs=y, allow_unused=True)[0]
        if aty is None:
            raise ValueError(
                f"[{self.label}] autograd adjoint returned None — forward is "
                "not connected to the input"
            )
        # Test the production adjoint path: a hand-written _adjoint (what
        # A.T actually applies) must satisfy the law itself — autograd, which
        # is the exact transpose of the forward graph, is only the fallback.
        manual = self._adjoint(y)
        if manual is not None:
            aty = manual
        # vdot conjugates its first argument: <a, b> = aᴴ b — the conjugated
        # inner product required on kind="complex" spaces.
        lhs = torch.vdot(ax.detach().flatten(), y.flatten())
        rhs = torch.vdot(x.detach().flatten(), aty.detach().flatten())
        # Mixed real/complex operators are R-linear, not C-linear: the valid
        # pairing is Re<Ax, y> = Re<x, Aᴴy> (e.g. Fourier on kind="real"
        # domains, or its complex->real inverse).
        if not (ax.is_complex() and aty.is_complex()):
            lhs = lhs.real if lhs.is_complex() else lhs
            rhs = rhs.real if rhs.is_complex() else rhs
        err = (lhs - rhs).abs().item() / (lhs.abs().item() + rhs.abs().item() + 1e-32)
        return self._report_test("dot-product", complex(lhs), complex(rhs), err,
                                 rtol, verbose)

    def _dot_test_jacobian(
        self, m0: torch.Tensor, rtol: float, scale: float, verbose: bool
    ) -> bool:
        m0 = m0.detach().clone().requires_grad_(True)
        dm = torch.randn_like(m0) * scale
        with torch.enable_grad():
            out = self.forward(m0)
            if torch.isnan(out).any():
                raise ValueError(
                    f"[{self.label}] forward produced NaNs at m0 — pick a "
                    "physical linearization point"
                )
            dd = torch.randn_like(out) * scale
            j_dm = _jvp(self._forward_only, m0, dm)
            jt_dd = torch.autograd.grad(out, m0, grad_outputs=dd)[0]
        lhs = torch.vdot(j_dm.detach().flatten(), dd.flatten())
        rhs = torch.vdot(dm.flatten(), jt_dd.detach().flatten())
        if not (out.is_complex() and jt_dd.is_complex()):
            lhs = lhs.real if lhs.is_complex() else lhs
            rhs = rhs.real if rhs.is_complex() else rhs
        err = (lhs - rhs).abs().item() / (lhs.abs().item() + rhs.abs().item() + 1e-32)
        return self._report_test("Jacobian", complex(lhs), complex(rhs), err,
                                 rtol, verbose)

    def _forward_only(self, x: torch.Tensor) -> torch.Tensor:
        """Pure function view of forward() for torch.func transforms."""
        return self.forward(x)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(label={self.label!r}, "
            f"{self.domain.shape} -> {self.range.shape}, {self.linearity})"
        )


def _jvp(fn, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Jacobian-vector product with graceful fallback.

    Tries forward-mode ``torch.func.jvp``; kernels implementing only custom
    backward (e.g. deepwave) fall back to the double-vjp trick
    $Jv = d/du \\, \\langle J^\\top u, v\\rangle$ which needs only
    reverse-mode support.
    """
    try:
        _, jv = torch.func.jvp(fn, (x,), (v,))
        return jv
    except NotImplementedError:
        pass
    except RuntimeError as exc:
        # Only fall back when forward-mode AD is genuinely unsupported by a
        # kernel; re-raise real forward bugs untouched.
        msg = str(exc).lower()
        if not any(s in msg for s in ("forward ad", "forward-mode", "jvp")):
            raise
    x = x.detach().requires_grad_(True)
    with torch.enable_grad():
        y = fn(x)
        u = torch.zeros_like(y, requires_grad=True)
        (jtu,) = torch.autograd.grad(y, x, grad_outputs=u, create_graph=True)
        (jv,) = torch.autograd.grad(jtu, u, grad_outputs=v)
    return jv


# ---------------------------------------------------------------------------
# Derived operators
# ---------------------------------------------------------------------------
class AdjointOperator(Operator):
    """Adjoint $A^H$ (``range -> domain``) of a linear operator.

    Uses the base operator's hand-written :meth:`Operator._adjoint` when
    provided, otherwise the autograd vector-Jacobian product (which is the
    conjugate transpose in PyTorch's complex convention).
    """

    linearity = "linear"

    def __init__(self, op: Operator):
        super().__init__(op.range, op.domain, label=f"{op.label}.T")
        self.op = op
        self.batch_dim = op.batch_dim

    def forward(self, y: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        if "shot_idxs" in kwargs:
            raise NotImplementedError(
                f"[{self.label}] adjoint of a shot-batched call is not "
                "supported; apply the adjoint to full-space data"
            )
        manual = self.op._adjoint(y)
        if manual is not None:
            return manual
        # Differentiable when y requires grad (create_graph), so F.T can sit
        # inside larger differentiable pipelines (e.g. migration misfits).
        needs_graph = y.requires_grad and torch.is_grad_enabled()
        with torch.enable_grad():
            x = self._domain_zeros_like(y).requires_grad_(True)
            ax = self.op.forward(x, **kwargs)
            (aty,) = torch.autograd.grad(
                ax, x, grad_outputs=y if needs_graph else y.detach(),
                create_graph=needs_graph,
            )
        return aty

    def _domain_zeros_like(self, y: torch.Tensor) -> torch.Tensor:
        """Domain zeros on ``y``'s device with precision-matched dtype."""
        dtype = y.dtype
        if self.op.domain.kind == "real" and dtype.is_complex:
            dtype = torch.float64 if dtype == torch.complex128 else torch.float32
        if self.op.domain.kind == "complex" and not dtype.is_complex:
            dtype = runtime.complex_dtype(dtype)
        return self.op.domain.zeros(device=y.device, dtype=dtype)

    def adjoint(self) -> Operator:
        """$(A^H)^H = A$."""
        return self.op


class LinearizedOperator(Operator):
    """Jacobian ``J = dA/dm |_{m0}`` of an operator as a linear map.

    Forward is a Jacobian-vector product; the adjoint is the
    vector-Jacobian product — both via ``torch.func``/autograd.
    The linearization point is stored detached.
    """

    linearity = "linear"

    def __init__(self, op: Operator, m0: torch.Tensor):
        super().__init__(op.domain, op.range, label=f"{op.label}.linearize")
        if runtime.validation() == "strict":
            op.domain.check_vector(m0)
        self.op = op
        self.batch_dim = op.batch_dim
        self.register_buffer("m0", m0.detach().clone())

    def forward(self, dm: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        if kwargs:
            def fn(m: torch.Tensor) -> torch.Tensor:
                return self.op.forward(m, **kwargs)
        else:
            fn = self.op._forward_only
        return _jvp(fn, self.m0, dm)

    def _adjoint(self, dd: torch.Tensor) -> torch.Tensor:
        needs_graph = dd.requires_grad and torch.is_grad_enabled()
        with torch.enable_grad():
            m = self.m0.detach().clone().requires_grad_(True)
            d = self.op.forward(m)
            (jt_dd,) = torch.autograd.grad(
                d, m, grad_outputs=dd if needs_graph else dd.detach(),
                create_graph=needs_graph,
            )
        return jt_dd


class CompositeOperator(Operator):
    """Composition ``C = A @ B``, ``C(x) = A(B(x))``."""

    def __init__(self, A: Operator, B: Operator):
        B.range.check_space(A.domain)
        self.linearity = _combine_linearity(A.linearity, B.linearity)
        super().__init__(B.domain, A.range, label=f"({A.label} @ {B.label})")
        self.A, self.B = A, B
        self.batch_dim = B.batch_dim

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.A(self.B(x, **kwargs), **kwargs)

    def adjoint(self) -> Operator:
        if self.linearity != "linear":
            return super().adjoint()  # raises with guidance
        return CompositeOperator(self.B.adjoint(), self.A.adjoint())


class AdditiveOperator(Operator):
    """Sum ``C = A + B``, ``C(x) = A(x) + B(x)`` on matching spaces."""

    def __init__(self, A: Operator, B: Operator):
        A.domain.check_space(B.domain)
        A.range.check_space(B.range)
        self.linearity = _combine_linearity(A.linearity, B.linearity)
        super().__init__(A.domain, A.range, label=f"({A.label} + {B.label})")
        self.A, self.B = A, B
        self.batch_dim = A.batch_dim

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.A(x, **kwargs) + self.B(x, **kwargs)

    def adjoint(self) -> Operator:
        if self.linearity != "linear":
            return super().adjoint()
        return AdditiveOperator(self.A.adjoint(), self.B.adjoint())


class ScaledOperator(Operator):
    """Scalar scaling ``C = c * A``, ``C(x) = c A(x)``."""

    def __init__(self, A: Operator, val: int | float | complex):
        if isinstance(val, Operator):  # pragma: no cover — guarded upstream
            raise TypeError("scale must be a scalar")
        if isinstance(val, complex) and val.imag != 0 and A.range.kind == "real":
            raise ValueError(
                f"[{A.label}] complex scale {val} on a real-kind range; "
                "the scaled output would leave the space"
            )
        self.linearity = A.linearity
        super().__init__(A.domain, A.range, label=f"({val} * {A.label})")
        self.A = A
        self.val = complex(val) if isinstance(val, complex) else float(val)
        self.batch_dim = A.batch_dim

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.val * self.A(x, **kwargs)

    def adjoint(self) -> Operator:
        if self.linearity != "linear":
            return super().adjoint()
        c = self.val.conjugate() if isinstance(self.val, complex) else self.val
        return ScaledOperator(self.A.adjoint(), c)


class BiasOperator(Operator):
    """Affine shift ``C(x) = A(x) + b`` (the ``A + tensor`` spelling)."""

    def __init__(self, A: Operator, bias: torch.Tensor | float | int):
        self.linearity = "nonlinear" if A.linearity == "nonlinear" else "affine"
        super().__init__(A.domain, A.range, label=f"({A.label} + bias)")
        self.A = A
        self.batch_dim = A.batch_dim
        bias_t = torch.as_tensor(bias)
        if bias_t.dtype not in (torch.float32, torch.float64) and not (
            bias_t.dtype.is_complex
        ):
            bias_t = bias_t.to(runtime.get_dtype())
        try:
            if torch.broadcast_shapes(bias_t.shape, A.range.shape) != A.range.shape:
                raise ValueError
        except (RuntimeError, ValueError):
            raise ValueError(
                f"bias of shape {tuple(bias_t.shape)} does not broadcast to "
                f"the range shape {A.range.shape}"
            ) from None
        self.register_buffer("bias", bias_t)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.A(x, **kwargs) + self.bias

    def linearize(self, m0: torch.Tensor) -> Operator:
        """The bias vanishes under differentiation: J_C = J_A."""
        return self.A.linearize(m0)
