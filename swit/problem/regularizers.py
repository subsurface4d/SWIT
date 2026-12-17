"""Model regularizers $R(m)$ built from the operator catalog.

Scalar-valued penalties imposing prior structure (damping, smoothness,
blockiness, structural coupling) on model tensors. All differential
stencils come from :mod:`swit.operators.calculus` — no inline finite
differences — and anisotropic weighting enters through operators
(e.g. :class:`swit.operators.basic.Diagonal`).

Contract
--------
Instances are callables ``reg(m) -> 0-dim tensor``, differentiable w.r.t.
``m``. ``Problem`` evaluates $R$ on the OPTIMIZATION (parameter) model —
the same space the gradient, bounds, and masks live on.

Multi-field models: the calculus operators differentiate the spatial axes
only, so every penalty here is applied per field and summed over fields —
a two-field model contributes the sum of its per-field penalties.

The solver calibrates the regularization weight against the data term,
so the absolute scale of these penalties is immaterial.
"""

from __future__ import annotations

import torch
from torch import nn

from swit.core import runtime
from swit.core.spaces import ModelSpace, VectorSpace
from swit.operators.base import Operator
from swit.operators.calculus import Gradient, Laplacian

__all__ = [
    "CrossGradient",
    "Regularizer",
    "StructureSmoothing",
    "Tikhonov",
    "TotalVariation",
    "available",
    "get",
]


class Regularizer(nn.Module):
    """Base class: a callable model penalty bound to a declared space.

    Regularizers evaluate on the OPTIMIZATION (parameter) model — the
    same space the gradient, bounds, and masks live on.

    Parameters
    ----------
    space : VectorSpace
        Space of the tensors the regularizer evaluates on (the
        optimization :class:`~swit.core.spaces.ModelSpace`).

    Notes
    -----
    Subclasses implement :meth:`forward` returning a 0-dim tensor;
    ``nn.Module.__call__`` provides the callable contract. Inputs are
    validated against ``space`` per ``runtime.validation()``.
    """

    def __init__(self, space: VectorSpace):
        super().__init__()
        if not isinstance(space, VectorSpace):
            raise TypeError(
                f"space must be a VectorSpace, got {type(space).__name__}"
            )
        self.space = space

    def _check(self, m: torch.Tensor) -> None:
        if runtime.validation() != "off":
            self.space.check_vector(m)

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        """Evaluate the penalty; subclasses must implement."""
        raise NotImplementedError


class Tikhonov(Regularizer):
    r"""Tikhonov penalty $R(m) = \|W D^k (m - m_{prior})\|^2$.

    $D^0 = I$ (damping), $D^1$ = :class:`~swit.operators.calculus.Gradient`
    (smoothness), $D^2$ = :class:`~swit.operators.calculus.Laplacian`
    (curvature); derivatives are physical (divided by the grid spacing).
    ``W`` is an optional linear weight operator on $D^k$'s range — e.g. a
    :class:`~swit.operators.basic.Diagonal` for anisotropic/spatially
    varying weights (for ``order=1`` its space carries the leading
    ``grad`` axis, one slot per differentiated axis).

    Parameters
    ----------
    space : VectorSpace
        Evaluation space (the optimization model space).
    order : {0, 1, 2}, optional
        Order ``k`` of the differential operator (default 1).
    weight_op : Operator, optional
        Linear weighting ``W`` applied after $D^k$; its domain must match
        $D^k$'s range.
    m_prior : torch.Tensor, optional
        Reference model subtracted before $D^k$ (default 0). The prior
        applies at every order.

    Raises
    ------
    ValueError
        On an invalid ``order`` or a ``weight_op`` domain mismatch.
    """

    def __init__(
        self,
        space: VectorSpace,
        order: int = 1,
        weight_op: Operator | None = None,
        m_prior: torch.Tensor | None = None,
    ):
        super().__init__(space)
        if order not in (0, 1, 2):
            raise ValueError(f"order must be 0, 1, or 2, got {order}")
        self.order = order

        if order == 0:
            self.deriv: Operator | None = None
            deriv_range = space
        elif order == 1:
            self.deriv = Gradient(space)
            deriv_range = self.deriv.range
        else:
            self.deriv = Laplacian(space)
            deriv_range = self.deriv.range

        if weight_op is not None:
            if not isinstance(weight_op, Operator):
                raise TypeError(
                    "weight_op must be an Operator, got "
                    f"{type(weight_op).__name__}"
                )
            weight_op.domain.check_space(deriv_range)
        self.weight_op = weight_op

        if m_prior is not None:
            if not isinstance(m_prior, torch.Tensor):
                raise TypeError("m_prior must be a torch.Tensor")
            space.check_vector(m_prior)
            self.register_buffer("m_prior", m_prior.detach().clone())
        else:
            self.m_prior = None

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        r"""Return $\|W D^k (m - m_{prior})\|^2$ as a 0-dim tensor."""
        self._check(m)
        r = m if self.m_prior is None else m - self.m_prior
        if self.deriv is not None:
            r = self.deriv(r)
        if self.weight_op is not None:
            r = self.weight_op(r)
        return torch.sum(r**2)

    def __repr__(self) -> str:
        return (
            f"Tikhonov(order={self.order}, "
            f"weighted={self.weight_op is not None}, "
            f"has_prior={self.m_prior is not None})"
        )


class TotalVariation(Regularizer):
    r"""Total-variation penalty, Charbonnier-smoothed.

    $R(m) = \sum \sqrt{|\nabla m|^2 + \mathrm{eps}^2}$ with the discrete
    gradient from
    :class:`~swit.operators.calculus.Gradient` (physical spacing,
    per-field over the spatial axes). The Charbonnier form keeps the
    penalty differentiable at zero gradient while promoting blocky,
    edge-preserving models.

    Parameters
    ----------
    space : VectorSpace
        Evaluation space (the optimization model space).
    eps : float, optional
        Charbonnier smoothing constant (default ``1e-6``; must be > 0).
    """

    def __init__(self, space: VectorSpace, eps: float = 1e-6):
        super().__init__(space)
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}")
        self.eps = float(eps)
        self.grad = Gradient(space)

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        r"""Return $\sum \sqrt{|\nabla m|^2 + \mathrm{eps}^2}$ as a 0-dim tensor."""
        self._check(m)
        g = self.grad(m)  # (naxes, *space.shape)
        mag = torch.sqrt(torch.sum(g**2, dim=0) + self.eps**2)
        return mag.sum()

    def __repr__(self) -> str:
        return f"TotalVariation(eps={self.eps!r})"


class StructureSmoothing(Regularizer):
    r"""Structure-oriented smoothing penalty (directional Tikhonov).

    $R(m) = \sum \left[\, |\nabla m|^2 - (1 - \alpha)\,(n \cdot \nabla
    m)^2 \,\right]$, where ``n`` is a unit vector field **normal** to the
    local structure
    (bedding/layering) and ``alpha`` is the anisotropy. By
    Cauchy-Schwarz the bracket is the squared gradient projected onto
    the structure's tangent plane plus ``alpha`` times the normal
    component: ``alpha=0`` (default) smooths strictly *along* structure
    — sharp contrasts *across* layers cost nothing — and ``alpha=1``
    recovers the isotropic first-order :class:`Tikhonov` penalty.
    Derivatives come from :class:`~swit.operators.calculus.Gradient`
    (physical spacing, per-field over the spatial axes).

    Parameters
    ----------
    space : VectorSpace
        Evaluation space (the optimization model space).
    dip : float or torch.Tensor, optional
        2-D convenience parameterization: structure dip in **radians**
        from the horizontal ``x`` axis, positive rotating toward ``+z``
        (down) — a scalar or a per-cell field on the spatial grid. The
        normal is built as :math:`n = (\cos\theta, -\sin\theta)` on the
        ``(z, x)`` axes. Mutually exclusive with ``normal``; 2-D grids
        only.
    normal : torch.Tensor, optional
        Explicit unit-normal field ``(naxes, *grid)`` over the
        differentiated axes (any dimensionality); normalized internally.
        Mutually exclusive with ``dip``.
    anisotropy : float, optional
        Cross-structure fraction ``alpha`` in ``[0, 1]`` (default 0.0).

    Raises
    ------
    ValueError
        If neither or both of ``dip``/``normal`` are given, ``dip`` is
        used on a non-2-D grid, ``anisotropy`` is outside ``[0, 1]``,
        or ``normal`` contains a zero vector.

    References
    ----------
    Fomel, S. (2007). Shaping regularization in geophysical-estimation
    problems. Geophysics, 72(2), R29-R36.
    Hale, D. (2009). Structure-oriented smoothing and semblance. CWP
    Report 635, Colorado School of Mines.
    """

    def __init__(
        self,
        space: VectorSpace,
        dip: float | torch.Tensor | None = None,
        *,
        normal: torch.Tensor | None = None,
        anisotropy: float = 0.0,
    ):
        super().__init__(space)
        if not 0.0 <= anisotropy <= 1.0:
            raise ValueError(
                f"anisotropy must be in [0, 1], got {anisotropy}"
            )
        self.anisotropy = float(anisotropy)
        self.grad = Gradient(space)

        grid = (
            tuple(ax.n for ax in space.spatial_axes)
            if isinstance(space, ModelSpace)
            else tuple(space.shape)
        )
        naxes = len(grid)

        if (dip is None) == (normal is None):
            raise ValueError(
                "pass exactly one of dip= (2-D grids) or normal= "
                "(explicit unit-normal field)"
            )
        if dip is not None:
            if naxes != 2:
                raise ValueError(
                    f"dip= needs a 2-D spatial grid, got {naxes}-D; "
                    "pass normal= instead"
                )
            theta = torch.as_tensor(
                dip, dtype=runtime.get_dtype(), device=runtime.get_device()
            ).broadcast_to(grid)
            n = torch.stack([torch.cos(theta), -torch.sin(theta)])
        else:
            n = torch.as_tensor(
                normal, dtype=runtime.get_dtype(), device=runtime.get_device()
            )
            if tuple(n.shape) != (naxes, *grid):
                raise ValueError(
                    f"normal must have shape {(naxes, *grid)}, got "
                    f"{tuple(n.shape)}"
                )
            norm = torch.linalg.vector_norm(n, dim=0, keepdim=True)
            if bool((norm == 0).any()):
                raise ValueError("normal contains a zero vector")
            n = n / norm
        # Broadcast over the non-differentiated leading axes (fields).
        lead = self.space.ndim - naxes
        self.register_buffer(
            "normal_field", n.reshape(naxes, *([1] * lead), *grid)
        )

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        r"""Return $\sum [|\nabla m|^2 - (1-\alpha)(n\cdot\nabla m)^2]$."""
        self._check(m)
        g = self.grad(m)  # (naxes, *space.shape)
        gn = (g * self.normal_field).sum(dim=0)
        iso = (g**2).sum(dim=0)
        return (iso - (1.0 - self.anisotropy) * gn**2).sum()

    def __repr__(self) -> str:
        return (
            f"StructureSmoothing(anisotropy={self.anisotropy!r})"
        )


class CrossGradient(Regularizer):
    r"""Cross-gradient structural coupling between two fields.

    The penalty is $R(m_1, m_2) = \sum \lVert \nabla m_1 \times \nabla
    m_2 \rVert^2$, which penalizes non-parallel gradients between two
    fields (Gallardo & Meju,
    2003): the penalty vanishes where the fields' level sets align,
    enforcing structural similarity in joint inversion without linking
    parameter values. In 2-D the cross product is the scalar
    $\partial_z m_1\,\partial_x m_2 - \partial_x m_1\,\partial_z m_2$;
    in 3-D the full 3-component cross product is used.

    Parameters
    ----------
    space : VectorSpace
        Either a two-field :class:`~swit.core.spaces.ModelSpace`
        (``nfields == 2`` — calls take the concatenated model ``(2, nz,
        [ny,] nx)``) or the per-field spatial space shared by both fields
        (calls then pass two tensors).

    Notes
    -----
    Calling conventions::

        reg(m)         # m: (2, nz, [ny,] nx) — two-field ModelSpace
        reg(m1, m2)    # per-field tensors on the shared spatial grid
    """

    def __init__(self, space: VectorSpace):
        super().__init__(space)
        if isinstance(space, ModelSpace):
            if space.nfields not in (1, 2):
                raise ValueError(
                    "CrossGradient expects a 2-field ModelSpace (or a "
                    f"per-field space), got {space.nfields} fields"
                )
            self._pair_input = space.nfields == 2
            field_space = VectorSpace(
                axes=space.spatial_axes,
                label=f"field({space.label})",
            )
        else:
            self._pair_input = False
            field_space = space
        if field_space.ndim not in (2, 3):
            raise ValueError(
                "CrossGradient needs a 2-D or 3-D per-field grid, got "
                f"{field_space.ndim}-D"
            )
        self.field_space = field_space
        self.grad = Gradient(field_space)

    def forward(
        self, m: torch.Tensor, m2: torch.Tensor | None = None
    ) -> torch.Tensor:
        r"""Return $\sum |\nabla m_1 \times \nabla m_2|^2$ as a 0-dim tensor.

        Parameters
        ----------
        m : torch.Tensor
            Concatenated two-field model ``(2, *grid)`` when ``m2`` is
            omitted, else the first field on the per-field grid.
        m2 : torch.Tensor, optional
            Second field on the per-field grid.
        """
        if m2 is None:
            if not self._pair_input:
                raise ValueError(
                    "single-tensor calls need a 2-field ModelSpace; pass "
                    "two per-field tensors instead"
                )
            self._check(m)
            m1, m2 = m[0], m[1]
        else:
            if runtime.validation() != "off":
                self.field_space.check_vector(m)
                self.field_space.check_vector(m2)
            m1 = m
        g1 = self.grad(m1)  # (naxes, *grid)
        g2 = self.grad(m2)
        if g1.shape[0] == 2:
            t = g1[0] * g2[1] - g1[1] * g2[0]
            return torch.sum(t**2)
        c0 = g1[1] * g2[2] - g1[2] * g2[1]
        c1 = g1[2] * g2[0] - g1[0] * g2[2]
        c2 = g1[0] * g2[1] - g1[1] * g2[0]
        return torch.sum(c0**2 + c1**2 + c2**2)

    def __repr__(self) -> str:
        return (
            f"CrossGradient(grid={self.field_space.shape})"
        )


_REGISTRY: dict[str, type[Regularizer]] = {
    "tikhonov": Tikhonov,
    "tv": TotalVariation,
    "structure_smoothing": StructureSmoothing,
    "cross_gradient": CrossGradient,
}


def get(name: str) -> type[Regularizer]:
    """Look up a regularizer class by its lowercase name.

    Parameters
    ----------
    name : str
        One of ``"tikhonov"``, ``"tv"``, ``"structure_smoothing"``,
        ``"cross_gradient"`` (case-insensitive).

    Returns
    -------
    type[Regularizer]
        The regularizer class — instantiate it with a space and
        hyperparameters, e.g. ``get("tikhonov")(space, order=2)``.

    Raises
    ------
    ValueError
        If ``name`` is unknown.
    """
    try:
        return _REGISTRY[name.lower()]
    except KeyError:
        raise ValueError(
            f"unknown regularizer {name!r}; available: {sorted(_REGISTRY)}"
        ) from None


def available() -> tuple[str, ...]:
    """Registry names resolvable by :func:`get` (and by the workflow config)."""
    return tuple(sorted(_REGISTRY))
