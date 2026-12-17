"""Structured (block) operators over ProductSpace elements.

Contents: :class:`BlockDiagonal`, :class:`VStack`, :class:`HStack`,
:class:`Block`, :class:`Difference` — the combinators behind joint
inversion (``VStack([F_fwi, F_eikonal])``), time-lapse / monitoring
(``BlockDiagonal([F0, F1])`` with ``Difference`` coupling), and
multi-parameter coupling via general ``Block`` matrices.

Conventions
-----------
- Elements of a :class:`~swit.core.spaces.ProductSpace` are handled in
  their **flat canonical form**. Forwards also accept a sequence
  of per-part tensors (normalized via ``ProductSpace.to_flat``); children
  always receive and return structured part tensors.
- Extra keyword arguments are forwarded verbatim to every child, so
  per-call options (``wavelet=...``, ``shot_idxs=...``) flow through.
  **Batched validation with ``shot_idxs`` is not supported on the
  combinators themselves**: ``Operator._check_in_space`` would subset a
  ProductSpace along ``batch_dim``, which is meaningless on the flat
  concatenation. Shot-batched stacked physics must run under
  ``runtime.validation("off")`` or with full batches for now.
- Operator-level structure vs ``JointProblem``: stack
  operators (``VStack``/``BlockDiagonal``) when a *single misfit*
  applies across the stacked ProductSpace data; use a ``JointProblem``
  when the parts need different misfits, weights, preprocessors, or
  observed datasets.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from swit.core.spaces import ProductSpace, VectorSpace

# _combine_linearity is package-private on purpose: importing it here (legal
# inside swit.operators) keeps a single definition of the linearity lattice
# instead of a re-implementation drifting out of sync.
from swit.operators.base import Operator, _combine_linearity

__all__ = ["Block", "BlockDiagonal", "Difference", "HStack", "VStack"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _check_ops(ops: Sequence[Operator], who: str) -> list[Operator]:
    ops = list(ops)
    if not ops:
        raise ValueError(f"{who} needs at least one operator")
    for op in ops:
        if not isinstance(op, Operator):
            raise TypeError(
                f"{who} entries must be Operators, got {type(op).__name__}"
            )
    return ops


def _resolve_product(
    given: ProductSpace | None,
    parts: Sequence[VectorSpace],
    who: str,
    what: str,
) -> ProductSpace:
    """Use ``given`` (validated part-wise) or derive from child spaces."""
    if given is None:
        return ProductSpace(parts, label=f"{who}.{what}")
    if not isinstance(given, ProductSpace):
        raise TypeError(
            f"{who} {what} must be a ProductSpace, got {type(given).__name__}"
        )
    if given.nparts != len(parts):
        raise ValueError(
            f"{who} {what} has {given.nparts} parts, expected {len(parts)}"
        )
    for have, want in zip(given.parts, parts, strict=True):
        have.check_space(want)
    return given


def _label(kind: str, ops: Sequence[Operator]) -> str:
    return f"{kind}({', '.join(op.label for op in ops)})"


# ---------------------------------------------------------------------------
# Combinators
# ---------------------------------------------------------------------------
class BlockDiagonal(Operator):
    """Diagonal operator matrix: part i of the input through ``ops[i]``.

    ``diag(A_0, ..., A_k)`` maps ``ProductSpace([A_i.domain])`` to
    ``ProductSpace([A_i.range])`` — e.g. time-lapse vintages
    ``BlockDiagonal([F0, F1])`` modeling both surveys at once.

    Parameters
    ----------
    ops : sequence of Operator
        Per-part operators (each may be linear, affine, or nonlinear;
        the combinator derives its linearity class).
    domain, range : ProductSpace, optional
        Existing spaces to reuse (validated part-wise against the child
        spaces); derived from the children when omitted.
    label : str, optional
        Operator label.

    Examples
    --------
    >>> BD = BlockDiagonal([F0, F1])
    >>> d01 = BD(vintages.concat([m0, m1]))    # flat stacked data
    """

    def __init__(
        self,
        ops: Sequence[Operator],
        domain: ProductSpace | None = None,
        range: ProductSpace | None = None,
        label: str | None = None,
    ):
        ops = _check_ops(ops, "BlockDiagonal")
        self.linearity = _combine_linearity(*(op.linearity for op in ops))
        dom = _resolve_product(
            domain, [op.domain for op in ops], "blockdiag", "domain"
        )
        rng = _resolve_product(
            range, [op.range for op in ops], "blockdiag", "range"
        )
        super().__init__(dom, rng, label or _label("blockdiag", ops))
        self.ops = nn.ModuleList(ops)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Split, apply each child to its part, concatenate."""
        parts = self.domain.split(self.domain.to_flat(x))
        outs = [op(p, **kwargs) for op, p in zip(self.ops, parts, strict=True)]
        return self.range.concat(outs)

    def adjoint(self) -> Operator:
        """$diag(A_i)^H = diag(A_i^H)$ (linear children only)."""
        if self.linearity != "linear":
            return super().adjoint()  # raises with guidance
        # Swap this operator's own spaces so custom domain/range metadata
        # survives: BD.T.range == BD.domain exactly, not a rebuilt default.
        return BlockDiagonal(
            [op.adjoint() for op in self.ops],
            domain=self.range,
            range=self.domain,
            label=f"{self.label}.T",
        )


class VStack(Operator):
    """Vertical stack: one input, stacked outputs ``[A_0(x); ...; A_k(x)]``.

    All children share the same domain; the range is the ProductSpace of
    the child ranges — e.g. joint two-physics inversion
    ``VStack([F_fwi, F_eikonal])`` mapping one model to (waveform data,
    traveltimes).

    Parameters
    ----------
    ops : sequence of Operator
        Children with pairwise-compatible domains (``check_space``).
    label : str, optional
        Operator label.

    Notes
    -----
    The adjoint is the :class:`HStack` of the child adjoints — the sum of
    per-part back-projections: ``VStack(A_i).T @ y`` $= \\sum_i A_i^H y_i$.
    """

    def __init__(self, ops: Sequence[Operator], label: str | None = None):
        ops = _check_ops(ops, "VStack")
        for op in ops[1:]:
            ops[0].domain.check_space(op.domain)
        self.linearity = _combine_linearity(*(op.linearity for op in ops))
        rng = ProductSpace([op.range for op in ops], label="vstack.range")
        super().__init__(ops[0].domain, rng, label or _label("vstack", ops))
        self.ops = nn.ModuleList(ops)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Apply every child to ``x`` and concatenate the outputs."""
        outs = [op(x, **kwargs) for op in self.ops]
        return self.range.concat(outs)

    def adjoint(self) -> Operator:
        """$VStack(A_i)^H = HStack(A_i^H)$ (linear children only)."""
        if self.linearity != "linear":
            return super().adjoint()
        return HStack([op.adjoint() for op in self.ops], label=f"{self.label}.T")


class HStack(Operator):
    """Horizontal stack: ``[A_0, ..., A_k]`` maps parts to one summed output.

    ``HStack(A_i)(x)`` $= \\sum_i A_i(x_i)$ with ``x`` in
    ``ProductSpace([A_i.domain])``; all children share the same range.

    Parameters
    ----------
    ops : sequence of Operator
        Children with pairwise-compatible ranges (``check_space``).
    label : str, optional
        Operator label.

    Notes
    -----
    The adjoint is the :class:`VStack` of the child adjoints:
    ``HStack(A_i).T @ y`` $= [A_0^H y; \\ldots; A_k^H y]$.
    """

    def __init__(self, ops: Sequence[Operator], label: str | None = None):
        ops = _check_ops(ops, "HStack")
        for op in ops[1:]:
            ops[0].range.check_space(op.range)
        self.linearity = _combine_linearity(*(op.linearity for op in ops))
        dom = ProductSpace([op.domain for op in ops], label="hstack.domain")
        super().__init__(dom, ops[0].range, label or _label("hstack", ops))
        self.ops = nn.ModuleList(ops)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Split ``x`` into parts and sum the children's outputs."""
        parts = self.domain.split(self.domain.to_flat(x))
        y = self.ops[0](parts[0], **kwargs)
        for op, p in zip(self.ops[1:], parts[1:], strict=True):
            y = y + op(p, **kwargs)
        return y

    def adjoint(self) -> Operator:
        """$HStack(A_i)^H = VStack(A_i^H)$ (linear children only)."""
        if self.linearity != "linear":
            return super().adjoint()
        return VStack([op.adjoint() for op in self.ops], label=f"{self.label}.T")


class Block(Operator):
    """General operator matrix: output part ``i`` is $\\sum_j op_{ij}(x_j)$.

    Parameters
    ----------
    rows : sequence of sequences of (Operator or None)
        The operator matrix, row-major. ``None`` entries are structural
        zero blocks (they contribute nothing and cost nothing); use
        ``swit.operators.basic.Zero`` only when an explicit zero map is
        needed to define a space.
    label : str, optional
        Operator label.

    Notes
    -----
    The domain is the ProductSpace of the column domains and the range
    the ProductSpace of the row ranges, each inferred from any non-None
    operator and validated for consistency across its column/row. A row
    or column of all ``None`` is rejected (its space would be undefined).
    The adjoint is the transposed matrix of adjoints.

    Examples
    --------
    Time-lapse $(m_0, \\delta m)$ parameterization:

    >>> B = Block([[I, None], [I, I]])      # (m0, dm) -> (m0, m0 + dm)
    """

    def __init__(
        self,
        rows: Sequence[Sequence[Operator | None]],
        label: str | None = None,
    ):
        blocks = [list(row) for row in rows]
        if not blocks or not blocks[0]:
            raise ValueError("Block needs at least one row and one column")
        ncols = len(blocks[0])
        for i, row in enumerate(blocks):
            if len(row) != ncols:
                raise ValueError(
                    f"Block rows must have equal length: row {i} has "
                    f"{len(row)} entries, expected {ncols}"
                )
            for j, op in enumerate(row):
                if op is not None and not isinstance(op, Operator):
                    raise TypeError(
                        f"Block entry ({i}, {j}) must be an Operator or "
                        f"None, got {type(op).__name__}"
                    )
        col_domains = []
        for j in range(ncols):
            col_ops = [row[j] for row in blocks if row[j] is not None]
            if not col_ops:
                raise ValueError(
                    f"Block column {j} is all None — its domain is "
                    "undefined; use swit.operators.basic.Zero for an "
                    "explicit zero map"
                )
            for op in col_ops[1:]:
                col_ops[0].domain.check_space(op.domain)
            col_domains.append(col_ops[0].domain)
        row_ranges = []
        for i, row in enumerate(blocks):
            row_ops = [op for op in row if op is not None]
            if not row_ops:
                raise ValueError(
                    f"Block row {i} is all None — its range is undefined; "
                    "use swit.operators.basic.Zero for an explicit zero map"
                )
            for op in row_ops[1:]:
                row_ops[0].range.check_space(op.range)
            row_ranges.append(row_ops[0].range)
        flat_ops = [op for row in blocks for op in row if op is not None]
        self.linearity = _combine_linearity(*(op.linearity for op in flat_ops))
        dom = ProductSpace(col_domains, label="block.domain")
        rng = ProductSpace(row_ranges, label="block.range")
        super().__init__(
            dom, rng, label or f"block[{len(blocks)}x{ncols}]"
        )
        self._blocks = blocks
        self.ops = nn.ModuleList(flat_ops)  # registers children as modules

    @property
    def blocks(self) -> tuple[tuple[Operator | None, ...], ...]:
        """The operator matrix, row-major (``None`` = zero block)."""
        return tuple(tuple(row) for row in self._blocks)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Row-wise sums of the applied blocks."""
        parts = self.domain.split(self.domain.to_flat(x))
        outs = []
        for row in self._blocks:
            acc: torch.Tensor | None = None
            for op, p in zip(row, parts, strict=True):
                if op is None:
                    continue
                term = op(p, **kwargs)
                acc = term if acc is None else acc + term
            outs.append(acc)
        return self.range.concat(outs)

    def adjoint(self) -> Operator:
        """Transposed matrix of adjoints (linear children only)."""
        if self.linearity != "linear":
            return super().adjoint()
        nrows = len(self._blocks)
        ncols = len(self._blocks[0])
        rows_t: list[list[Operator | None]] = [
            [
                None
                if self._blocks[i][j] is None
                else self._blocks[i][j].adjoint()
                for i in range(nrows)
            ]
            for j in range(ncols)
        ]
        return Block(rows_t, label=f"{self.label}.T")


class Difference(Operator):
    """Difference of a two-part element: ``[-I, I]`` — second minus first.

    ``Difference(M)`` maps ``ProductSpace([M, M])`` to ``M`` with
    ``D((x0, x1)) = x1 - x0``. With time-lapse vintages in order
    ``[m0, m1]`` (baseline first) this is the monitoring update
    ``m1 - m0``.

    Parameters
    ----------
    space : VectorSpace
        The part space. May itself be a ProductSpace (multi-field
        vintages); the difference is then computed and returned in flat
        canonical form.
    label : str, optional
        Operator label.

    Notes
    -----
    Linear; the hand-written adjoint is $D^H y = (-y, y)$ concatenated.
    """

    linearity = "linear"

    def __init__(self, space: VectorSpace, label: str | None = None):
        dom = ProductSpace([space, space], label=f"({space.label} x 2)")
        super().__init__(dom, space, label or f"diff({space.label})")
        self._flat_out = isinstance(space, ProductSpace)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """``x1 - x0`` for the flat (or per-part) two-part input."""
        flat = self.domain.to_flat(x)
        s = self.range.size
        d = flat[s:] - flat[:s]
        return d if self._flat_out else d.view(self.range.shape)

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """$D^H y$ = ``concat(-y, y)`` (flat, in domain order [x0, x1])."""
        y = y.reshape(-1)
        return torch.cat([-y, y])
