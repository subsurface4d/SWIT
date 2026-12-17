"""Map base class: parameter space -> model space.

Everything
in this package is a **map** — a :class:`Map` operator whose ``domain`` is
the parameter space and whose ``range`` is a
:class:`~swit.core.spaces.ModelSpace` — and prose/docs always call the
vector ``m``, never "the model" bare.

Maps compose with the full operator algebra (``physics @ map``, sums,
scalings) and are verified by the same dot-product / Jacobian law tests as
every other :class:`~swit.operators.base.Operator`.
"""

from __future__ import annotations

from typing import Any

import torch

from swit.core import runtime
from swit.core.spaces import ModelSpace, VectorSpace
from swit.operators.base import Operator

__all__ = ["Map"]


class Map(Operator):
    """Abstract parameter→model map ``m_phy = M(m)``.

    A ``Map`` is an :class:`~swit.operators.base.Operator` from an
    optimization *parameter* space (coefficients, control points, physical
    fields in an alternative parameterization) to the physical grid the
    solvers consume. The range is always a
    :class:`~swit.core.spaces.ModelSpace`, so field bookkeeping
    (``range.fields``) travels with the map.

    Parameters
    ----------
    domain : VectorSpace
        Parameter space (e.g. control points, coefficients, or a
        :class:`~swit.core.spaces.ModelSpace` in other physical fields).
    range : ModelSpace
        Physical grid space, e.g. fields ``("vp",)`` for acoustic or
        ``("vp", "vs", "ro")`` for elastic models.
    label : str, optional
        Descriptive name (defaults to the class name).

    Raises
    ------
    TypeError
        If ``range`` is not a :class:`~swit.core.spaces.ModelSpace`.

    Notes
    -----
    Subclasses implement :meth:`forward` and declare their ``linearity``
    class; linear maps are covered by the dot-product test and nonlinear
    maps by the Jacobian test at a physical linearization point.
    """

    def __init__(
        self,
        domain: VectorSpace,
        range: ModelSpace,
        label: str | None = None,
    ):
        if not isinstance(range, ModelSpace):
            raise TypeError(
                f"Map range must be a ModelSpace, got {type(range).__name__}"
            )
        super().__init__(domain, range, label=label)
        runtime.logger.debug(
            "initialized %s: %s -> %s", self.label, domain.shape, range.shape
        )

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Transform the parameter vector ``m`` into the physical model.

        Parameters
        ----------
        m : torch.Tensor
            Parameter vector in ``domain``.
        **kwargs
            Ignored; accepted so maps compose transparently inside
            operator chains that forward extra keywords.

        Returns
        -------
        torch.Tensor
            Physical model in ``range``.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement forward()")
