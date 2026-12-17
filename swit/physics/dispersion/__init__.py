r"""Surface-wave dispersion: phase velocity, group velocity, ellipticity.

Pure PyTorch, differentiable by construction, batched, GPU-resident and
``torch.compile``-able — written the way :mod:`swit.physics.deepsem` is written.
It replaces an operator that wrapped ``disba`` (a numba port of Herrmann's
surf96) behind a finite-difference Jacobian.

How it works, and why that matters
----------------------------------
*Dispersion function.*  Dunkin's second-compound formulation, but assembled
generically from the 2x2 minors of the 4x4 Haskell propagator rather than from
hand-expanded delta-matrix algebra.  The propagator itself is the
Lagrange-Sylvester polynomial in :math:`A` — a cubic, because :math:`A^2` has
exactly the two eigenvalues :math:`k^2-\omega^2/v_p^2` and
:math:`k^2-\omega^2/v_s^2`, which can never coincide for :math:`v_p>v_s`.  One
expression therefore covers :math:`c<v_s`, :math:`c=v_s` and :math:`c>v_s` with
no case split, no complex arithmetic and no removable singularity — the source
of most of the branching in surf96-style codes.  Overflow is handled
analytically by factoring :math:`e^{\max(r_\alpha,r_\beta)h}` out of each layer
before any product is formed.  It validates against the exact half-space
Rayleigh root and the exact two-layer Love relation to machine precision.

*Root finding.*  A dense geometric phase-velocity scan finds every mode at every
period in one vectorised call, with the k-th mode selected by a ``searchsorted``
over the running count of sign changes instead of a sequential continuation from
the previous period.  Fixed bisection then refines them.  Nothing is
data-dependent, so the whole solve is one static graph.

*Gradients.*  The implicit function theorem, as a differentiable layer: the
converged root is re-attached with a value/gradient split, so
:math:`\partial c/\partial\theta = -\partial_\theta F/\partial_c F` comes out of
ordinary autograd.  Exact for ``vp``, ``vs``, ``rho`` *and* layer thickness, at
the cost of one extra kernel evaluation rather than
``2 * nlayer * len(grad_fields)`` forward solves.  Group velocity follows from
the same theorem — :math:`U = c/(1 + (T/c)\,\partial_T c)` with
:math:`\partial_T c = -F_{,T}/F_{,c}` — so it is analytic rather than a
difference of two neighbouring solves.

Layout
------
:mod:`~swit.physics.dispersion.kernels`
    Differentiable numerics; no ``swit`` imports, unit-testable alone.
:mod:`~swit.physics.dispersion.roots`
    Batched bracketing, bisection and the implicit-differentiation layer.
:mod:`~swit.physics.dispersion.functional`
    Stateless ``dispersion`` and its named views ``phase_velocity`` /
    ``group_velocity`` / ``ellipticity``, batched over leading dimensions.
:mod:`~swit.physics.dispersion.propagator`
    The operator: spaces, buffers, options, ``torch.compile`` wiring.

Examples
--------
>>> import torch
>>> from swit.physics import DispersionPropagator
>>> F = DispersionPropagator([500.0, 1000.0, 0.0], [1.0, 2.0, 4.0])
>>> m = torch.tensor([[1800.0, 3000.0, 5000.0],
...                   [1000.0, 1700.0, 2900.0],
...                   [1900.0, 2200.0, 2600.0]], requires_grad=True)
>>> c = F(m)
>>> c.sum().backward()

References
----------
Dunkin, J. W. (1965). Computation of modal solutions in layered elastic media
at high frequencies. BSSA, 55(2), 335-358.
Haskell, N. A. (1953). The dispersion of surface waves on multilayered media.
BSSA, 43(1), 17-34.
Herrmann, R. B. (2013). Computer Programs in Seismology. SRL, 84(6), 1081-1088.
Luu, K. (2021). disba. https://github.com/keurfonluu/disba
"""

from swit.physics.dispersion.functional import (
    QUANTITIES,
    WAVES,
    dispersion,
    ellipticity,
    group_velocity,
    phase_velocity,
    secular_function,
)
from swit.physics.dispersion.propagator import (
    COMPILE_MODES,
    VELOCITY_TYPES,
    DispersionPropagator,
)

__all__ = [
    # option vocabularies
    "COMPILE_MODES",
    "QUANTITIES",
    "VELOCITY_TYPES",
    "WAVES",
    # operator
    "DispersionPropagator",
    # functional API
    "dispersion",
    "ellipticity",
    "group_velocity",
    "phase_velocity",
    "secular_function",
]
