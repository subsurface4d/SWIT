r"""Vertical-gravity backend (closed-form, pure numpy/torch), 2-D and 3-D.

A differentiable potential-field propagator that complements the seismic
physics: it maps a **density** model on the standard regular-grid
:class:`~swit.core.spaces.ModelSpace` to the vertical gravity anomaly
:math:`g_z` at a set of observation stations, over a plain
:class:`~swit.core.spaces.VectorSpace` with one axis ``(station,)``. Density is
the natural bridge to the seismic parameters — tie it to velocity through the
rock-physics models or a structural (cross-gradient) coupling for joint
inversion — so gravity slots straight into a
:class:`~swit.problem.problem.JointProblem` alongside a waveform or traveltime
term.

**One implementation, both dimensions.** 2-D (infinite strike) and 3-D differ
only in which closed-form prism kernel is summed, so a single
:class:`~swit.physics.gravity.propagator.GravityPropagator` reads its
dimensionality off the model space, exactly like the eikonal backend.

Physics
-------
The vertical attraction of a uniform-density right rectangular prism has an
exact closed form — Nagy (1966) / Plouff (1976) in 3-D, and its infinite-strike
limit in 2-D (see :mod:`~swit.physics.gravity.kernel`). Summed over a grid of
node-centred cells this makes the forward map **linear**,

.. math::
    g = S\,\rho,

where the sensitivity matrix :math:`S` (station x cell) depends only on the
survey geometry, not on the density. It is assembled once, in float64, and
cached on the compute device.

Gradients
---------
Because the map is linear, the operator declares ``linearity = "linear"``: it
carries a hand-written adjoint :math:`S^\top` (scattered back into the density
field), ``F.T`` is available directly, ``F.linearize(m0)`` returns ``F``
itself, and :meth:`~swit.operators.base.Operator.dot_product_test` runs the
exact adjoint identity :math:`\langle S\rho, y\rangle = \langle \rho, S^\top
y\rangle` rather than a linearized Jacobian test. Autograd through the matmul
gives the same gradient the hand-written adjoint does; the tests assert they
agree, and both agree with central finite differences of the whole forward.

Conventions and limits
-----------------------
- ``z`` is depth (positive down) and ``g_z`` is the downward attraction,
  positive for positive density below the station. SI output (m/s^2) by
  default; ``options={"units": "mGal"}`` scales to milligal.
- The density field is the **anomalous** density: pass a contrast for an
  anomaly, absolute density for the full field. The operator is agnostic — it
  applies :math:`S` to whatever density field it is given.
- The closed form assumes stations **outside** the cells (surface / airborne /
  borehole geometry); a station inside the model volume is warned about.
- The sensitivity is **dense** (``nstation * prod(n)`` elements). It is reused
  across inversion iterations for free (model-independent), but assemble it on
  the device you invert on and mind the 3-D memory footprint.
"""

from swit.physics.gravity.kernel import (
    G_NEWTON,
    MGAL_PER_SI,
    sensitivity_matrix,
)
from swit.physics.gravity.propagator import GravityPropagator

__all__ = [
    # constants
    "G_NEWTON",
    "MGAL_PER_SI",
    # propagator
    "GravityPropagator",
    # kernel / assembly (QC, custom geometries, benchmarking)
    "sensitivity_matrix",
]
