"""Analytical wave-propagation backend.

Two complementary references for validating the numerical propagators:

- :class:`AnalyticalPropagator` — a differentiable, time-domain closed-form
  propagator for a moment-tensor point source in a homogeneous isotropic elastic
  medium (near-, intermediate-, and far-field terms of Aki & Richards, 2002),
  driven by an :class:`~swit.core.acquisition.Acquisition`.
- :mod:`~swit.physics.analytical.greens` — a frequency-domain family of
  closed-form full-space responses (acoustic, isotropic elastic, viscoelastic,
  and anisotropic / visco-anisotropic plane waves) synthesized from the
  free-space Green's function, for absolute-amplitude, attenuation, and
  dispersion checks.

Pure torch for the propagator; pure NumPy/SciPy for the frequency-domain family.
"""

from swit.physics.analytical.elastic import AnalyticalPropagator
from swit.physics.analytical.greens import (
    acoustic_force_response,
    anisotropic_response,
    christoffel,
    complex_velocity,
    elastic_response,
    greens,
    group_curve,
    moment_tensor_zyx,
    phase_velocities,
    scalar_response,
    spectrum,
    thomsen_to_cij,
    visco_anisotropic_response,
    viscoelastic_response,
)

__all__ = [
    "AnalyticalPropagator",
    "acoustic_force_response",
    "anisotropic_response",
    "christoffel",
    "complex_velocity",
    "elastic_response",
    "greens",
    "group_curve",
    # closed-form reference family
    "moment_tensor_zyx",
    "phase_velocities",
    "scalar_response",
    "spectrum",
    "thomsen_to_cij",
    "visco_anisotropic_response",
    "viscoelastic_response",
]
