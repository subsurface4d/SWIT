"""Deepwave finite-difference wave-propagation backend.

Core forward-modeling engines of SWIT: thin, batched wrappers around
deepwave's scalar, variable-density acoustic, isotropic elastic, and scalar
Born propagators. Construction follows the standard contract
``Propagator(model_space, acquisition, **options)``; evaluation is
``F(m, shot_idxs=..., wavelet=...) -> (ncomp, nsrc, nrec, nt)`` and the
no-autograd path is :meth:`~swit.physics.base.BasePropagator.simulate`.

The deepwave call arguments, source/receiver gridding (including
moment-tensor force dipoles and quadrupoles), coordinate transforms,
batching arithmetic, and every default that affects numbers are validated
by regression tests — do not modify them without re-baselining.

Module layout
-------------
:mod:`~swit.physics.deepwave.base` holds the shared engine wrapper and the
propagator machinery; :mod:`~swit.physics.deepwave.scalar`,
:mod:`~swit.physics.deepwave.acoustic`,
:mod:`~swit.physics.deepwave.elastic`, and
:mod:`~swit.physics.deepwave.born` each pair one deepwave engine adapter
with its public propagator.

Options (shared by all four propagators)
----------------------------------------
npml : int, default 20
    PML width in grid nodes.
free_surface : bool, default True
    Free surface at the top boundary: zero PML width on the z-min side,
    which for scalar/acoustic physics is the pressure-free surface. For
    elastic physics deepwave's zero-width PML is a *rigid* edge, so the
    elastic engine additionally pads ``accuracy // 2`` rows of vacuum
    (``lamb = mu = buoyancy = 0``; Zeng et al., 2012) above the model —
    the traction-free surface that carries Rayleigh waves. ``False`` puts
    a PML on the top as well.
accuracy : int, default 4
    Finite-difference accuracy order.
grad_interval : int, default 4
    Time-step interval for model-gradient sampling
    (deepwave ``model_gradient_sampling_interval``).
f0 : float, default 10.0
    PML reference frequency in Hz (deepwave ``pml_freq``). The
    ``Acquisition`` carries no ``f0``, so this is a propagator option.
python_backend : bool or str, default False
    Deepwave Python backend selector (``'jit'``/``'compile'``); ``False``
    selects the C++/CUDA backend.
storage_mode : str, default "device"
    Wavefield storage location for backpropagation.
storage_path : str, default "."
    Directory for disk-based wavefield storage.
storage_compression : bool, default False
    Compress stored wavefields.
nsrc_per_rank : int, default 1
    Shots per batch on a CUDA device. Multi-device runs use
    multi-process shot sharding via ``core/distributed``, where each rank
    is a single-device process batching ``nsrc_per_rank`` shots.
tasks_parallel : int, default 1
    Parallel shot tasks in the CPU thread pool.
threads_per_task : int, default 1
    Torch threads per CPU task.

Notes
-----
- **Lazy deepwave.** Importing deepwave JIT-compiles its extension, so it
  is imported inside the engines on first use — importing this module (or
  ``swit.physics``) stays cheap.
- **Adjoint.** There is deliberately no hand-written adjoint: deepwave's
  autograd *is* the adjoint-state method (validated by its own tests and
  by the operator Jacobian test).
- **rec_mask.** The propagator never applies the acquisition's trace mask;
  simulated data are dense ``(ncomp, nsrc, nrec, nt)`` and the mask flows
  to the misfit through ``Problem``.
- **No mutation.** The frozen ``Acquisition`` is never modified; per-call
  source signatures go through ``forward(m, wavelet=...)``, which is also
  differentiable w.r.t. the wavelet.
"""

from swit.physics.deepwave.acoustic import AcousticPropagator
from swit.physics.deepwave.born import ScalarBornPropagator
from swit.physics.deepwave.elastic import ElasticPropagator
from swit.physics.deepwave.scalar import ScalarPropagator

__all__ = [
    "AcousticPropagator",
    "ElasticPropagator",
    "ScalarBornPropagator",
    "ScalarPropagator",
]
