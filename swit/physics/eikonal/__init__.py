r"""First-arrival traveltime backend (pure torch), 2-D and 3-D.

A differentiable eikonal solver built the same way as
:mod:`~swit.physics.deepsem`: torch-native kernels, shots on a batch axis,
``torch.compile`` on the hot pass, and gradients from autograd rather than a
hand-written adjoint. No ``scikit-fmm``, ``numba``, or ``cupy`` — the whole
solver is torch tensor ops, so it runs and differentiates transparently on CPU
or GPU.

**One implementation, both dimensions.** 2-D and 3-D differ only in how many
axis subsets the Godunov cascade enumerates (3 versus 7), so there is a single
:class:`~swit.physics.eikonal.propagator.EikonalPropagator` that reads its
dimensionality off the :class:`~swit.core.spaces.ModelSpace`, and kernels that
never branch on it. Nothing here is duplicated per dimension.

The operator maps a velocity model on the standard regular-grid ``ModelSpace``
to a table of first arrivals ``(nsrc, nrec)`` in seconds over a plain
:class:`~swit.core.spaces.VectorSpace` with axes ``(src, rec)``. Traveltimes
carry no source signature and no time axis, so the acquisition's ``wavelet``
may be ``None`` and its ``nt``/``dt`` are ignored.

Scheme
------
First-order Godunov (Rouy-Tourin) upwind stencil, evaluated as a scalar
quadratic over every non-empty subset of the axes, with the smallest causally
admissible root winning. Accuracy comes from two things layered on top:

- **Analytic seeding.** A Dirichlet ball around the *fractional* source
  position carries the exact homogeneous solution, removing the $O(h)$
  source-quantization error that nearest-node seeding cannot avoid.
- **Multiplicative factorization** ($T = T_0\,\tau$, ``factored=True``), which
  differences only the smooth factor and takes $\nabla T_0$ analytically. This
  makes the scheme *exact* for a homogeneous medium at any grid spacing:
  measured max relative error falls from 7.4e-2 (2-D) and 1.2e-1 (3-D) to
  2.0e-14 and 1.8e-14 for an on-node source, and in general the error tracks
  the *variation* of slowness rather than slowness itself.

Traversal is Jacobi relaxation (one whole-grid pass per iteration), which keeps
the launch count independent of grid size and batches naturally over shots.

Gradients
---------
The forward runs under ``no_grad``; nothing is taped across the relaxation.
Since the converged field satisfies a fixed-point equation, the model gradient
follows from implicit differentiation, and **both** required Jacobians are
obtained by applying ``torch.autograd.grad`` to a single differentiable pass —
so no adjoint stencil is maintained by hand and the gradient cannot drift out
of step with the forward. Backward memory is independent of the iteration
count. ``grad_mode="tape"`` computes the identical quantity by unrolling the
same pass under the tape, which is the convenient form for
:func:`torch.autograd.gradcheck`; the tests assert the two agree.

Because the operator is a normal differentiable
:class:`~swit.physics.base.BasePropagator`, any misfit composes with it — L2,
cross-correlation, Huber, a regularizer, a
:class:`~swit.problem.problem.JointProblem` alongside a waveform term, or the
Bayesian stack. No residual is ever passed into the physics.

Performance notes
-----------------
- **Shot batching.** All requested shots relax simultaneously on a leading
  batch axis, so a survey costs one kernel sequence rather than ``nsrc`` of
  them. The field for every shot in the batch is resident, though:
  ``nsrc_sel * prod(n)`` elements plus a few temporaries. Bound it with
  ``shot_idxs=`` or ``simulate(..., nsrc_per_batch=k)``.
- **Pass count.** Jacobi relaxation moves information one cell per pass, so the
  count scales with the grid diameter; ``solve_diagnostics(m)`` reports what a
  given model actually needed. Ordered (diagonal Gauss-Seidel) sweeping
  converges in $2^d$ sweeps instead — 2 for smooth models, 8 for rough ones in
  the reference checks, against 39-69 Jacobi passes on a 41x41 grid, for a
  bitwise-identical field — but it needs $O(\sum_k n_k)$ sequential steps per
  sweep, trading whole-grid launches for thousands of thin ones.
  :func:`~swit.physics.eikonal.solver.relax_step` is the extension point if you
  want it: an ordered driver replaces that function and nothing else.
- **torch.compile.** ``options={"compile_update": True}`` wraps a single
  relaxation *pass*. Every pass has identical shapes and no pass index, so one
  artefact serves the whole solve and the graph count grows with neither the
  iteration count nor the model — the traveltime bound baked into the pass is
  quantized to a power of two precisely so it does not churn guards as the
  model updates. The pass is elementwise-heavy and launch-bound, which is
  exactly where fusion pays. Call ``prop.warmup(m)`` once to move the compile
  outside a timed region.
- **Precision.** Traveltimes are $O(1)$ s with millisecond-scale accuracy
  targets, and the relaxation is a long chain of ``min`` updates, so float64 is
  the safer default for the solve; float32 works and is faster, and the
  convergence tolerance is raised automatically to what it can resolve.
- **Device placement.** Move the propagator once with ``prop.to(device)``;
  otherwise the first forward on another device logs a note and caches a cast
  copy of the geometry per ``(device, dtype)``.

Limits worth knowing
--------------------
- First arrivals only: $T$ is a min over branches, so $\partial T/\partial s$
  jumps at caustics and shadow boundaries. The adjoint is correct almost
  everywhere; the operator is not globally differentiable.
- An off-node source leaves a small near-source error (4.1e-3 relative at the
  default ``seed_cells=2``) along the ridge where one axis has no upwind
  neighbour. It decays with distance and shrinks with a larger ball.
- Isotropic only. Anisotropic (VTI/TTI) eikonal changes the local quadratic in
  :func:`~swit.physics.eikonal.solver.local_update` and nothing else in the
  architecture.
"""

from swit.physics.eikonal.propagator import COMPILE_MODES, EikonalPropagator
from swit.physics.eikonal.raytrace import backtrace_rays, ray_cell_lengths
from swit.physics.eikonal.solver import GRAD_MODES

__all__ = [
    # option vocabularies
    "COMPILE_MODES",
    "GRAD_MODES",
    # propagator
    "EikonalPropagator",
    # ray tracing (QC / classical linearized tomography)
    "backtrace_rays",
    "ray_cell_lengths",
]
