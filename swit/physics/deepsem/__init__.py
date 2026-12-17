r"""Spectral-element wave-propagation backend (pure torch), 2-D and 3-D.

Continuous Galerkin spectral elements on Gauss-Lobatto-Legendre (GLL)
tensor-product quadrilaterals (2-D) and hexahedra (3-D) with a diagonal mass
matrix and an explicit central-difference (Newmark $\beta = 0$) time march:
scalar acoustic, isotropic elastic, general anisotropic, isotropic viscoelastic
(generalized-Maxwell), and visco-anisotropic displacement equations. The
element kernels
are vectorized over elements and shots, the model lives on the standard
regular-grid :class:`~swit.core.spaces.ModelSpace` and is (bi/tri)linearly
interpolated to the GLL nodes differentiably, so the operators run and
differentiate transparently on CPU or GPU.

The GLL basis, reference-element geometry, diagonal-mass Newmark march, gradient
checkpointing, and source/receiver handling are provided in
:mod:`~swit.physics.deepsem.element`, :mod:`~swit.physics.deepsem.assembly`, and
:class:`~swit.physics.deepsem.base._SEMPropagatorBase`; the acoustic, elastic,
anisotropic, and viscoelastic propagators add the element physics for
quadrilateral (2-D) and hexahedral (3-D) meshes.

Absorbing boundaries use a mass-proportional damping sponge on the sides and
bottom (configure via ``sponge_width`` / ``sponge_strength`` / ``sponge_power`` /
``sponge_include_top``). Backward-pass memory is bounded on demand by
``checkpoint_segments=k`` (recompute-in-backward), dropping tape memory from
``O(nt)`` to roughly ``O(nt / k + k)`` stored wavefields with the same results
(bitwise on CPU; up to atomic-add reduction order on CUDA);
``checkpoint_segments="auto"`` picks the memory-optimal ``~sqrt(nt)``.

Meshes:
:class:`~swit.physics.deepsem.mesh.SpectralMesh2D` (2-D quads) and
:class:`~swit.physics.deepsem.mesh.SpectralMesh3D` (3-D hexes) both support
structured boxes, imported unstructured meshes with topography, and
``from_meshio`` ingestion of ``pygmsh``/``gmsh`` output
(``pip install swit-suite[more]``). Meshes can be persisted with ``save``/``load``.

Mesh generation:
:mod:`~swit.physics.deepsem.meshgen` builds meshes for the common subsurface
geometry — regular sides and bottom with an optional irregular top — under a
spatially varying :class:`~swit.physics.deepsem.meshgen.MeshSizeField` (finer
near the surface, coarser at depth). :func:`~swit.physics.deepsem.meshgen.box_mesh_2d`
recombines gmsh triangles into quads; :func:`~swit.physics.deepsem.meshgen.box_mesh_3d`
meshes the horizontal footprint into quads and extrudes it into graded
hexahedral layers with a deformed top.

Mesh health:
``SpectralMesh2D.check_quality`` / ``SpectralMesh3D.check_quality`` return a
:class:`~swit.physics.deepsem.mesh.MeshQualityReport` (scaled Jacobian, aspect
ratio, GLL node spacing, and — given a velocity — the stable time step and
per-element resolution) to validate a mesh before modeling. Mesh construction
additionally rejects nonconforming or cracked meshes outright.

Gradients: the parameterization metric
--------------------------------------
The model lives on a regular grid and the physics on GLL nodes, joined by a
bilinear interpolation ``P``. Autograd therefore returns an *integrated*
model gradient, ``dJ/dm_i ~ K(x_i) * vol_i``, where ``K`` is the continuous
sensitivity kernel and ``vol = P^T (w_GLL |J|)`` is the quadrature volume each
grid cell owns. On a finite-difference grid ``vol`` is constant and this is
invisible; on a GLL mesh it oscillates with the element period (the nodes
cluster toward element edges and the degree-4 quadrature weights span 0.1 to
0.71), which is the checkerboard seen in raw SEM gradients and, without
correction, in the inverted model.

:meth:`~swit.physics.deepsem.base._SEMPropagatorBase.grid_volume` exposes
``vol``; :attr:`~swit.physics.deepsem.base._SEMPropagatorBase.gradient_metric`
is ``1/vol`` normalized to unit mean, which
:meth:`swit.problem.problem.Problem.value_and_grad` applies automatically —
before, and independently of, any user preconditioner. The result is the
kernel density, directly comparable to a SPECFEM kernel. Nothing to configure;
pass ``metric=False`` when verifying a gradient by finite differences, since
the raw autograd value is the true derivative of the discrete objective.

The propagator's ``forward`` and ``jacobian_adjoint`` are untouched by any of
this, so adjoint and dot-product tests are unaffected.

Two consequences worth knowing:

- **Topography / partial meshes.** Cells the mesh does not reach have
  ``vol == 0`` and, necessarily, zero gradient; the metric mutes them instead
  of dividing by zero, and cells straddling the mesh boundary are clamped so a
  sliver of volume cannot become an enormous update.
  :attr:`~swit.physics.deepsem.base._SEMPropagatorBase.active_mask` publishes
  the live region — feed it to ``preconditioners.mask`` (and to regularizers),
  which otherwise smooth straight across the free surface.
- **Grid vs element scale.** The metric removes the imprint but not its cause.
  A model grid several times finer than the elements carries parameters the
  mesh cannot constrain independently; construction warns when the ratio
  exceeds ~2. With the grid *at* the element scale, GLL quadrature integrates
  each bilinear hat exactly, ``vol`` is uniform, and the metric is identically
  one — the cleanest parameterization for new work.

Performance notes
-----------------
- **Device placement.** Move the propagator once with ``prop.to(device)``;
  otherwise the first forward on a different device logs a note and caches a
  cast copy of the geometry per ``(device, dtype)``.
- **Checkpointing.** ``checkpoint_segments="auto"`` (~``sqrt(nt)`` chunks)
  bounds backward memory at the cost of one extra forward recompute. For the
  viscoelastic families checkpointing is effectively mandatory when
  differentiating (the tape otherwise holds ~nt memory-variable-sized
  activations); for large 3-D adjoints add ``offload_checkpoint=True`` to
  stage the chunk-boundary states (displacements and memory variables)
  through host RAM, keeping only ~one chunk's tape on the accelerator.
- **Sources/receivers** are tied to the mesh by ``point_interp``. The default
  ``"lagrange"`` locates each point in its element (KD-tree candidate search
  plus a Newton inverse of the isoparametric map, both at construction time)
  and represents it with that element's tensor-product Lagrange weights, so a
  point anywhere inside an element is resolved to the full order of the
  scheme. Injection and recording are exact transposes of one another, so the
  adjoint source stays correct and gradients need no separate treatment.
  ``"nearest"`` selects nearest-GLL-node snapping and its O(local
  node spacing) position error — GLL nodes cluster toward element edges, so
  that error peaks mid-element rather than being the naive ``h/N``. Points
  outside the mesh (a receiver just above topography, say) are projected onto
  the nearest element and reported once through a warning. A one-time CFL
  warning fires on the first forward if ``vp_max * dt / min_gll_spacing``
  looks unstable. Two costs come with it, both modest: locating a point runs
  ~20-50 us once at construction (versus ~0.5 us to snap it), and because
  receivers inside one element now share stencil nodes, the backward pass'
  atomic ``index_add_`` sees many more duplicate targets — so on CUDA the
  last-ulp run-to-run variation in the model gradient is larger than before
  (CPU runs stay bitwise reproducible).
- **Shot parallelism.** Shots are independent: for multi-GPU throughput,
  replicate the propagator per device and shard ``shot_idxs`` across replicas
  (e.g. one process per GPU averaging model gradients), which scales almost
  linearly with no solver changes.
- **torch.compile.** ``compile_march`` wraps a single *timestep* in
  ``torch.compile`` — one artefact serves every step of every checkpoint
  chunk, in the forward pass and in the backward recompute, so the
  compiled-graph count grows with neither ``nt`` nor the chunk count. It takes
  a bool (``True`` = ``"default"``) or any of :data:`COMPILE_MODES`; the step
  is static-shaped and launch-bound, so this helps most exactly where the step
  is small. Call ``prop.warmup(m)`` once to pay the compile outside a timed
  region. See ``notes/TORCH_COMPILE_NOTES.md``, in particular before using the
  CUDA-graph modes (``"reduce-overhead"`` / ``"max-autotune"``).
"""

from swit.physics.deepsem.acoustic import (
    SEMAcousticPropagator2D,
    SEMAcousticPropagator3D,
)
from swit.physics.deepsem.anisotropic import (
    SEMAnisotropicElasticPropagator2D,
    SEMAnisotropicElasticPropagator3D,
)
from swit.physics.deepsem.base import COMPILE_MODES
from swit.physics.deepsem.elastic import (
    SEMElasticPropagator2D,
    SEMElasticPropagator3D,
)
from swit.physics.deepsem.mesh import (
    MeshQualityReport,
    PointLocation,
    SpectralMesh2D,
    SpectralMesh3D,
)
from swit.physics.deepsem.meshgen import (
    MeshSizeField,
    box_mesh_2d,
    box_mesh_3d,
    extrude_footprint,
    layer_fractions,
)
from swit.physics.deepsem.viscoanisotropic import (
    SEMViscoAnisotropicElasticPropagator2D,
    SEMViscoAnisotropicElasticPropagator3D,
)
from swit.physics.deepsem.viscoelastic import (
    SEMViscoElasticPropagator2D,
    SEMViscoElasticPropagator3D,
)

__all__ = [
    # torch.compile
    "COMPILE_MODES",
    # mesh health
    "MeshQualityReport",
    # mesh generation
    "MeshSizeField",
    # point location (source/receiver interpolation)
    "PointLocation",
    # acoustic
    "SEMAcousticPropagator2D",
    "SEMAcousticPropagator3D",
    # anisotropic elastic
    "SEMAnisotropicElasticPropagator2D",
    "SEMAnisotropicElasticPropagator3D",
    # elastic
    "SEMElasticPropagator2D",
    "SEMElasticPropagator3D",
    # visco-anisotropic
    "SEMViscoAnisotropicElasticPropagator2D",
    "SEMViscoAnisotropicElasticPropagator3D",
    # viscoelastic
    "SEMViscoElasticPropagator2D",
    "SEMViscoElasticPropagator3D",
    # mesh
    "SpectralMesh2D",
    "SpectralMesh3D",
    "box_mesh_2d",
    "box_mesh_3d",
    "extrude_footprint",
    "layer_fractions",
]
