"""Vector spaces: metadata-only descriptions of model/data tensors.

A space is **metadata only** — data lives in plain ``torch.Tensor`` objects
validated against the space, so every tensor operation stays available
without wrapper classes. Each space carries named :class:`Axis` metadata
(the single source of truth for shapes, spacings, and plot labels) and a
``kind`` flag (``"real"`` or ``"complex"``) so spectral operators have an
honest range.

Shape conventions (used throughout SWIT):

- model: ``(nfields, nz, [ny,] nx)`` — z first
- data (waveform): ``(ncomp, nsrc, nrec, nt)``

Irregular acquisition is zero-filled to the regular dense shape and carried
with an explicit boolean mask; regularity is a per-batch rule, not a
residency rule (see ``swit.io.store``).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from swit.core import runtime

__all__ = [
    "Axis",
    "DataSpace",
    "ModelSpace",
    "ProductSpace",
    "VectorSpace",
]

#: Units for model fields.
KNOWN_FIELD_UNITS: dict[str, str] = {
    "vp": "m/s",
    "vs": "m/s",
    "ro": "kg/m³",
    "rho": "kg/m³",
    "lam": "Pa",
    "mu": "Pa",
    "ip": "Pa·s/m",
    "is": "Pa·s/m",
    "qp": "-",
    "qs": "-",
    "epsilon": "-",
    "delta": "-",
    "phi": "-",
    "sw": "-",
    "sco2": "-",
    "slowness": "s/m",
}


@dataclass(frozen=True)
class Axis:
    """Self-describing coordinate axis shared by all spaces.

    Parameters
    ----------
    name : str
        Axis name (``"z"``, ``"x"``, ``"time"``, ``"rec"``, ...).
    n : int
        Number of samples.
    d : float, optional
        Sampling interval; ``None`` for categorical axes (components,
        fields) and irregularly subsetted axes.
    o : float, optional
        Origin (coordinate of the first sample), default ``0.0``.
    unit : str, optional
        Physical unit (``"m"``, ``"s"``, ...), default ``""``.
    """

    name: str
    n: int
    d: float | None = None
    o: float = 0.0
    unit: str = ""

    def __post_init__(self) -> None:
        if self.n < 0:
            raise ValueError(f"Axis {self.name!r}: n must be >= 0, got {self.n}")
        if self.d is not None and self.d == 0:
            raise ValueError(
                f"Axis {self.name!r}: d must be nonzero (use None for "
                "categorical/irregular axes)"
            )

    @property
    def coords(self) -> np.ndarray:
        """Sample coordinates (float64); index positions when ``d`` is None."""
        if self.d is None:
            return np.arange(self.n, dtype=np.float64)
        return self.o + np.arange(self.n, dtype=np.float64) * self.d

    @property
    def extent(self) -> tuple[float, float]:
        """(first, last) coordinate — consumed by the viewer."""
        c = self.coords
        if len(c) == 0:
            return (self.o, self.o)
        return (float(c[0]), float(c[-1]))

    @property
    def label(self) -> str:
        """Plot label, e.g. ``"z (m)"``."""
        return f"{self.name} ({self.unit})" if self.unit else self.name

    def subset(self, indices: slice | Sequence[int] | torch.Tensor) -> Axis:
        """Axis metadata after selecting ``indices`` along this axis.

        Fancy (sequence) indices must lie in ``[0, n)``; out-of-bounds
        entries raise ``ValueError`` here rather than at tensor-op time.
        """
        if isinstance(indices, slice):
            start, stop, step = indices.indices(self.n)
            new_n = len(range(start, stop, step))
            new_d = None if self.d is None else self.d * step
            new_o = self.o if self.d is None else self.o + start * self.d
            return Axis(self.name, new_n, new_d, new_o, self.unit)
        idx = [int(i) for i in indices]
        bad = [i for i in idx if not 0 <= i < self.n]
        if bad:
            raise ValueError(
                f"Axis {self.name!r}: indices out of bounds for length "
                f"{self.n}: {bad[:5]}"
            )
        return Axis(self.name, len(idx), None, 0.0, self.unit)  # irregular


class VectorSpace:
    """Metadata describing tensors of a fixed regular shape.

    Parameters
    ----------
    shape : tuple of int, optional
        Structured shape. May be omitted when ``axes`` is given.
    axes : sequence of Axis, optional
        Named axis metadata; when omitted, anonymous axes ``dim0, dim1, …``
        are synthesized from ``shape``.
    label : str, optional
        Descriptive name (default ``"vector"``).
    kind : {"real", "complex"}, optional
        Element field of tensors in this space. The dot-product test
        conjugates on ``"complex"`` spaces.

    Notes
    -----
    ``check_vector`` validates shape exactly and the dtype *category*
    (floating for ``"real"``, complex for ``"complex"``). It deliberately
    does not pin tensors to the runtime-default device/dtype: per-call
    device/dtype overrides are first-class, so an explicit float64 QC
    tensor in a float32 session is legal. Mixed-dtype *arithmetic* errors
    surface in torch itself.
    """

    def __init__(
        self,
        shape: Sequence[int] | None = None,
        *,
        axes: Sequence[Axis] | None = None,
        label: str = "vector",
        kind: str = "real",
    ):
        if axes is None:
            if shape is None:
                raise ValueError("provide shape or axes")
            axes = tuple(Axis(f"dim{i}", int(n)) for i, n in enumerate(shape))
        else:
            axes = tuple(axes)
            if shape is not None and tuple(shape) != tuple(ax.n for ax in axes):
                raise ValueError(
                    f"shape {tuple(shape)} inconsistent with axes "
                    f"{tuple(ax.n for ax in axes)}"
                )
        if kind not in ("real", "complex"):
            raise ValueError(f'kind must be "real" or "complex", got {kind!r}')
        names = [ax.name for ax in axes]
        if len(set(names)) != len(names):
            raise ValueError(
                f"[{label}] duplicate axis names: {names} — "
                "axis()/axis_index() lookups would be ambiguous"
            )
        self._axes: tuple[Axis, ...] = axes
        self.label = label
        self.kind = kind

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    @property
    def axes(self) -> tuple[Axis, ...]:
        """Named axis metadata (single source of truth for the shape)."""
        return self._axes

    @property
    def shape(self) -> tuple[int, ...]:
        """Structured tensor shape."""
        return tuple(ax.n for ax in self._axes)

    @property
    def ndim(self) -> int:
        """Number of structured dimensions."""
        return len(self._axes)

    @property
    def size(self) -> int:
        """Total number of elements."""
        return math.prod(self.shape)

    def numel(self) -> int:
        """Total number of elements (PyTorch-style alias of :attr:`size`)."""
        return self.size

    def axis(self, name: str) -> Axis:
        """Look up an axis by name."""
        for ax in self._axes:
            if ax.name == name:
                return ax
        raise KeyError(
            f"[{self.label}] no axis named {name!r}; have "
            f"{[a.name for a in self._axes]}"
        )

    def axis_index(self, name: str) -> int:
        """Dimension index of the axis named ``name``."""
        for i, ax in enumerate(self._axes):
            if ax.name == name:
                return i
        raise KeyError(f"[{self.label}] no axis named {name!r}")

    # ------------------------------------------------------------------
    # Structured <-> flat views
    # ------------------------------------------------------------------
    def to_structured(self, flat: torch.Tensor) -> torch.Tensor:
        """View a 1-D vector as a structured tensor (zero-copy)."""
        if flat.numel() != self.size:
            raise ValueError(
                f"[{self.label}] to_structured size mismatch: "
                f"{flat.numel()} vs {self.size}"
            )
        return flat.view(self.shape)

    def to_flat(self, structured: torch.Tensor) -> torch.Tensor:
        """Flatten a structured tensor to 1-D."""
        if structured.numel() != self.size:
            raise ValueError(
                f"[{self.label}] to_flat size mismatch: "
                f"{structured.numel()} vs {self.size}"
            )
        return structured.reshape(-1)

    def to_tensor(
        self,
        data: np.ndarray | torch.Tensor | Sequence,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Convert ``data`` to a tensor in this space on runtime defaults.

        Parameters
        ----------
        data : array-like
            Input with shape matching :attr:`shape`.
        device, dtype : optional
            Explicit overrides; default to the runtime defaults
            (complex pairing of the default dtype for ``kind="complex"``).
        """
        data = torch.as_tensor(data)
        if tuple(data.shape) != self.shape:
            raise ValueError(
                f"[{self.label}] to_tensor shape mismatch: input "
                f"{tuple(data.shape)} vs space {self.shape}"
            )
        return data.to(
            device=runtime.get_device() if device is None else device,
            dtype=self._default_dtype() if dtype is None else dtype,
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def check_space(self, other: VectorSpace) -> bool:
        """Validate topological compatibility (shape and kind) with ``other``."""
        if self.shape != other.shape:
            raise ValueError(
                f"space shape mismatch: {self.shape} ({self.label}) vs "
                f"{other.shape} ({other.label})"
            )
        if self.kind != other.kind:
            raise ValueError(
                f"space kind mismatch: {self.kind} ({self.label}) vs "
                f"{other.kind} ({other.label})"
            )
        if self.label != other.label:
            runtime.logger.debug(
                "space label mismatch: %r vs %r", self.label, other.label
            )
        return True

    def check_vector(self, tensor: torch.Tensor) -> bool:
        """Validate that ``tensor`` belongs to this space.

        Checks exact shape and dtype category (floating for ``"real"``,
        complex for ``"complex"``). Raises ``ValueError`` on violation —
        errors, never warnings.
        """
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(
                f"[{self.label}] expected a torch.Tensor, got {type(tensor).__name__}"
            )
        if tuple(tensor.shape) != self.shape:
            raise ValueError(
                f"[{self.label}] tensor shape mismatch: expected {self.shape}, "
                f"got {tuple(tensor.shape)}"
            )
        if self.kind == "real" and not tensor.dtype.is_floating_point:
            raise ValueError(
                f"[{self.label}] expected floating dtype (kind='real'), "
                f"got {tensor.dtype}"
            )
        if self.kind == "complex" and not tensor.dtype.is_complex:
            raise ValueError(
                f"[{self.label}] expected complex dtype (kind='complex'), "
                f"got {tensor.dtype}"
            )
        return True

    # ------------------------------------------------------------------
    # Tensor factories
    # ------------------------------------------------------------------
    def _default_dtype(self) -> torch.dtype:
        dt = runtime.get_dtype()
        return runtime.complex_dtype(dt) if self.kind == "complex" else dt

    def _factory_kwargs(
        self, device: torch.device | str | None, dtype: torch.dtype | None
    ) -> dict:
        return {
            "device": runtime.get_device() if device is None else device,
            "dtype": self._default_dtype() if dtype is None else dtype,
        }

    def zeros(self, *, device=None, dtype=None) -> torch.Tensor:
        """A zero tensor in this space (runtime device/dtype by default)."""
        return torch.zeros(self.shape, **self._factory_kwargs(device, dtype))

    def ones(self, *, device=None, dtype=None) -> torch.Tensor:
        """A ones tensor in this space."""
        return torch.ones(self.shape, **self._factory_kwargs(device, dtype))

    def full(self, fill_value: float, *, device=None, dtype=None) -> torch.Tensor:
        """A constant tensor in this space."""
        return torch.full(self.shape, fill_value, **self._factory_kwargs(device, dtype))

    def randn(self, *, device=None, dtype=None) -> torch.Tensor:
        """A standard-normal tensor (complex normal on complex spaces)."""
        return torch.randn(self.shape, **self._factory_kwargs(device, dtype))

    # ------------------------------------------------------------------
    # Subsetting (axes-aware)
    # ------------------------------------------------------------------
    def subset(
        self, indices: slice | Sequence[int] | torch.Tensor, dim: int = 0
    ) -> VectorSpace:
        """Space describing a selection along dimension ``dim``.

        Central to batched execution: an operator evaluated on a shot batch
        validates against ``space.subset(shot_idxs, dim=batch_dim)``.
        """
        if dim < 0:
            dim += self.ndim
        if not 0 <= dim < self.ndim:
            raise ValueError(f"[{self.label}] dim {dim} out of bounds for {self.shape}")
        if not isinstance(indices, slice | list | tuple | torch.Tensor | np.ndarray):
            raise TypeError(
                f"indices must be slice/sequence/tensor, got {type(indices).__name__}"
            )
        if isinstance(indices, torch.Tensor) and indices.dtype == torch.bool:
            raise TypeError("boolean masks are not supported; pass integer indices")
        if isinstance(indices, np.ndarray) and indices.dtype == bool:
            raise TypeError("boolean masks are not supported; pass integer indices")
        if isinstance(indices, list | tuple) and any(
            isinstance(i, bool) for i in indices
        ):
            raise TypeError("boolean masks are not supported; pass integer indices")
        new_axes = list(self._axes)
        new_axes[dim] = self._axes[dim].subset(
            indices if isinstance(indices, slice) else list(map(int, indices))
        )
        new_space = copy.copy(self)
        new_space._axes = tuple(new_axes)
        return new_space

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VectorSpace):
            return NotImplemented
        return (
            type(self) is type(other)
            and self._axes == other._axes
            and self.kind == other.kind
        )

    def __hash__(self) -> int:
        return hash((type(self), self._axes, self.kind))

    def __repr__(self) -> str:
        ax = ", ".join(f"{a.name}:{a.n}" for a in self._axes)
        kind = "" if self.kind == "real" else f", kind={self.kind!r}"
        return f"{type(self).__name__}({ax}{kind}, label={self.label!r})"


class ModelSpace(VectorSpace):
    """Discretized Earth model on a regular Cartesian grid, z first.

    Shape: ``(nfields, nz, nx)`` in 2-D, ``(nfields, nz, ny, nx)`` in 3-D.

    Parameters
    ----------
    n : tuple of int
        Grid points ``(nz, nx)`` or ``(nz, ny, nx)``.
    d : tuple of float
        Grid spacing in meters (same length as ``n``).
    o : tuple of float, optional
        Grid origin in meters (default zeros).
    fields : sequence of str, optional
        Physical field names (default ``("vp",)``). Any identifier is
        legal; units for well-known names come from
        :data:`KNOWN_FIELD_UNITS`.

    Examples
    --------
    >>> space = ModelSpace(n=(200, 400), d=(10.0, 10.0), fields=["vp"])
    >>> m = space.zeros()           # (1, 200, 400) on runtime device/dtype
    """

    def __init__(
        self,
        n: Sequence[int],
        d: Sequence[float],
        o: Sequence[float] | None = None,
        fields: Sequence[str] = ("vp",),
        *,
        label: str | None = None,
    ):
        n = tuple(int(v) for v in n)
        d = tuple(float(v) for v in d)
        o = (0.0,) * len(n) if o is None else tuple(float(v) for v in o)
        if len(n) not in (2, 3):
            raise ValueError(f"ModelSpace supports 2-D/3-D grids, got {len(n)}-D")
        if not (len(n) == len(d) == len(o)):
            raise ValueError(
                f"spatial metadata length mismatch: n={len(n)}, d={len(d)}, o={len(o)}"
            )
        fields = tuple(str(f) for f in fields)
        if len(set(fields)) != len(fields):
            raise ValueError(f"duplicate field names: {fields}")
        if not fields:
            raise ValueError("fields must be non-empty")
        self.fields = fields
        names = ("z", "x") if len(n) == 2 else ("z", "y", "x")
        axes = [Axis("field", len(fields))]
        axes += [
            Axis(name, ni, di, oi, "m")
            for name, ni, di, oi in zip(names, n, d, o, strict=True)
        ]
        if label is None:
            label = f"model[{'+'.join(fields)}]"
        super().__init__(axes=axes, label=label, kind="real")

    # -- grid accessors -------------------------------------------------
    @property
    def spatial_axes(self) -> tuple[Axis, ...]:
        """Spatial axes (z, [y,] x) — excludes the field axis."""
        return self._axes[1:]

    @property
    def n(self) -> tuple[int, ...]:
        """Grid points per spatial axis."""
        return tuple(ax.n for ax in self.spatial_axes)

    @property
    def d(self) -> tuple[float | None, ...]:
        """Grid spacing per spatial axis (m); ``None`` entries after an
        irregular (fancy) subset."""
        return tuple(ax.d for ax in self.spatial_axes)

    @property
    def o(self) -> tuple[float, ...]:
        """Grid origin per spatial axis (m)."""
        return tuple(ax.o for ax in self.spatial_axes)

    @property
    def spatial_ndim(self) -> int:
        """2 for 2-D grids, 3 for 3-D."""
        return len(self.spatial_axes)

    @property
    def spatial_shape(self) -> tuple[int, ...]:
        """Alias of :attr:`n`."""
        return self.n

    @property
    def nfields(self) -> int:
        """Number of physical fields (leading dimension)."""
        return len(self.fields)

    @property
    def nz(self) -> int:
        """Grid points in depth."""
        return self.axis("z").n

    @property
    def nx(self) -> int:
        """Grid points along x (fast dimension)."""
        return self.axis("x").n

    @property
    def ny(self) -> int | None:
        """Grid points along y (3-D only, else ``None``)."""
        return self.axis("y").n if self.spatial_ndim == 3 else None

    @property
    def dz(self) -> float | None:
        """Grid spacing in z (m); ``None`` after an irregular subset."""
        return self.axis("z").d

    @property
    def dx(self) -> float | None:
        """Grid spacing in x (m); ``None`` after an irregular subset."""
        return self.axis("x").d

    @property
    def dy(self) -> float | None:
        """Grid spacing in y (m; 3-D only, else ``None``)."""
        return self.axis("y").d if self.spatial_ndim == 3 else None

    @property
    def oz(self) -> float:
        """Grid origin in z (m)."""
        return self.axis("z").o

    @property
    def ox(self) -> float:
        """Grid origin in x (m)."""
        return self.axis("x").o

    @property
    def oy(self) -> float | None:
        """Grid origin in y (m; 3-D only, else ``None``)."""
        return self.axis("y").o if self.spatial_ndim == 3 else None

    @property
    def z(self) -> np.ndarray:
        """Coordinate vector along z (m, float64)."""
        return self.axis("z").coords

    @property
    def x(self) -> np.ndarray:
        """Coordinate vector along x (m, float64)."""
        return self.axis("x").coords

    @property
    def y(self) -> np.ndarray | None:
        """Coordinate vector along y (m, float64; 3-D only)."""
        return self.axis("y").coords if self.spatial_ndim == 3 else None

    @property
    def extent(self) -> list[tuple[float, float]]:
        """Physical (min, max) per spatial axis, for plotting."""
        return [ax.extent for ax in self.spatial_axes]

    @property
    def units(self) -> tuple[str, ...]:
        """Units of each field ('' when unknown)."""
        return tuple(KNOWN_FIELD_UNITS.get(f, "") for f in self.fields)

    def field_index(self, field: str) -> int:
        """Leading-dimension index of ``field``."""
        try:
            return self.fields.index(field)
        except ValueError:
            raise KeyError(
                f"[{self.label}] no field {field!r}; have {self.fields}"
            ) from None

    def with_fields(self, fields: Sequence[str]) -> ModelSpace:
        """Same grid, different field set (functional update).

        Raises
        ------
        ValueError
            If a spatial axis has become irregular (``d is None``, e.g.
            after a fancy subset) — a regular grid cannot be rebuilt.
        """
        if any(di is None for di in self.d):
            raise ValueError(
                f"[{self.label}] with_fields requires a regular grid; a "
                "spatial axis has d=None (irregular subset)"
            )
        return ModelSpace(self.n, self.d, self.o, fields)

    def subset(self, indices, dim: int = 0) -> VectorSpace:
        """Axes-aware subset; selecting along the field axis (dim 0) also
        subsets :attr:`fields` so metadata never contradicts the shape."""
        new_space = super().subset(indices, dim)
        if (dim if dim >= 0 else dim + self.ndim) == 0:
            if isinstance(indices, slice):
                new_space.fields = self.fields[indices]
            else:
                new_space.fields = tuple(self.fields[int(i)] for i in indices)
        return new_space

    def __eq__(self, other: object) -> bool:
        base = super().__eq__(other)
        if base is NotImplemented or base is False:
            return base
        return self.fields == other.fields  # type: ignore[union-attr]

    def __hash__(self) -> int:
        return hash((type(self), self._axes, self.kind, self.fields))


class DataSpace(VectorSpace):
    """Waveform data space ``(ncomp, nsrc, nrec, nt)``.

    Non-waveform physics (eikonal traveltimes, dispersion curves) range
    over plain :class:`VectorSpace` with named axes instead;
    :class:`ProductSpace` combines them freely with waveform data.

    Parameters
    ----------
    nsrc, nrec, nt : int
        Sources, receivers (dense regular maximum), time samples.
    dt : float
        Time sampling interval in seconds.
    components : sequence of str or int, optional
        Recorded component names (default ``("pr",)``); an int makes
        anonymous components.
    """

    def __init__(
        self,
        nsrc: int,
        nrec: int,
        nt: int,
        dt: float,
        components: Sequence[str] | int = ("pr",),
        *,
        label: str = "data",
        kind: str = "real",
    ):
        if isinstance(components, int):
            components = tuple(f"c{i}" for i in range(components))
        else:
            components = tuple(str(c) for c in components)
        if not components:
            raise ValueError("components must be non-empty")
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")
        self.components = components
        axes = [
            Axis("comp", len(components)),
            Axis("src", int(nsrc)),
            Axis("rec", int(nrec)),
            Axis("time", int(nt), float(dt), 0.0, "s"),
        ]
        super().__init__(axes=axes, label=label, kind=kind)

    @property
    def ncomp(self) -> int:
        """Number of components."""
        return len(self.components)

    @property
    def nsrc(self) -> int:
        """Number of sources."""
        return self.axis("src").n

    @property
    def nrec(self) -> int:
        """Number of receivers (dense regular maximum)."""
        return self.axis("rec").n

    @property
    def nt(self) -> int:
        """Number of time samples."""
        return self.axis("time").n

    @property
    def dt(self) -> float | None:
        """Time sampling interval (s); ``None`` after an irregular subset."""
        return self.axis("time").d

    @property
    def fs(self) -> float | None:
        """Sampling frequency (Hz); ``None`` when :attr:`dt` is ``None``."""
        return None if self.dt is None else 1.0 / self.dt

    @property
    def time(self) -> np.ndarray:
        """Time coordinate vector (s, float64)."""
        return self.axis("time").coords

    def subset(self, indices, dim: int = 0) -> VectorSpace:
        """Axes-aware subset; selecting along the component axis (dim 0)
        also subsets :attr:`components`."""
        new_space = super().subset(indices, dim)
        if (dim if dim >= 0 else dim + self.ndim) == 0:
            if isinstance(indices, slice):
                new_space.components = self.components[indices]
            else:
                new_space.components = tuple(self.components[int(i)] for i in indices)
        return new_space

    def __eq__(self, other: object) -> bool:
        base = super().__eq__(other)
        if base is NotImplemented or base is False:
            return base
        return self.components == other.components  # type: ignore[union-attr]

    def __hash__(self) -> int:
        return hash((type(self), self._axes, self.kind, self.components))


class ProductSpace(VectorSpace):
    """Ordered product of spaces — the foundation for block operators,
    joint inversion, and time-lapse vintages.

    The canonical runtime representation of an element is the **flat 1-D
    concatenation** of its parts (autograd flows through ``cat``/``split``);
    :meth:`split`/:meth:`concat` and :meth:`to_structured` provide the
    per-part views.

    Parameters
    ----------
    parts : sequence of VectorSpace
        Component spaces, in order.

    Examples
    --------
    >>> M = ModelSpace(n=(100, 200), d=(10.0, 10.0))
    >>> vintages = ProductSpace([M, M], label="timelapse")
    >>> x = vintages.zeros()            # flat (2 * M.size,)
    >>> m0, m1 = vintages.split(x)      # structured parts
    """

    def __init__(self, parts: Sequence[VectorSpace], *, label: str = "product"):
        parts = tuple(parts)
        if not parts:
            raise ValueError("ProductSpace needs at least one part")
        self.parts = parts
        kind = "complex" if any(p.kind == "complex" for p in parts) else "real"
        if kind == "complex" and any(p.kind == "real" for p in parts):
            raise ValueError(
                "ProductSpace cannot mix real and complex parts: a flat "
                "concatenation has a single dtype. Keep spectral ranges in "
                "separate operators/problems."
            )
        total = sum(p.size for p in parts)
        super().__init__(axes=[Axis("part_concat", total)], label=label, kind=kind)

    @property
    def nparts(self) -> int:
        """Number of component spaces."""
        return len(self.parts)

    @property
    def part_slices(self) -> tuple[slice, ...]:
        """Flat-vector slice of each part."""
        slices, start = [], 0
        for p in self.parts:
            slices.append(slice(start, start + p.size))
            start += p.size
        return tuple(slices)

    def split(self, flat: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Split a flat element into structured per-part tensors."""
        if flat.numel() != self.size:
            raise ValueError(
                f"[{self.label}] split size mismatch: {flat.numel()} vs {self.size}"
            )
        flat = flat.reshape(-1)
        return tuple(
            p.to_structured(flat[s])
            for p, s in zip(self.parts, self.part_slices, strict=True)
        )

    def concat(self, parts: Sequence[torch.Tensor]) -> torch.Tensor:
        """Concatenate structured per-part tensors into the flat element."""
        if len(parts) != self.nparts:
            raise ValueError(
                f"[{self.label}] expected {self.nparts} parts, got {len(parts)}"
            )
        flats = []
        for p, x in zip(self.parts, parts, strict=True):
            if isinstance(x, list | tuple):
                if not isinstance(p, ProductSpace):
                    raise ValueError(
                        f"[{self.label}] got a sequence for non-product part "
                        f"{p.label!r}; pass a tensor of shape {p.shape}"
                    )
                flats.append(p.to_flat(x))  # nested ProductSpace part
                continue
            if runtime.validation() == "strict":
                p.check_vector(x)
            flats.append(x.reshape(-1))
        return torch.cat(flats)

    def to_structured(  # type: ignore[override]
        self, flat: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Structured view of a flat element: a tuple of part tensors."""
        return self.split(flat)

    def to_flat(self, structured) -> torch.Tensor:
        """Flatten either a flat tensor or a sequence of part tensors."""
        if isinstance(structured, torch.Tensor):
            return super().to_flat(structured)
        return self.concat(structured)

    def check_vector(self, tensor) -> bool:
        """Accept the flat element or a sequence of per-part tensors."""
        if isinstance(tensor, torch.Tensor):
            return super().check_vector(tensor)
        if isinstance(tensor, list | tuple):
            if len(tensor) != self.nparts:
                raise ValueError(
                    f"[{self.label}] expected {self.nparts} parts, got {len(tensor)}"
                )
            for p, x in zip(self.parts, tensor, strict=True):
                p.check_vector(x)
            return True
        raise ValueError(
            f"[{self.label}] expected tensor or sequence of tensors, "
            f"got {type(tensor).__name__}"
        )

    def subset(self, indices, dim: int = 0):
        """Unsupported: a flat concatenation has no subsettable batch axis.

        Subset the *parts* instead and build a new :class:`ProductSpace`.
        """
        raise NotImplementedError(
            f"[{self.label}] ProductSpace cannot be subset along a dimension; "
            "subset the parts and rebuild"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ProductSpace):
            return NotImplemented
        # Exact-type match keeps __eq__ consistent with __hash__ (which
        # includes the type) and with VectorSpace.__eq__.
        return type(self) is type(other) and self.parts == other.parts

    def __hash__(self) -> int:
        return hash((type(self), self.parts))

    def __repr__(self) -> str:
        inner = ", ".join(repr(p) for p in self.parts)
        return f"ProductSpace([{inner}], label={self.label!r})"
