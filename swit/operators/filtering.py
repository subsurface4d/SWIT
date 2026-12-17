"""Filtering and spectral operators.

Linear smoothing, convolution, and Fourier-domain operators used for
preconditioning, source-wavelet convolution, and spectral shaping:
:class:`GaussianSmoother`, :class:`Convolution`, :class:`Fourier`, and
:class:`WavenumberFilter`.

Conventions shared by this module:

- Axis spacings come from :class:`~swit.core.spaces.Axis` metadata:
  parameters are **physical** (units of the axis) when the axis has ``d``,
  and in **samples** when ``d`` is ``None``.
- All heavy work is vectorized (``torch.fft`` / ``F.conv1d`` with the
  non-convolved dimensions folded into the batch); forwards contain no
  Python loops over grid points and no branching on tensor values.
- :class:`Convolution` implements *true convolution* (kernel flipped), not
  cross-correlation; :class:`GaussianSmoother` kernels are symmetric, so
  the distinction vanishes there.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

from swit.core.spaces import Axis, VectorSpace
from swit.operators.base import Operator

__all__ = [
    "Convolution",
    "Fourier",
    "GaussianSmoother",
    "WavenumberFilter",
]


def _conv1d_along(
    x: torch.Tensor,
    dim: int,
    weight: torch.Tensor,
    pad_left: int,
    pad_right: int,
    pad_mode: str,
) -> torch.Tensor:
    """Batched 1-D correlation along ``dim`` of an N-D tensor.

    Folds every other dimension into the batch axis, pads the working
    axis, and runs a single ``F.conv1d`` (which computes correlation;
    callers pass a pre-flipped kernel for true convolution).

    Parameters
    ----------
    x : torch.Tensor
        Input tensor.
    dim : int
        Dimension to filter along.
    weight : torch.Tensor
        1-D filter taps (already flipped if convolution is intended),
        same dtype/device as ``x``.
    pad_left, pad_right : int
        Padding sizes along the working axis.
    pad_mode : str
        ``torch.nn.functional.pad`` mode (``"constant"`` zero-pads,
        ``"replicate"`` extends edge values).

    Returns
    -------
    torch.Tensor
        Filtered tensor, original layout restored.
    """
    xm = x.movedim(dim, -1)
    lead = xm.shape[:-1]
    xf = xm.reshape(-1, 1, xm.shape[-1])
    xf = F.pad(xf, (pad_left, pad_right), mode=pad_mode)
    yf = F.conv1d(xf, weight.view(1, 1, -1))
    return yf.reshape(*lead, yf.shape[-1]).movedim(-1, dim)


def _resolve_axis(space: VectorSpace, axis: str | int) -> int:
    """Dimension index of ``axis`` given by name or (possibly negative) index."""
    if isinstance(axis, str):
        return space.axis_index(axis)
    dim = int(axis)
    if dim < 0:
        dim += space.ndim
    if not 0 <= dim < space.ndim:
        raise IndexError(
            f"[{space.label}] axis index {axis} out of bounds for "
            f"{space.ndim}-D space"
        )
    return dim


class GaussianSmoother(Operator):
    """Separable Gaussian smoothing over one or more axes.

    Applies a normalized 1-D Gaussian convolution along each smoothed
    axis (separable N-D smoothing). Kernels are truncated at $4\\sigma$, have
    odd length, and are normalized to sum to one; boundaries use
    ``'replicate'`` padding, which preserves local means (and constants
    exactly) near the edges.

    Parameters
    ----------
    space : VectorSpace
        Domain and range (must be ``kind="real"``).
    sigma : float or dict or sequence of float
        Smoothing width per axis, **in physical units** when the axis has
        a spacing ``d`` (converted as ``sigma_samples = sigma / d``) and
        **in samples** when ``d`` is ``None``. Three forms:

        - scalar — applied to every smoothable axis (the spatial axes of
          a ``ModelSpace``; all axes otherwise);
        - dict ``{axis_name: sigma}`` — only the named axes;
        - sequence aligned with ``space.axes`` — one value per axis.

        Axes with ``sigma == 0`` are skipped.

    Raises
    ------
    ValueError
        On negative sigma, a complex space, a sequence of wrong length,
        or a kernel radius that exceeds the axis length (replicate
        padding requires ``ceil(4 * sigma_samples) < n``).

    Notes
    -----
    The adjoint is autograd-derived — deliberately not hand-written: with
    replicate padding the adjoint is *not* another Gaussian convolution
    (boundary columns accumulate the pad weights), and autograd gets those
    boundary terms exactly right.
    """

    linearity = "linear"

    def __init__(
        self,
        space: VectorSpace,
        sigma: float | dict[str, float] | Sequence[float],
    ):
        if space.kind != "real":
            raise ValueError(
                f"[{space.label}] GaussianSmoother supports real spaces only"
            )
        super().__init__(space, space, label="gaussian_smoother")
        plan = self._resolve_sigmas(space, sigma)
        self._dims: tuple[int, ...] = tuple(dim for dim, _ in plan)
        self._radii: tuple[int, ...] = ()
        radii = []
        for i, (dim, sig_samples) in enumerate(plan):
            ax = space.axes[dim]
            radius = max(1, math.ceil(4.0 * sig_samples))
            if radius > ax.n - 1:
                raise ValueError(
                    f"[{space.label}] sigma too large along {ax.name!r}: "
                    f"kernel radius {radius} needs n > {radius}, got n={ax.n}"
                )
            t = torch.arange(-radius, radius + 1, dtype=torch.float64)
            kernel = torch.exp(-0.5 * (t / sig_samples) ** 2)
            kernel = kernel / kernel.sum()  # sum-1: preserves constants
            self.register_buffer(f"_kernel_{i}", kernel)
            radii.append(radius)
        self._radii = tuple(radii)

    @staticmethod
    def _resolve_sigmas(
        space: VectorSpace,
        sigma: float | dict[str, float] | Sequence[float],
    ) -> list[tuple[int, float]]:
        """Normalize ``sigma`` to ``[(dim, sigma_in_samples), ...]``."""
        per_dim: dict[int, float] = {}
        if isinstance(sigma, dict):
            for name, s in sigma.items():
                per_dim[space.axis_index(name)] = float(s)
        elif isinstance(sigma, numbers.Real):  # incl. numpy scalars
            spatial = getattr(space, "spatial_axes", None)
            dims = (
                [space.axis_index(ax.name) for ax in spatial]
                if spatial is not None
                else list(range(space.ndim))
            )
            per_dim = {dim: float(sigma) for dim in dims}
        else:
            values = [float(s) for s in sigma]
            if len(values) != space.ndim:
                raise ValueError(
                    f"[{space.label}] sigma sequence length {len(values)} "
                    f"!= ndim {space.ndim}"
                )
            per_dim = dict(enumerate(values))
        plan: list[tuple[int, float]] = []
        for dim in sorted(per_dim):
            s = per_dim[dim]
            if s < 0:
                raise ValueError(f"[{space.label}] sigma must be >= 0, got {s}")
            if s == 0:
                continue  # skipped axis
            ax = space.axes[dim]
            plan.append((dim, s / ax.d if ax.d is not None else s))
        return plan

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Smooth ``x`` along each configured axis in turn.

        Parameters
        ----------
        x : torch.Tensor
            Element of ``domain``.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Smoothed tensor, same shape as ``x``.
        """
        pairs = zip(self._dims, self._radii, strict=True)
        for i, (dim, radius) in enumerate(pairs):
            kernel = getattr(self, f"_kernel_{i}")
            weight = kernel.to(dtype=x.dtype, device=x.device)
            # symmetric kernel: correlation == convolution, no flip needed
            x = _conv1d_along(x, dim, weight, radius, radius, "replicate")
        return x


class Convolution(Operator):
    """1-D convolution with a fixed kernel along one axis.

    Computes the **true convolution** $y[i] = \\sum_j k[j] \\, x[i-j]$ (the
    kernel is flipped before the underlying ``F.conv1d``, which by itself
    computes cross-correlation). Zero padding; ``mode="same"`` output
    matches ``numpy.convolve(x, kernel, mode="same")``: length ``n``,
    centered on the full convolution.

    Parameters
    ----------
    space : VectorSpace
        Domain and range (must be ``kind="real"``).
    kernel : torch.Tensor
        1-D filter taps (e.g. a source wavelet); registered as a buffer.
        Length must not exceed the axis length.
    axis : str or int
        Axis to convolve along, by name or dimension index.
    mode : {"same"}, optional
        Output-length mode; only ``"same"`` is supported (default).

    Raises
    ------
    ValueError
        On a non-1-D or too-long kernel, a complex space or kernel, or an
        unsupported ``mode``.

    Notes
    -----
    Every non-convolved dimension is folded into the conv batch, so a
    single ``F.conv1d`` call filters all traces at once. The adjoint
    (autograd) is correlation with the same kernel — the usual
    convolution/correlation duality under zero padding.
    """

    linearity = "linear"

    def __init__(
        self,
        space: VectorSpace,
        kernel: torch.Tensor,
        axis: str | int,
        mode: str = "same",
    ):
        if space.kind != "real":
            raise ValueError(
                f"[{space.label}] Convolution supports real spaces only"
            )
        if mode != "same":
            raise ValueError(f'mode must be "same", got {mode!r}')
        dim = _resolve_axis(space, axis)
        ax = space.axes[dim]
        kernel = torch.as_tensor(kernel).detach().clone()
        if kernel.ndim != 1 or kernel.numel() == 0:
            raise ValueError(
                f"kernel must be a non-empty 1-D tensor, got shape "
                f"{tuple(kernel.shape)}"
            )
        if kernel.is_complex():
            raise ValueError("kernel must be real")
        if kernel.numel() > ax.n:
            raise ValueError(
                f"[{space.label}] kernel length {kernel.numel()} exceeds "
                f"axis {ax.name!r} length {ax.n}"
            )
        super().__init__(space, space, label=f"conv({ax.name})")
        self.dim = dim
        self.mode = mode
        self.register_buffer("kernel", kernel)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Convolve ``x`` with the kernel along the configured axis.

        Parameters
        ----------
        x : torch.Tensor
            Element of ``domain``.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Convolved tensor, same shape as ``x``.
        """
        k = self.kernel.to(dtype=x.dtype, device=x.device)
        weight = torch.flip(k, dims=(0,))  # flip => true convolution
        n_taps = weight.numel()
        # numpy-"same" alignment: full[(K-1)//2 : (K-1)//2 + n]
        pad_left = n_taps // 2
        pad_right = (n_taps - 1) // 2
        return _conv1d_along(x, self.dim, weight, pad_left, pad_right,
                             "constant")


class Fourier(Operator):
    """Unitary discrete Fourier transform over one or more axes.

    Full FFT (``torch.fft.fftn``) with ``norm="ortho"``, so the operator
    is unitary on complex domains: the adjoint equals the inverse and
    $\\langle Fx, Fy\\rangle = \\langle x, y\\rangle$.

    Parameters
    ----------
    space : VectorSpace
        Domain; ``kind`` may be ``"real"`` or ``"complex"``.
    axes : sequence of str or int, optional
        Axes to transform (default: all axes).

    Notes
    -----
    - **Range:** same shape, ``kind="complex"``; each transformed
      coordinate axis is replaced by ``Axis(f"k_{name}", n, d=None,
      unit=f"1/{unit}")``. ``d`` is ``None`` deliberately: FFT bins are
      in ``fftfreq`` order (nonnegative frequencies first, then the
      negative half), which no linear ``Axis`` can represent. Physical
      bin frequencies are ``torch.fft.fftfreq(n, d)`` of the domain axis.
    - **Real domains:** the adjoint of
      $F : \\mathbb{R}^n \\to \\mathbb{C}^n$ maps back into the
      real subspace — autograd takes the real part of the gradient for a
      real leaf, which *is* the correct adjoint
      $\\mathrm{Re} \\circ F^{-1}$ onto $\\mathbb{R}^n$. The
      hand-written :meth:`_adjoint` implements the same map explicitly.
      Because $F$ is an isometry onto its image, its pseudo-inverse
      equals its adjoint: :meth:`inverse` and :meth:`adjoint` apply the
      *same* map ($\\mathrm{Re} \\circ F^{-1}$). A true inverse exists
      only on conjugate-symmetric spectra (transforms of real signals),
      where that map is exact.
    """

    linearity = "linear"

    def __init__(
        self, space: VectorSpace, axes: Sequence[str | int] | None = None
    ):
        if axes is None:
            dims = tuple(range(space.ndim))
        else:
            dims = tuple(_resolve_axis(space, ax) for ax in axes)
            if len(set(dims)) != len(dims):
                raise ValueError(f"[{space.label}] duplicate axes in {axes!r}")
            if not dims:
                raise ValueError(f"[{space.label}] axes must be non-empty")
        new_axes = []
        for i, ax in enumerate(space.axes):
            if i in dims:
                # d=None: fftn output is in fftfreq (wrap-around) order, which
                # a linear Axis cannot describe — see the class Notes.
                new_axes.append(
                    Axis(
                        f"k_{ax.name}",
                        ax.n,
                        d=None,
                        unit=f"1/{ax.unit}" if ax.unit else "",
                    )
                )
            else:
                new_axes.append(ax)
        range_space = VectorSpace(
            axes=new_axes, kind="complex", label=f"fourier({space.label})"
        )
        super().__init__(space, range_space, label=f"fourier({space.label})")
        self._dims = dims

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Forward FFT over the configured axes (``norm="ortho"``).

        Parameters
        ----------
        x : torch.Tensor
            Element of ``domain`` (real or complex — ``fftn`` promotes).
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Complex spectrum in ``range``.
        """
        return torch.fft.fftn(x, dim=self._dims, norm="ortho")

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """Hand-written adjoint $F^H = F^{-1}$ (real part on real domains)."""
        z = torch.fft.ifftn(y, dim=self._dims, norm="ortho")
        return z.real if self.domain.kind == "real" else z

    def inverse(self) -> Operator:
        """The inverse-FFT operator $F^{-1}$ from ``range`` to ``domain``.

        Returns
        -------
        Operator
            Maps complex spectra back to the original space
            (complex→complex, or complex→real via the real part when the
            original domain is real — exact on transforms of real
            signals; the same map as :meth:`adjoint`, see the class
            notes).
        """
        return _InverseFourier(self)


class _InverseFourier(Operator):
    """Inverse FFT returned by :meth:`Fourier.inverse`.

    ``forward`` is ``ifftn(..., norm="ortho")``; when the original domain
    is real the real part is taken (exact for conjugate-symmetric
    spectra, i.e. transforms of real signals). ``inverse()`` returns the
    original forward operator.
    """

    linearity = "linear"

    def __init__(self, fourier: Fourier):
        super().__init__(
            fourier.range, fourier.domain, label=f"{fourier.label}.inverse"
        )
        self._fourier = fourier
        self._dims = fourier._dims

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Inverse FFT of a spectrum ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Element of the spectral space.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Element of the original space (real when it is real-kind).
        """
        z = torch.fft.ifftn(x, dim=self._dims, norm="ortho")
        return z.real if self.range.kind == "real" else z

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """Hand-written adjoint $(F^{-1})^H = F$ (real input embeds into
        $\\mathbb{C}$)."""
        return torch.fft.fftn(y, dim=self._dims, norm="ortho")

    def inverse(self) -> Operator:
        """The original forward :class:`Fourier` operator."""
        return self._fourier


class WavenumberFilter(Operator):
    r"""Real→real low-, high-, or band-pass filter in the wavenumber domain.

    ``fftn → multiply a smooth separable mask → ifftn → real part``. Each
    filtered axis contributes a 1-D mask in ``|k|`` built from raised-cosine
    transitions (hard cutoffs ring in space — Gibbs — the taper does not).
    The pass band is selected by which cutoffs are supplied:

    - ``kmax`` only — **low-pass**: 1 up to $0.85\,k_{max}$, a raised-cosine
      roll-off to 0 across $[0.85\,k_{max}, k_{max}]$, 0 beyond.
    - ``kmin`` only — **high-pass**: 0 up to $0.85\,k_{min}$, a raised-cosine
      ramp to 1 across $[0.85\,k_{min}, k_{min}]$, 1 beyond.
    - both — **band-pass**: the product of the two, passing
      $k_{min} \lesssim |k| \lesssim k_{max}$.

    Parameters
    ----------
    space : VectorSpace
        Domain and range (must be ``kind="real"``).
    kmax : float or dict or sequence of float, optional
        Upper cutoff wavenumber in **physical units** (cycles per axis
        unit) — the low-pass edge: a scalar for all filtered axes, a dict
        ``{axis_name: kmax}``, or a sequence aligned with the filtered
        ``axes``.
    kmin : float or dict or sequence of float, optional
        Lower cutoff wavenumber (same forms) — the high-pass edge. At
        least one of ``kmax``/``kmin`` must be given; supply both for a
        band-pass. Where both apply to an axis, ``kmin < kmax`` is
        required.
    axes : sequence of str or int, optional
        Axes to filter. Default: every axis with a known spacing
        (``Axis.d is not None``) — the spatial axes of a ``ModelSpace``,
        the time axis of a ``DataSpace``.

    Raises
    ------
    ValueError
        If neither cutoff is given, if a filtered axis has ``d=None``
        (physical wavenumbers need a spacing), on non-positive cutoffs, on
        ``kmin >= kmax``, or on a complex space.

    Notes
    -----
    - The mask is separable (a product of per-axis 1-D masks in ``|k|``)
      and **even** in every wavenumber, so real inputs map to real
      outputs exactly: taking ``.real`` after the inverse FFT only
      discards roundoff.
    - **Self-adjoint:** $A = F^H M F$ with $M$ real, diagonal, even
      and $F$ unitary, so $A^H = A$; :meth:`_adjoint` is hand-written
      as the forward itself.
    """

    linearity = "linear"

    #: Raised-cosine transition start, as a fraction of each cutoff.
    _TAPER = 0.85

    def __init__(
        self,
        space: VectorSpace,
        kmax: float | dict[str, float] | Sequence[float] | None = None,
        kmin: float | dict[str, float] | Sequence[float] | None = None,
        axes: Sequence[str | int] | None = None,
    ):
        if space.kind != "real":
            raise ValueError(
                f"[{space.label}] WavenumberFilter supports real spaces only"
            )
        if kmax is None and kmin is None:
            raise ValueError(
                f"[{space.label}] give at least one of kmax/kmin"
            )
        if axes is None:
            dims = tuple(
                i for i, ax in enumerate(space.axes) if ax.d is not None
            )
            if not dims:
                raise ValueError(
                    f"[{space.label}] no axis has a spacing (Axis.d); pass "
                    "explicit axes on a space with sampled axes"
                )
        else:
            dims = tuple(_resolve_axis(space, ax) for ax in axes)
            if len(set(dims)) != len(dims):
                raise ValueError(f"[{space.label}] duplicate axes in {axes!r}")
            if not dims:
                raise ValueError(f"[{space.label}] axes must be non-empty")
        kmax_per_dim = (
            self._resolve_k(space, kmax, dims, "kmax")
            if kmax is not None
            else None
        )
        kmin_per_dim = (
            self._resolve_k(space, kmin, dims, "kmin")
            if kmin is not None
            else None
        )
        if kmax_per_dim is not None and kmin_per_dim is not None:
            for dim in dims:
                if kmin_per_dim[dim] >= kmax_per_dim[dim]:
                    raise ValueError(
                        f"[{space.label}] kmin must be < kmax, got "
                        f"kmin={kmin_per_dim[dim]}, kmax={kmax_per_dim[dim]} "
                        f"on axis {space.axes[dim].name!r}"
                    )
        super().__init__(space, space, label="wavenumber_filter")
        self._dims = dims
        mask = torch.ones((), dtype=torch.float64)
        for dim in dims:
            ax = space.axes[dim]
            if ax.d is None:
                raise ValueError(
                    f"[{space.label}] axis {ax.name!r} has no spacing "
                    "(Axis.d is None); physical wavenumbers need a sampled axis"
                )
            k_abs = torch.fft.fftfreq(ax.n, d=ax.d, dtype=torch.float64).abs()
            mask_1d = self._axis_mask(
                k_abs,
                kmin_per_dim[dim] if kmin_per_dim is not None else None,
                kmax_per_dim[dim] if kmax_per_dim is not None else None,
            )
            shape = [1] * space.ndim
            shape[dim] = ax.n
            mask = mask * mask_1d.view(shape)
        self.register_buffer("mask", mask)

    @classmethod
    def _axis_mask(
        cls,
        k_abs: torch.Tensor,
        kmin: float | None,
        kmax: float | None,
    ) -> torch.Tensor:
        """1-D mask in ``|k|``: raised-cosine low-/high-/band-pass edges."""
        mask = torch.ones_like(k_abs)
        if kmax is not None:  # low-pass roll-off: 1 below, 0 above
            k0 = cls._TAPER * kmax
            u = ((k_abs - k0) / (kmax - k0)).clamp(0.0, 1.0)
            mask = mask * 0.5 * (1.0 + torch.cos(math.pi * u))
        if kmin is not None:  # high-pass ramp: 0 below, 1 above
            k0 = cls._TAPER * kmin
            u = ((k_abs - k0) / (kmin - k0)).clamp(0.0, 1.0)
            mask = mask * 0.5 * (1.0 - torch.cos(math.pi * u))
        return mask

    @staticmethod
    def _resolve_k(
        space: VectorSpace,
        k: float | dict[str, float] | Sequence[float],
        dims: tuple[int, ...],
        name: str,
    ) -> dict[int, float]:
        """Normalize a cutoff spec to a per-dimension mapping (validated > 0)."""
        if isinstance(k, dict):
            resolved = {space.axis_index(n): float(v)
                        for n, v in k.items()}
            missing = [d for d in dims if d not in resolved]
            if missing:
                names = [space.axes[d].name for d in missing]
                raise ValueError(f"[{space.label}] {name} missing for {names}")
        elif isinstance(k, numbers.Real):  # incl. numpy scalars
            resolved = {dim: float(k) for dim in dims}
        else:
            values = [float(v) for v in k]
            if len(values) != len(dims):
                raise ValueError(
                    f"[{space.label}] {name} sequence length {len(values)} != "
                    f"number of filtered axes {len(dims)}"
                )
            resolved = dict(zip(dims, values, strict=True))
        for dim in dims:
            if resolved[dim] <= 0:
                raise ValueError(
                    f"[{space.label}] {name} must be > 0, got {resolved[dim]} "
                    f"on axis {space.axes[dim].name!r}"
                )
        return resolved

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Filter ``x``: FFT, taper mask, inverse FFT, real part.

        Parameters
        ----------
        x : torch.Tensor
            Element of ``domain`` (real).
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Filtered tensor, same shape and (real) dtype as ``x``.
        """
        spectrum = torch.fft.fftn(x, dim=self._dims, norm="ortho")
        # cast keeps the complex dtype (float64 mask would promote it)
        spectrum = spectrum * self.mask.to(dtype=x.dtype, device=x.device)
        out = torch.fft.ifftn(spectrum, dim=self._dims, norm="ortho")
        return out.real  # exact: even real mask preserves conj symmetry

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """Hand-written adjoint: the operator is self-adjoint ($A^H = A$)."""
        return self.forward(y)
