"""Differentiable in-loop data preprocessors.

Genuine :class:`~swit.operators.base.Operator` transforms on data spaces,
applied to *both* sides of the misfit — ``d_obs`` once per stage (cached),
``d_syn`` every evaluation — inside the autograd tape. This is the torch
half of the mask/weight flow: masks and weights are *designed* off-loop in
numpy (:mod:`swit.signals`) and *applied* here in torch. All forwards
run under autograd; linearity classes are declared so the law-test sweep
dispatches correctly.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from swit.core import runtime
from swit.core.spaces import Axis, DataSpace, VectorSpace
from swit.operators.base import Operator

__all__ = [
    "DispersionExtractor",
    "EnvelopeTransform",
    "TraceNormalizer",
    "TraceWeighter",
    "available",
    "get",
]


class TraceWeighter(Operator):
    """Trace weighting ``y = w * x`` — masks, mutes, offset weights.

    The one entry point for combining the acquisition ``rec_mask`` with
    user-designed weights (:mod:`swit.signals.masks` builds the arrays;
    this operator applies them in torch). Semantics are those of
    :class:`~swit.operators.basic.Diagonal` with broadcasting: per-trace
    weights ``(nsrc, nrec)`` broadcast over components and time to
    ``(ncomp, nsrc, nrec, nt)``.

    Parameters
    ----------
    space : DataSpace
        Domain and range ``(ncomp, nsrc, nrec, nt)``.
    weights : torch.Tensor or array-like
        Either per-trace weights of shape ``(nsrc, nrec)`` (bool or
        float; broadcast as ``(1, nsrc, nrec, 1)``) or a 4-D tensor
        broadcastable to the space shape. Registered as a buffer.
    label : str, optional
        Descriptive name.

    Notes
    -----
    Supports shot-batched evaluation: with ``shot_idxs`` the stored
    weights are sliced along the source axis (when not broadcast there).
    Linear; the hand-written adjoint is the same weighting (real
    weights).
    """

    linearity = "linear"

    def __init__(
        self,
        space: DataSpace,
        weights: torch.Tensor,
        label: str | None = None,
    ):
        if not isinstance(space, DataSpace):
            raise TypeError(f"space must be a DataSpace, got {type(space).__name__}")
        w = torch.as_tensor(weights)
        if not w.dtype.is_floating_point:
            w = w.to(runtime.get_dtype())  # bool/int masks -> float weights
        if w.dim() == 2:
            if tuple(w.shape) != (space.nsrc, space.nrec):
                raise ValueError(
                    f"per-trace weights must be (nsrc, nrec) = "
                    f"({space.nsrc}, {space.nrec}), got {tuple(w.shape)}"
                )
            w = w[None, :, :, None]
        elif w.dim() == 3:
            # (nsrc, nrec, nt) — the shape signals.masks.build_trace_weights
            # produces for time-dependent mutes.
            if tuple(w.shape) != (space.nsrc, space.nrec, space.nt):
                raise ValueError(
                    f"time-dependent weights must be (nsrc, nrec, nt) = "
                    f"({space.nsrc}, {space.nrec}, {space.nt}), got "
                    f"{tuple(w.shape)}"
                )
            w = w[None]
        elif w.dim() == space.ndim:
            try:
                ok = torch.broadcast_shapes(tuple(w.shape), space.shape) == space.shape
            except RuntimeError:
                ok = False
            if not ok:
                raise ValueError(
                    f"weights of shape {tuple(w.shape)} do not broadcast "
                    f"to the data shape {space.shape}"
                )
        else:
            raise ValueError(
                "weights must be 2-D (nsrc, nrec), 3-D (nsrc, nrec, nt), "
                f"or 4-D broadcastable, got {w.dim()}-D"
            )
        super().__init__(space, space, label=label)
        self.register_buffer("w", w.detach().clone())

    def forward(
        self, x: torch.Tensor, shot_idxs: Any = None, **kwargs: Any
    ) -> torch.Tensor:
        """Weight the traces (sliced along sources for shot batches).

        Parameters
        ----------
        x : torch.Tensor
            Data ``(ncomp, nsrc[_sel], nrec, nt)``.
        shot_idxs : tensor or sequence or slice, optional
            Source indices of a shot batch; slices the stored weights
            along the source axis when they carry one entry per source.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Weighted data, same shape as ``x``.
        """
        w = self.w
        if shot_idxs is not None and w.shape[1] != 1:
            w = w[:, shot_idxs]
        return x * w.to(dtype=x.dtype, device=x.device)

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """Hand-written adjoint: the same (real) diagonal weighting."""
        return y * self.w.to(dtype=y.dtype, device=y.device)


class TraceNormalizer(Operator):
    r"""Per-trace amplitude normalization along the last (time) axis.

    Balances trace amplitudes so the misfit weighs geometry-disadvantaged
    traces equally — a nonlinear but differentiable transform (the
    per-trace scale depends on ``x``). The scale is chosen by ``method``:

    ==============  ====================================================
    ``method``      per-trace transform (over the last axis)
    ==============  ====================================================
    ``"l2"``        $x / (\lVert x\rVert_2 + \mathrm{eps})$ (default)
    ``"l1"``        $x / (\lVert x\rVert_1 + \mathrm{eps})$
    ``"rms"``       $x / (\sqrt{\overline{x^2}} + \mathrm{eps})$
    ``"mse"``       $x / (\overline{x^2} + \mathrm{eps})$
    ``"max"``       $x / (\max\lvert x\rvert + \mathrm{eps})$
    ``"std"``       $(x - \bar{x}) / (\mathrm{std}\,x + \mathrm{eps})$
    ==============  ====================================================

    ``"l2"`` and ``"rms"`` scale by trace energy (RMS is amplitude-per-
    sample, so it is length-independent); ``"max"`` peak-normalizes;
    ``"l1"`` divides by total absolute amplitude; ``"std"`` is the
    standard score, the only method that also removes the per-trace mean.

    Parameters
    ----------
    space : VectorSpace
        Domain and range; time must be the last axis.
    method : str, optional
        Normalization scheme (default ``"l2"``); see the table above.
    eps : float, optional
        Stabilizer added to the per-trace scale (default ``1e-12``).
    label : str, optional
        Descriptive name (default ``"trace_normalizer"``).

    Raises
    ------
    ValueError
        On an unknown ``method`` or non-positive ``eps``.
    """

    linearity = "nonlinear"

    #: Supported normalization schemes (see the class docstring).
    METHODS = ("l2", "l1", "rms", "mse", "max", "std")

    def __init__(
        self,
        space: VectorSpace,
        method: str = "l2",
        eps: float = 1e-12,
        label: str | None = None,
    ):
        super().__init__(space, space, label=label or "trace_normalizer")
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}")
        method = str(method).lower()
        if method not in self.METHODS:
            raise ValueError(
                f"unknown method {method!r}; available: {list(self.METHODS)}"
            )
        self.method = method
        self.eps = float(eps)

    def forward(
        self, x: torch.Tensor, shot_idxs: Any = None, **kwargs: Any
    ) -> torch.Tensor:
        """Normalize each trace by the configured scale (time last axis).

        Parameters
        ----------
        x : torch.Tensor
            Data ``(..., nt)``.
        shot_idxs : optional
            Ignored — the transform is per trace.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Normalized data, same shape as ``x``.
        """
        if self.method == "std":
            xc = x - x.mean(dim=-1, keepdim=True)
            scale = xc.pow(2).mean(dim=-1, keepdim=True).sqrt()
            return xc / (scale + self.eps)
        if self.method == "l2":
            scale = torch.linalg.vector_norm(x, ord=2, dim=-1, keepdim=True)
        elif self.method == "l1":
            scale = torch.linalg.vector_norm(x, ord=1, dim=-1, keepdim=True)
        elif self.method == "rms":
            scale = x.pow(2).mean(dim=-1, keepdim=True).sqrt()
        elif self.method == "mse":
            scale = x.pow(2).mean(dim=-1, keepdim=True)
        else:  # "max"
            scale = x.abs().amax(dim=-1, keepdim=True)
        return x / (scale + self.eps)


class EnvelopeTransform(Operator):
    r"""Trace envelope $|x + \mathrm{i}\,H(x)|$ via the FFT analytic signal.

    Removes phase information so the misfit focuses on energy arrival
    times and amplitudes. Nonlinear, differentiable — note $|\cdot|$ is
    not differentiable exactly at zero amplitude.

    Parameters
    ----------
    space : VectorSpace
        Domain and range; time must be the last axis.
    label : str, optional
        Descriptive name (default ``"envelope"``).
    """

    linearity = "nonlinear"

    def __init__(self, space: VectorSpace, label: str | None = None):
        super().__init__(space, space, label=label or "envelope")

    def forward(
        self, x: torch.Tensor, shot_idxs: Any = None, **kwargs: Any
    ) -> torch.Tensor:
        """Analytic-signal magnitude along the last axis.

        Parameters
        ----------
        x : torch.Tensor
            Data ``(..., nt)``.
        shot_idxs : optional
            Ignored — per-trace transform.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            Envelope, same shape as ``x``.
        """
        n = x.shape[-1]
        f = torch.fft.fft(x, dim=-1)
        freqs = torch.fft.fftfreq(n, device=x.device)
        # Analytic-signal filter: 2 for positive freqs, 1 for DC/Nyquist,
        # 0 for negative freqs.
        h = torch.zeros_like(freqs)
        h[freqs > 0] = 2.0
        h[freqs == 0] = 1.0
        if n % 2 == 0:
            h[n // 2] = 1.0
        analytic = torch.fft.ifft(f * h, dim=-1)
        return analytic.abs()


class DispersionExtractor(Operator):
    r"""Surface-wave dispersion from t-x gathers, differentiably.

    The in-loop half of the MASW toolchain, and the observable of
    wave-equation dispersion inversion (WD; Li & Schuster, 2016; Li,
    Feng & Schuster, 2017): per source, the traces inside an offset
    aperture are transformed to a frequency-velocity panel by the
    phase-shift method (Park et al., 1998) and the fundamental-mode phase
    velocity is read off the panel by a softmax-weighted pick -- a smooth
    surrogate for the ridge maximum whose gradient flows back through the
    transform into the seismograms, so the operator composes with any
    propagator inside :class:`~swit.Problem`.

    Pipeline per source:

    1. keep receivers with ``dist_min <= |x_rec - x_src| <= dist_max``
       (both sides of the source fold onto one offset axis, as a laterally
       invariant medium allows);
    2. real FFT along time (zero-padded by ``pad_factor``), band cut to
       ``[fmin, fmax]``, unit-amplitude spectra
       :math:`u = \hat d / |\hat d|` (Park's amplitude normalization);
    3. phase-shift stack
       :math:`I(v, f) = \bigl|\sum_x \Delta x\, e^{\,2\pi i f x / v}\,
       u(x, f)\bigr|`, normalized to unit maximum per frequency;
    4. ``output="curve"``: the pick
       :math:`c(f) = \sum_v v\,\mathrm{softmax}_v(\beta I(v, f))`;
       ``output="image"``: the normalized panel itself.

    The offline numpy twin -- same transform, hard ``argmax`` picking --
    is :mod:`swit.signals.dispersion`; that is what a practitioner runs on
    observed data before a 1-D inversion, while this operator is what the
    wave-equation inversion differentiates through.

    Parameters
    ----------
    space : DataSpace
        Domain ``(1, nsrc, nrec, nt)`` -- single-component data; ``dt`` and
        ``nt`` are taken from the space.
    rec_x, src_x : array_like
        Receiver / source inline coordinates in meters (lengths ``nrec`` /
        ``nsrc``).  See :meth:`from_acquisition`.
    fmin, fmax : float
        Frequency band of the output in Hz.  The frequency axis is the set
        of FFT bins inside the band, spaced ``1 / (pad_factor * nt * dt)``.
    vmin, vmax : float
        Trial phase-velocity range in m/s (inclusive of ``vmax`` when it
        falls on the grid).
    dist_min, dist_max : float
        Offset aperture in meters.
    dv : float, optional
        Trial-velocity step in m/s (default 10).
    beta : float, optional
        Softmax sharpness of the pick, applied to the unit-max panel
        (default 50).  Larger is closer to ``argmax`` -- and to a
        vanishing, spiky gradient; smaller averages more of the ridge lobe
        into the pick.  Both sides of the misfit are picked the same way,
        so a moderate ``beta`` biases synthetic and observed alike.
    threshold_vel : float, optional
        Continuity guard on the picked curve: a jump larger than this
        (scaled down toward ``fmax``) holds the previous pick.  Off by
        default; it branches on tensor values, so it is not
        ``torch.compile``-friendly.
    pad_factor : float, optional
        FFT zero-padding factor ``>= 1`` (default 1) -- refines the
        frequency axis like the numpy twin's ``pad_factor``.
    min_traces : int, optional
        Sources with fewer live receivers inside the aperture than this
        return an all-zero row (default 5), which the misfits' dead-trace
        masking then ignores.
    output : {"curve", "image"}, optional
        Range of the operator (default ``"curve"``).
    eps : float, optional
        Relative floor for the unit-spectrum normalization, as a fraction
        of the gather's peak spectral amplitude (default 1e-8).
    label : str, optional
        Descriptive name (default ``"dispersion_extractor"``).

    Raises
    ------
    TypeError
        If ``space`` is not a :class:`~swit.core.spaces.DataSpace`.
    ValueError
        On multi-component data, geometry/space length mismatches, an
        empty or inverted band or velocity range, or an unknown ``output``.

    Notes
    -----
    - **Spaces.** ``range`` is ``(src, freq)`` for curves and
      ``(src, vel, freq)`` for images -- non-waveform
      :class:`~swit.core.spaces.VectorSpace`\ s with named axes.  Both
      carry the source axis first; shot-batched validation accounts for
      that, so the operator serves as a :class:`~swit.Problem`
      preprocessor with ``shot_idxs``.
    - **dtype.** Follows the input; the FFT and stack run in the matching
      complex dtype.
    - **Trace amplitudes** never enter the panel (unit spectra), so
      geometrical spreading and coupling variations are irrelevant.

    References
    ----------
    Park, C. B., Miller, R. D., & Xia, J. (1998). Imaging dispersion
    curves of surface waves on multi-channel record. SEG Expanded
    Abstracts.
    Li, J., & Schuster, G. T. (2016). Skeletonized wave equation of
    surface wave dispersion inversion. SEG Expanded Abstracts.
    Li, J., Feng, Z., & Schuster, G. (2017). Wave-equation dispersion
    inversion. GJI, 208(3), 1567-1578.
    """

    linearity = "nonlinear"
    # The domain is waveform data (comp, src, rec, time): batch_dim = 1.
    # The range carries the source axis FIRST; _check_in_space handles it.
    batch_dim = 1

    #: Range kinds this operator can produce.
    OUTPUTS = ("curve", "image")

    def __init__(
        self,
        space: DataSpace,
        rec_x: np.ndarray,
        src_x: np.ndarray,
        *,
        fmin: float,
        fmax: float,
        vmin: float,
        vmax: float,
        dist_min: float,
        dist_max: float,
        dv: float = 10.0,
        beta: float = 50.0,
        threshold_vel: float | None = None,
        pad_factor: float = 1.0,
        min_traces: int = 5,
        output: str = "curve",
        eps: float = 1e-8,
        label: str | None = None,
    ):
        cls = type(self).__name__
        if not isinstance(space, DataSpace):
            raise TypeError(f"space must be a DataSpace, got {type(space).__name__}")
        if space.ncomp != 1:
            raise ValueError(
                f"{cls} expects single-component data, got ncomp={space.ncomp}"
            )
        if space.dt is None:
            raise ValueError(f"{cls} requires a regular time axis (dt is None)")
        # np.array copies: Acquisition hands out read-only coordinate arrays
        rec_x = np.array(rec_x, dtype=np.float64).reshape(-1)
        src_x = np.array(src_x, dtype=np.float64).reshape(-1)
        if len(rec_x) != space.nrec:
            raise ValueError(
                f"rec_x has {len(rec_x)} entries, space has {space.nrec} receivers"
            )
        if len(src_x) != space.nsrc:
            raise ValueError(
                f"src_x has {len(src_x)} entries, space has {space.nsrc} sources"
            )
        output = str(output).lower()
        if output not in self.OUTPUTS:
            raise ValueError(f"output must be one of {self.OUTPUTS}, got {output!r}")
        if not (0.0 <= fmin < fmax):
            raise ValueError(f"need 0 <= fmin < fmax, got fmin={fmin}, fmax={fmax}")
        if not (0.0 < vmin < vmax):
            raise ValueError(f"need 0 < vmin < vmax, got vmin={vmin}, vmax={vmax}")
        if dv <= 0.0:
            raise ValueError(f"dv must be positive, got {dv}")
        if not (0.0 <= dist_min < dist_max):
            raise ValueError(
                f"need 0 <= dist_min < dist_max, got {dist_min}, {dist_max}"
            )
        if beta <= 0.0:
            raise ValueError(f"beta must be positive, got {beta}")
        if pad_factor < 1.0:
            raise ValueError(f"pad_factor must be >= 1, got {pad_factor}")
        if min_traces < 2:
            raise ValueError(f"min_traces must be at least 2, got {min_traces}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        dt, nt = float(space.dt), int(space.nt)
        nfft = max(round(nt * pad_factor), nt)
        f_all = np.fft.rfftfreq(nfft, dt)
        f_idx = np.nonzero((f_all >= fmin) & (f_all <= fmax))[0]
        if f_idx.size < 2:
            raise ValueError(
                f"band [{fmin}, {fmax}] Hz holds {f_idx.size} FFT bin(s) at a "
                f"spacing of {1.0 / (nfft * dt):.4g} Hz; widen the band or "
                "raise pad_factor"
            )
        f_np = f_all[f_idx]
        df = 1.0 / (nfft * dt)
        nv = int(np.floor((vmax - vmin) / dv + 1e-9)) + 1
        v_np = vmin + dv * np.arange(nv)

        src_axis = Axis("src", space.nsrc)
        freq_axis = Axis("freq", int(f_np.size), d=df, o=float(f_np[0]), unit="Hz")
        vel_axis = Axis("vel", nv, d=float(dv), o=float(vmin), unit="m/s")
        if output == "curve":
            range_space = VectorSpace(
                axes=[src_axis, freq_axis], label="dispersion_curves"
            )
        else:
            range_space = VectorSpace(
                axes=[src_axis, vel_axis, freq_axis], label="dispersion_images"
            )
        super().__init__(space, range_space, label=label or "dispersion_extractor")

        self.output = output
        self.dt = dt
        self.nt = nt
        self.nfft = int(nfft)
        self.fmin, self.fmax = float(fmin), float(fmax)
        self.dist_min, self.dist_max = float(dist_min), float(dist_max)
        self.beta = float(beta)
        self.threshold_vel = None if threshold_vel is None else float(threshold_vel)
        self.pad_factor = float(pad_factor)
        self.min_traces = int(min_traces)
        self.eps = float(eps)

        dt_, dev = runtime.get_dtype(), runtime.get_device()
        self.register_buffer("rec_x", torch.as_tensor(rec_x, dtype=dt_, device=dev))
        self.register_buffer("src_x", torch.as_tensor(src_x, dtype=dt_, device=dev))
        self.register_buffer("v", torch.as_tensor(v_np, dtype=dt_, device=dev))
        self.register_buffer("f", torch.as_tensor(f_np, dtype=dt_, device=dev))
        self.register_buffer(
            "f_idx", torch.as_tensor(f_idx, dtype=torch.long, device=dev)
        )
        runtime.logger.info(
            "Initialized %s | output: %s | band: %.3g-%.3g Hz (%d bins, df %.4g) | "
            "velocity: %g-%g m/s (%d, dv %g) | aperture: %g-%g m | beta: %g",
            self.label,
            output,
            f_np[0],
            f_np[-1],
            f_np.size,
            df,
            v_np[0],
            v_np[-1],
            nv,
            dv,
            self.dist_min,
            self.dist_max,
            self.beta,
        )

    # ------------------------------------------------------------------
    @classmethod
    def from_acquisition(cls, acquisition: Any, **kwargs: Any) -> DispersionExtractor:
        """Build from an :class:`~swit.core.acquisition.Acquisition`.

        Uses ``acquisition.data_space`` and the inline (last) coordinate of
        the shared receiver spread and of the sources; the remaining
        keyword arguments are those of the constructor.

        Raises
        ------
        ValueError
            For a per-shot receiver geometry or a multi-component
            acquisition.
        """
        rec = np.asarray(acquisition.rec_coord, dtype=np.float64)
        if rec.ndim != 2:
            raise ValueError(
                f"{cls.__name__}.from_acquisition needs a shared receiver "
                "spread (rec_coord of shape (nrec, sdim))"
            )
        if acquisition.ncomp != 1:
            raise ValueError(
                f"{cls.__name__} expects a single recorded component, got "
                f"{acquisition.rec_comp}"
            )
        src = np.asarray(acquisition.src_coord, dtype=np.float64)
        return cls(acquisition.data_space, rec[:, -1], src[:, -1], **kwargs)

    # ------------------------------------------------------------------
    # validation: the range puts sources first, the domain puts them second
    # ------------------------------------------------------------------
    def _check_in_space(self, t: torch.Tensor, space: VectorSpace, shot_idxs) -> None:
        if shot_idxs is not None and space is self.range:
            if isinstance(t, torch.Tensor) and tuple(t.shape) == space.shape:
                space.check_vector(t)
            else:
                space.subset(shot_idxs, dim=0).check_vector(t)
            return
        super()._check_in_space(t, space, shot_idxs)

    def _select_src(self, shot_idxs: Any) -> torch.Tensor:
        if shot_idxs is None:
            return self.src_x
        if isinstance(shot_idxs, slice):
            return self.src_x[shot_idxs]
        idx = torch.as_tensor(
            np.asarray(shot_idxs).reshape(-1),
            dtype=torch.long,
            device=self.src_x.device,
        )
        return self.src_x.index_select(0, idx)

    # ------------------------------------------------------------------
    # numerics
    # ------------------------------------------------------------------
    def _panel(self, data: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
        """Unit-max phase-shift panel ``(nv, nf)`` of one aperture.

        ``data`` is ``(nrec_use, nt)`` and ``dist`` the matching absolute
        offsets; both are already restricted to the aperture.
        """
        real_dtype = data.dtype
        tiny = torch.finfo(real_dtype).tiny
        order = torch.argsort(dist)
        dist = dist[order]
        spec = torch.fft.rfft(data[order], n=self.nfft, dim=-1)[:, self.f_idx]
        mag = torch.sqrt(spec.real**2 + spec.imag**2 + tiny)
        scale = mag.detach().amax().clamp_min(tiny)
        u = spec / (mag + self.eps * scale)  # unit spectra (nr, nf)

        f = self.f.to(device=data.device, dtype=real_dtype)
        v = self.v.to(device=data.device, dtype=real_dtype)
        k = 2.0 * torch.pi * f[None, :] / v[:, None]  # (nv, nf)
        phase = torch.exp(1j * (k[None] * dist[:, None, None]))  # (nr, nv, nf)
        if dist.numel() > 1:
            dx = torch.gradient(dist)[0]
        else:  # pragma: no cover - guarded by min_traces
            dx = torch.ones_like(dist)
        stack = torch.einsum("r,rvf->vf", dx.to(spec.dtype), phase * u[:, None, :])
        img = torch.sqrt(stack.real**2 + stack.imag**2 + tiny)
        return img / img.amax(dim=0, keepdim=True).clamp_min(tiny)

    def _pick(self, img: torch.Tensor) -> torch.Tensor:
        """Softmax-weighted phase velocity ``(nf,)`` of a unit-max panel."""
        v = self.v.to(device=img.device, dtype=img.dtype)
        w = torch.softmax(self.beta * img, dim=0)
        pick = (w * v[:, None]).sum(dim=0)
        if self.threshold_vel is not None:
            pick = self._continuity_guard(pick)
        return pick

    def _continuity_guard(self, pick: torch.Tensor) -> torch.Tensor:
        """Hold the previous pick across jumps larger than ``threshold_vel``.

        The threshold shrinks linearly from ``threshold_vel`` at ``fmin``
        to a fifth of it at ``fmax`` (the ridge tightens with frequency).
        """
        f = self.f.to(device=pick.device, dtype=pick.dtype)
        span = float(f[-1] - f[0]) or 1.0
        thresh = self.threshold_vel * (0.2 + 0.8 * (f[-1] - f) / span)
        out = pick.clone()
        for i in range(1, out.numel()):
            if float(out[i - 1]) > 1e-5 and float((out[i] - out[i - 1]).abs()) > float(
                thresh[i]
            ):
                out[i] = out[i - 1]
        return out

    def image(self, x: torch.Tensor, shot_idxs: Any = None) -> torch.Tensor:
        """Dispersion panels ``(nsrc_sel, nv, nf)`` regardless of ``output``.

        Rows of sources with too few receivers in the aperture are zero.
        """
        data = x[0]  # (nsrc_sel, nrec, nt)
        src_x = self._select_src(shot_idxs).to(device=x.device, dtype=x.dtype)
        if data.shape[0] != src_x.numel():
            raise ValueError(
                f"[{self.label}] {data.shape[0]} shots in x but {src_x.numel()} "
                "source positions selected"
            )
        rec_x = self.rec_x.to(device=x.device, dtype=x.dtype)
        panels = []
        zero = None
        for isrc in range(src_x.numel()):
            dist = (rec_x - src_x[isrc]).abs()
            sel = (dist >= self.dist_min) & (dist <= self.dist_max)
            # dead traces carry no phase information; leave them out
            sel &= data[isrc].detach().abs().amax(dim=-1) > 0
            if int(sel.sum()) < self.min_traces:
                if zero is None:
                    zero = torch.zeros(
                        (self.v.numel(), self.f.numel()),
                        device=x.device,
                        dtype=x.dtype,
                    )
                panels.append(zero)
                continue
            panels.append(self._panel(data[isrc][sel], dist[sel]))
        return torch.stack(panels, dim=0)

    def forward(
        self, x: torch.Tensor, shot_idxs: Any = None, **kwargs: Any
    ) -> torch.Tensor:
        """Dispersion curves (or panels) for every source in ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Single-component data ``(1, nsrc, nrec, nt)`` -- a shot batch
            when ``shot_idxs`` is given.
        shot_idxs : sequence or tensor or slice, optional
            Survey indices of the sources in ``x`` (default: all).
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            ``(nsrc, nfreq)`` picked phase velocities in m/s, or
            ``(nsrc, nv, nfreq)`` unit-max panels for ``output="image"``.
            Rows of sources with too few receivers in the aperture are
            zero.
        """
        panels = self.image(x, shot_idxs)
        if self.output == "image":
            return panels
        live = panels.detach().amax(dim=(1, 2)) > 0
        curves = torch.stack([self._pick(p) for p in panels], dim=0)
        # keep the dead-row convention exactly zero (a softmax pick of a
        # zero panel would be the mean trial velocity)
        return curves * live[:, None].to(curves.dtype)

    def extra_repr(self) -> str:
        return (
            f"output={self.output}, band=({self.fmin:g}, {self.fmax:g}) Hz, "
            f"vel=({float(self.v[0]):g}, {float(self.v[-1]):g}) m/s, "
            f"aperture=({self.dist_min:g}, {self.dist_max:g}) m, beta={self.beta:g}"
        )


_REGISTRY: dict[str, type[Operator]] = {
    "trace_weighter": TraceWeighter,
    "trace_normalizer": TraceNormalizer,
    "envelope": EnvelopeTransform,
    "dispersion_extractor": DispersionExtractor,
}


def get(name: str) -> type[Operator]:
    """Look up a preprocessor class by its lowercase name.

    Parameters
    ----------
    name : str
        One of ``"trace_weighter"``, ``"trace_normalizer"``,
        ``"envelope"``, ``"dispersion_extractor"`` (case-insensitive).

    Returns
    -------
    type[Operator]
        The preprocessor class — instantiate it with a space and
        hyperparameters, e.g. ``get("trace_normalizer")(space, method="rms")``.

    Raises
    ------
    ValueError
        If ``name`` is unknown.
    """
    try:
        return _REGISTRY[name.lower()]
    except KeyError:
        raise ValueError(
            f"unknown preprocessor {name!r}; available: {sorted(_REGISTRY)}"
        ) from None


def available() -> tuple[str, ...]:
    """Registry names resolvable by :func:`get` (and by the workflow config)."""
    return tuple(sorted(_REGISTRY))
