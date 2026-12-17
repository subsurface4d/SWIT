r"""Data-misfit functionals $\chi(d_{syn}, d_{obs})$.

Every misfit is a hyperparameter-only callable, no space at construction::

    J = misfit(d_syn, d_obs, mask=None)   # 0-dim tensor, differentiable
                                          # w.r.t. d_syn

``mask`` marks live traces (bool/float, broadcastable to
``d_syn.shape[:-1]``; see :class:`Misfit`). Dead traces are excluded from
the objective in **every** misfit by multiplying the residual terms.

Available misfits: :class:`L2`, :class:`L1`, :class:`GC` (global
correlation), :class:`CC` (cross-correlation traveltime), :class:`W2`
(trace-wise quadratic
Wasserstein), :class:`Envelope` (Hilbert-envelope L2), :class:`Phase`
(exponentiated instantaneous phase), and :class:`DD`
(double-difference, receiver-pair differential L2).

Reduction convention
--------------------
The scalar is the **mean over all samples** — for :class:`L2`/:class:`L1`/
:class:`Envelope`/:class:`Phase` over every ``(trace, time)`` sample, for
:class:`DD` over every ``(pair, time)`` sample, for
:class:`GC`/:class:`CC`/:class:`W2` over every trace.
Masked/dead traces contribute *zero to the
numerator but stay in the denominator*: this is the ``'mean'`` convention
used by ``Problem``. L2, L1, Envelope, and DD use only the explicit
``mask``: zero amplitude is valid data and must not suppress a residual.
GC, CC, W2, and Phase also exclude traces with near-zero amplitude in
either dataset, where arrival/normalized-shape measurements are undefined.

The :class:`CC` adjoint is a hand-written
:class:`torch.autograd.Function`.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from swit.core import runtime

__all__ = [
    "CC",
    "DD",
    "GC",
    "L1",
    "L2",
    "W2",
    "Envelope",
    "Misfit",
    "Phase",
    "available",
    "get",
]


def _reduce(
    loss: torch.Tensor,
    valid: torch.Tensor,
    shape: tuple,
    reduction: str,
) -> torch.Tensor:
    """Mask and reduce a per-sample loss under the module convention.

    A single reducer for both misfit families. The trailing axis ``k`` of
    ``loss`` is the per-trace sample axis: ``k = nt`` for the sample-wise
    misfits (:class:`L2`/:class:`L1`/:class:`Envelope`/:class:`Phase`), and
    ``k = 1`` for the per-trace misfits (:class:`GC`/:class:`CC`/
    :class:`W2`), whose value has already collapsed the time
    axis to one number per trace.

    Parameters
    ----------
    loss : torch.Tensor
        Per-sample loss of shape ``(nbatch, k)`` (unmasked).
    valid : torch.Tensor
        Flat live-trace mask ``(nbatch,)``; dead/masked traces are zeroed
        but stay in the ``'mean'`` denominator.
    shape : tuple
        Original data shape ``(..., nt)``; restores the trace dimensions
        when ``reduction='none'``.
    reduction : {"mean", "sum", "none"}
        ``'mean'`` averages over every ``(trace, k)`` slot, ``'sum'`` sums
        them, ``'none'`` yields the per-trace map of shape ``shape[:-1]``
        (the mean over ``k`` — a time-mean for the sample-wise misfits, the
        trace scalar for the per-trace ones).

    Returns
    -------
    torch.Tensor
        Scalar loss, or per-trace losses of shape ``shape[:-1]``.
    """
    loss = loss * (valid if valid.dim() == 2 else valid.unsqueeze(-1))
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return loss.mean()
    if reduction == "none":
        return loss.mean(dim=-1).view(shape[:-1])
    raise ValueError(f"Invalid reduction: {reduction}")


def _valid_mask(
    syn_flat: torch.Tensor, obs_flat: torch.Tensor, eps: float = 1e-16
) -> torch.Tensor:
    """Automatic dead-trace mask.

    A trace is live if the sum of absolute amplitudes exceeds ``eps`` in
    *both* datasets. Comparisons detach the result from the graph, so no
    gradient flows through the mask.

    Parameters
    ----------
    syn_flat, obs_flat : torch.Tensor
        Flattened traces of shape ``(nbatch, nt)``.
    eps : float, optional
        Dead-trace amplitude threshold (default ``1e-16``).

    Returns
    -------
    torch.Tensor
        Float mask of shape ``(nbatch,)`` — 1.0 live, 0.0 dead
        (``float32``).
    """
    syn_amp = torch.sum(torch.abs(syn_flat), dim=-1)
    obs_amp = torch.sum(torch.abs(obs_flat), dim=-1)
    mask = ((syn_amp > eps) & (obs_amp > eps)).float()
    # Data-dependent sync — elided in hot loops via runtime.validation().
    if runtime.validation() != "off" and mask.sum() == 0:
        runtime.logger.warning(
            "all traces identified as dead (zero amplitude); check the "
            "data or the dead-trace threshold"
        )
    return mask


def _combine_mask(
    valid: torch.Tensor, mask: torch.Tensor | None, batch_shape: tuple[int, ...]
) -> torch.Tensor:
    """Fold a user-supplied live-trace ``mask`` into the automatic mask.

    Parameters
    ----------
    valid : torch.Tensor
        Automatic mask, flat shape ``(nbatch,)``.
    mask : torch.Tensor or None
        Bool/float live-trace mask, broadcastable to ``batch_shape``
        (e.g. ``(nsrc_sel, nrec)``) or carrying a trailing singleton time
        axis (e.g. ``(1, nsrc_sel, nrec, 1)``). Treated as a constant
        (detached).
    batch_shape : tuple of int
        Trace grid ``d.shape[:-1]``, e.g. ``(ncomp, nsrc_sel, nrec)``.

    Returns
    -------
    torch.Tensor
        Combined flat mask ``(nbatch,)`` (product of both masks).
    """
    if mask is None:
        return valid
    m = torch.as_tensor(mask, device=valid.device).detach()
    m = m.to(valid.dtype)
    if m.dim() == len(batch_shape) + 1:
        if m.shape[-1] != 1:
            # full-shape mask: per-sample weights (e.g. a live-pick mask
            # on a (nsrc, nrec) traveltime table) — zeroed samples stay
            # in the 'mean' denominator, like dead traces
            return valid.unsqueeze(-1) * m.reshape(len(valid), -1)
        m = m.squeeze(-1)
    try:
        m = torch.broadcast_to(m, batch_shape)
    except RuntimeError:
        raise ValueError(
            f"mask of shape {tuple(m.shape)} does not broadcast to the "
            f"trace grid {batch_shape}"
        ) from None
    return valid * m.reshape(-1)


def _analytic_signal(x_flat: torch.Tensor) -> torch.Tensor:
    """FFT analytic signal ``x + i H(x)`` along the last axis.

    Mirrors the filter of ``swit.problem.preprocessors.Envelope``:
    2 for positive frequencies, 1 for DC and (even ``nt``) Nyquist,
    0 for negative frequencies.
    """
    n = x_flat.shape[-1]
    f = torch.fft.fft(x_flat, dim=-1)
    freqs = torch.fft.fftfreq(n, device=x_flat.device)
    h = torch.zeros_like(freqs)
    h[freqs > 0] = 2.0
    h[freqs == 0] = 1.0
    if n % 2 == 0:
        h[n // 2] = 1.0
    return torch.fft.ifft(f * h, dim=-1)


class Misfit:
    """Base class defining the uniform misfit contract.

    Instances are callables ``misfit(d_syn, d_obs, mask=None)`` returning a
    0-dim tensor differentiable w.r.t. ``d_syn``. Subclasses implement
    :meth:`_evaluate`; construction takes hyperparameters only (no spaces —
    misfits are data-shape agnostic and accept any ``(..., nt)`` layout,
    waveform ``(ncomp, nsrc, nrec, nt)`` or e.g. dispersion curves
    ``(nsrc, nfreq)``).

    Parameters of ``__call__``
    --------------------------
    d_syn, d_obs : torch.Tensor
        Synthetic and observed data, identical shape ``(..., nt)``.
    mask : torch.Tensor, optional
        Live-trace mask (1/True = live), broadcastable to
        ``d_syn.shape[:-1]`` — typically ``(nsrc_sel, nrec)`` — or shaped
        ``(1, nsrc_sel, nrec, 1)`` with a trailing singleton time axis.
        For normalized-shape losses, combined with their automatic
        dead-trace mask. Residual losses use this explicit mask alone.

    Notes
    -----
    Reduction is the ``'mean'`` convention (module docstring): masked
    terms are zeroed but the denominator stays the total count.
    :meth:`trace_map` returns the per-trace map (``reduction='none'``).
    """

    def __call__(
        self,
        d_syn: torch.Tensor,
        d_obs: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Scalar misfit (0-dim tensor), differentiable w.r.t. ``d_syn``."""
        return self._evaluate(d_syn, d_obs, mask, "mean")

    def trace_map(
        self,
        d_syn: torch.Tensor,
        d_obs: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-trace misfit of shape ``d_syn.shape[:-1]`` (for QC)."""
        return self._evaluate(d_syn, d_obs, mask, "none")

    def _evaluate(
        self,
        d_syn: torch.Tensor,
        d_obs: torch.Tensor,
        mask: torch.Tensor | None,
        reduction: str,
    ) -> torch.Tensor:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class L2(Misfit):
    r"""Least-squares waveform misfit with explicit trace masking.

    Sample-wise squared error ``(d_syn - d_obs)**2``; explicitly masked traces
    are zeroed before the reduction (mean over all samples; see module
    docstring). The classical FWI objective (Tarantola, 1984).

    References
    ----------
    Tarantola, A. (1984). Inversion of seismic reflection data in the
    acoustic approximation. Geophysics, 49(8), 1259-1266.
    """

    def _evaluate(self, d_syn, d_obs, mask, reduction):
        nt = d_syn.shape[-1]
        syn_flat = d_syn.reshape(-1, nt)
        obs_flat = d_obs.reshape(-1, nt)
        valid = syn_flat.new_ones(syn_flat.shape[0])
        valid = _combine_mask(valid, mask, tuple(d_syn.shape[:-1]))
        loss = (syn_flat - obs_flat) ** 2
        return _reduce(loss, valid, d_syn.shape, reduction)


class L1(Misfit):
    r"""Least-absolute-deviation misfit with explicit trace masking.

    Sample-wise absolute error ``|d_syn - d_obs|`` — more robust to
    outliers than :class:`L2`. Same explicit masking and reduction conventions.
    Robustness of the :math:`\ell_1` residual for FWI is analyzed in
    Brossier et al. (2010).

    References
    ----------
    Brossier, R., Operto, S., & Virieux, J. (2010). Which data residual
    norm for robust elastic frequency-domain full waveform inversion?
    Geophysics, 75(3), R37-R46.
    """

    def _evaluate(self, d_syn, d_obs, mask, reduction):
        nt = d_syn.shape[-1]
        syn_flat = d_syn.reshape(-1, nt)
        obs_flat = d_obs.reshape(-1, nt)
        valid = syn_flat.new_ones(syn_flat.shape[0])
        valid = _combine_mask(valid, mask, tuple(d_syn.shape[:-1]))
        loss = torch.abs(syn_flat - obs_flat)
        return _reduce(loss, valid, d_syn.shape, reduction)


class GC(Misfit):
    r"""Global-correlation misfit $\frac{1}{2}(1 - \cos\angle(d_{syn}, d_{obs}))$.

    Normalized zero-lag cross-correlation mapped to a per-trace loss in
    ``[0, 1]`` — insensitive to absolute amplitude, sensitive to phase and
    waveform shape. Dead/masked traces are zeroed. The global-correlation
    norm for (multi-source) FWI is due to Choi & Alkhalifah (2012).

    Parameters
    ----------
    eps : float, optional
        Stability constant for the normalizations and the dead-trace
        threshold (default ``1e-12``).

    References
    ----------
    Choi, Y., & Alkhalifah, T. (2012). Application of multi-source
    waveform inversion to marine streamer data using the global
    correlation norm. Geophysical Prospecting, 60(4), 748-758.
    """

    def __init__(self, eps: float = 1e-12):
        self.eps = eps

    def _evaluate(self, d_syn, d_obs, mask, reduction):
        nt = d_syn.shape[-1]
        syn_flat = d_syn.reshape(-1, nt)
        obs_flat = d_obs.reshape(-1, nt)
        valid = _valid_mask(syn_flat, obs_flat, eps=self.eps)
        valid = _combine_mask(valid, mask, tuple(d_syn.shape[:-1]))
        # cosine_similarity normalizes internally.
        corr = F.cosine_similarity(syn_flat, obs_flat, dim=-1, eps=self.eps)
        loss_map = (-1.0 * corr + 1) * 0.5
        return _reduce(loss_map.unsqueeze(-1), valid, d_syn.shape, reduction)

    def __repr__(self) -> str:
        return f"GC(eps={self.eps!r})"


class CC(Misfit):
    r"""Cross-correlation traveltime misfit $\frac{1}{2}\sum\Delta\tau^2$ (samples).

    Per trace, the time lag maximizing the cross-correlation between
    synthetic and observed data is found by FFT; the loss penalizes the
    squared lag *in samples* (not physical time). Gradients come from
    the hand-written adjoint source of :class:`CC._CCFunction`
    (Luo & Schuster, 1991).

    References
    ----------
    Luo, Y., & Schuster, G. T. (1991). Wave-equation traveltime inversion.
    Geophysics, 56(5), 645-653.
    """

    class _CCFunction(torch.autograd.Function):
        r"""Vectorized CC misfit with a hand-written adjoint.

        Forward: per-trace FFT cross-correlation lag, loss
        $\frac{1}{2}\sum \mathrm{shift}^2$ masked over live traces.
        Backward: the Luo-Schuster adjoint source
        $-(\Delta\tau / \|\partial_t s\|^2)\,\partial_t s$ with a
        central-difference time derivative, multiplied by the incoming
        ``grad_output``; under the ``'mean'`` reduction it also carries the
        forward's ``1/N`` factor (``N`` = trace slots in the loss map), so
        ``(J, g)`` stay consistent for line searches.
        """

        @staticmethod
        def forward(ctx, syn, obs, user_mask, reduction):
            """Compute the masked CC traveltime loss.

            Parameters
            ----------
            ctx : torch.autograd.function.FunctionCtx
                Autograd context for the backward pass.
            syn, obs : torch.Tensor
                Data of shape ``(..., nt)``.
            user_mask : torch.Tensor or None
                Flat live-trace mask ``(nbatch,)`` (already combined with any
                broadcasting), or ``None``.
            reduction : str
                ``'mean'``, ``'sum'`` or ``'none'``.
            """
            ctx.shape = syn.shape
            nt = syn.shape[-1]

            syn_flat = syn.reshape(-1, nt)
            obs_flat = obs.reshape(-1, nt)

            valid_mask = _valid_mask(syn_flat, obs_flat)
            if user_mask is not None:
                valid_mask = valid_mask * user_mask

            syn_norm = F.normalize(syn_flat, dim=-1, eps=1e-12)
            obs_norm = F.normalize(obs_flat, dim=-1, eps=1e-12)

            # FFT-based cross-correlation
            n_fft = 2 * nt
            s_f = torch.fft.rfft(syn_norm, n=n_fft, dim=-1)
            o_f = torch.fft.rfft(obs_norm, n=n_fft, dim=-1)
            cc = torch.fft.irfft(s_f * torch.conj(o_f), n=n_fft, dim=-1)

            # Extract lags (global max) relative to the center nt
            cc = torch.roll(cc, shifts=nt, dims=-1)
            batch_argmax = torch.argmax(cc, dim=1)
            shifts = batch_argmax - nt

            shifts_float = shifts.float()
            loss_map = 0.5 * (shifts_float**2)

            ctx.save_for_backward(syn_flat, shifts_float, valid_mask)
            ctx.reduction = reduction

            return _reduce(loss_map.unsqueeze(-1), valid_mask, ctx.shape, reduction)

        @staticmethod
        def backward(ctx, grad_output):
            r"""Adjoint source $-(\Delta\tau / \|\partial_t s\|^2)\,\partial_t s$.

            Scaled by ``grad_output`` and, under ``'mean'``, by ``1/N`` with
            ``N`` the number of trace slots — exactly the denominator of the
            forward's ``loss_map.mean()``.
            """
            syn_flat, shifts, valid_mask = ctx.saved_tensors
            reduction = ctx.reduction

            if reduction not in ("mean", "sum"):
                raise RuntimeError(
                    "CC backward supports only 'mean' or 'sum' reductions"
                )

            # Central-difference time derivative
            s_diff = torch.zeros_like(syn_flat)
            s_diff[:, 1:-1] = (syn_flat[:, 2:] - syn_flat[:, :-2]) / 2.0

            # Per-trace derivative energy (guarded against division by zero)
            norm = torch.sum(s_diff**2, dim=1, keepdim=True)
            norm = torch.where(norm < 1e-12, torch.ones_like(norm), norm)

            shifts_view = shifts.view(-1, 1)
            adjoint_source = -1.0 * (shifts_view / norm) * s_diff
            adjoint_source = adjoint_source * valid_mask.view(-1, 1)
            adjoint_source = adjoint_source * grad_output
            if reduction == "mean":
                # Match the forward's mean over the (nbatch,) loss map.
                adjoint_source = adjoint_source / syn_flat.shape[0]
            adjoint_source = adjoint_source.view(ctx.shape)

            return adjoint_source, None, None, None

    def _evaluate(self, d_syn, d_obs, mask, reduction):
        user_mask = None
        if mask is not None:
            batch_shape = tuple(d_syn.shape[:-1])
            ones = torch.ones(int(np.prod(batch_shape)), device=d_syn.device)
            user_mask = _combine_mask(ones, mask, batch_shape)
        return self._CCFunction.apply(d_syn, d_obs, user_mask, reduction)


class W2(Misfit):
    r"""Trace-wise quadratic Wasserstein misfit (samples\ :sup:`2`).

    Each trace is turned into a nonnegative density, normalized to unit
    mass, and compared to the observed density through the squared
    2-Wasserstein distance of 1-D distributions:

        $W_2^2(p_s, p_o) = \int_0^1 (Q_s(\tau) - Q_o(\tau))^2 \, d\tau$

    with $Q$ the quantile (inverse-CDF) function on the common time grid
    (in samples). The quantiles come from differentiable linear
    interpolation of the cumulative sums onto a uniform $\tau$-grid
    (``searchsorted`` indices detached, interpolation weights carry the
    gradient). W2 compares arrival *positions* rather than pointwise
    amplitudes, which makes it markedly more robust to cycle skipping
    than :class:`L2` (Engquist & Froese, 2014; Yang et al., 2018).
    Vectorized over traces; per-trace losses reduce like :class:`GC`
    (mean over traces).

    Parameters
    ----------
    method : {"softplus", "square", "shift", "envelope"}, optional
        Signed-to-nonnegative density transform (default ``"softplus"``).
        ``"softplus"`` is smooth and sign-aware but compresses large
        negative lobes; ``"square"`` keeps convexity w.r.t. shifts but
        discards polarity (symmetric events become indistinguishable);
        ``"shift"`` (subtract the per-trace minimum) is linear in the
        amplitudes but its data-dependent offset weakens the convexity
        guarantees; ``"envelope"`` uses the Hilbert envelope
        $|d + \mathrm{i}\,H(d)|$, which is already nonnegative and
        polarity-independent, so the density is compared position-for-
        position on the demodulated (slowly varying) amplitude.
    beta : float, optional
        Softplus sharpness for ``method="softplus"`` (default ``1.0``).
    eps : float, optional
        Mass-normalization and interpolation guard (default ``1e-10``);
        also the envelope floor for ``method="envelope"``.

    References
    ----------
    Engquist, B., & Froese, B. D. (2014). Application of the Wasserstein
    metric to seismic signals. Communications in Mathematical Sciences,
    12(5), 979-988.

    Yang, Y., Engquist, B., Sun, J., & Hamfeldt, B. F. (2018). Application
    of optimal transport and the quadratic Wasserstein metric to
    full-waveform inversion. Geophysics, 83(1), R43-R62.
    """

    #: Supported density transforms (see the class docstring).
    METHODS = ("softplus", "square", "shift", "envelope")

    def __init__(self, method: str = "softplus", beta: float = 1.0, eps: float = 1e-10):
        if method not in self.METHODS:
            raise ValueError(
                f"unknown method {method!r}; available: {list(self.METHODS)}"
            )
        self.method = method
        self.beta = float(beta)
        self.eps = eps

    def _density(self, x_flat: torch.Tensor) -> torch.Tensor:
        """Unit-mass nonnegative density per trace, shape ``(nbatch, nt)``."""
        if self.method == "softplus":
            p = F.softplus(x_flat, beta=self.beta)
        elif self.method == "square":
            p = x_flat**2
        elif self.method == "envelope":
            # The Hilbert envelope is already >= 0; the eps**2 floor keeps
            # it (and its gradient) finite where the amplitude vanishes.
            a = _analytic_signal(x_flat)
            p = torch.sqrt(a.real**2 + a.imag**2 + self.eps**2)
        else:  # "shift"
            p = x_flat - x_flat.amin(dim=-1, keepdim=True) + self.eps
        return p / p.sum(dim=-1, keepdim=True).clamp_min(self.eps)

    def _quantiles(self, x_flat: torch.Tensor) -> torch.Tensor:
        """Quantile function on a uniform midpoint tau-grid (in samples)."""
        nt = x_flat.shape[-1]
        p = self._density(x_flat)
        cdf = torch.cumsum(p, dim=-1)
        zero = cdf.new_zeros((cdf.shape[0], 1))
        cdf = torch.cat([zero, cdf], dim=-1)  # (nbatch, nt + 1), cdf[:, 0] = 0
        tau = (torch.arange(nt, device=x_flat.device, dtype=x_flat.dtype) + 0.5) / nt
        tau = tau.expand(cdf.shape[0], nt).contiguous()
        # Segment lookup is detached; the interpolation weights below are
        # differentiable — the standard inverse-CDF trick.
        idx = torch.searchsorted(cdf.detach(), tau, right=True).clamp(1, nt)
        c_lo = torch.gather(cdf, -1, idx - 1)
        c_hi = torch.gather(cdf, -1, idx)
        w = (tau - c_lo) / (c_hi - c_lo).clamp_min(self.eps)
        return (idx - 1).to(x_flat.dtype) + w.clamp(0.0, 1.0)

    def _evaluate(self, d_syn, d_obs, mask, reduction):
        nt = d_syn.shape[-1]
        syn_flat = d_syn.reshape(-1, nt)
        obs_flat = d_obs.reshape(-1, nt)
        valid = _valid_mask(syn_flat, obs_flat)
        valid = _combine_mask(valid, mask, tuple(d_syn.shape[:-1]))
        q_syn = self._quantiles(syn_flat)
        q_obs = self._quantiles(obs_flat)
        loss_map = ((q_syn - q_obs) ** 2).mean(dim=-1)
        return _reduce(loss_map.unsqueeze(-1), valid, d_syn.shape, reduction)

    def __repr__(self) -> str:
        return f"W2(method={self.method!r}, beta={self.beta!r}, eps={self.eps!r})"


class Envelope(Misfit):
    r"""L2 misfit on Hilbert envelopes $\sum(E[d_{syn}] - E[d_{obs}])^2$.

    The envelope $E[d] = |d + \mathrm{i}\,H(d)|$ is the magnitude of the
    FFT analytic signal (same filter as the ``Envelope`` preprocessor,
    including the DC/Nyquist bins). Envelopes vary slowly compared to the
    waveform, demodulating the phase and exposing low-wavenumber model
    information (Wu et al., 2014). Sample-wise loss, reduced like
    :class:`L2` (mean over all samples).

    Parameters
    ----------
    log : bool, optional
        Compare ``log`` envelopes instead — equalizes amplitude ranges
        (default ``False``).
    eps : float, optional
        Envelope floor ``sqrt(|a|**2 + eps**2)`` keeping the magnitude
        (and its gradient) finite at zero amplitude, and the log-envelope
        bounded (default ``1e-12``).

    References
    ----------
    Wu, R.-S., Luo, J., & Wu, B. (2014). Seismic envelope inversion and
    modulation signal model. Geophysics, 79(3), WA13-WA24.

    Bozdağ, E., Trampert, J., & Tromp, J. (2011). Misfit functions for
    full waveform inversion based on instantaneous phase and envelope
    measurements. Geophysical Journal International, 185(2), 845-870.
    """

    def __init__(self, log: bool = False, eps: float = 1e-12):
        self.log = bool(log)
        self.eps = eps

    def _envelope(self, x_flat: torch.Tensor) -> torch.Tensor:
        a = _analytic_signal(x_flat)
        env = torch.sqrt(a.real**2 + a.imag**2 + self.eps**2)
        return torch.log(env) if self.log else env

    def _evaluate(self, d_syn, d_obs, mask, reduction):
        nt = d_syn.shape[-1]
        syn_flat = d_syn.reshape(-1, nt)
        obs_flat = d_obs.reshape(-1, nt)
        valid = syn_flat.new_ones(syn_flat.shape[0])
        valid = _combine_mask(valid, mask, tuple(d_syn.shape[:-1]))
        loss = (self._envelope(syn_flat) - self._envelope(obs_flat)) ** 2
        return _reduce(loss, valid, d_syn.shape, reduction)

    def __repr__(self) -> str:
        return f"Envelope(log={self.log!r}, eps={self.eps!r})"


class Phase(Misfit):
    r"""Exponentiated instantaneous-phase misfit.

    Compares the envelope-normalized analytic signals — equivalently the
    difference of $e^{\mathrm{i}\phi}$ per sample:

        $\chi = \sum \left| \frac{a_s}{|a_s|_\epsilon}
                          - \frac{a_o}{|a_o|_\epsilon} \right|^2$

    where $a = d + \mathrm{i}\,H(d)$ is the analytic signal. This is the
    *exponentiated-phase* variant of the instantaneous-phase family of
    Bozdağ et al. (2011), formalized by Yuan et al. (2020) and chosen for
    smoothness: it avoids explicit phase unwrapping and its $2\pi$
    discontinuities. The floor
    $|a|_\epsilon = \sqrt{|a|^2 + (\epsilon\, \max|a|)^2}$ (per-trace
    peak) stabilizes the division where the envelope vanishes, fading the
    phase contribution of low-amplitude samples to zero. Sample-wise
    loss, reduced like :class:`L2` (mean over all samples).

    Parameters
    ----------
    eps : float, optional
        Amplitude floor as a fraction of the per-trace peak envelope
        (default ``1e-3``).

    References
    ----------
    Yuan, Y. O., Bozdağ, E., Ciardelli, C., Gao, F., & Simons, F. J.
    (2020). The exponentiated phase measurement, and objective-function
    hybridization for adjoint waveform tomography. Geophysical Journal
    International, 221(2), 1145-1164.

    Bozdağ, E., Trampert, J., & Tromp, J. (2011). Misfit functions for
    full waveform inversion based on instantaneous phase and envelope
    measurements. Geophysical Journal International, 185(2), 845-870.
    """

    def __init__(self, eps: float = 1e-3):
        self.eps = eps

    def _unit_analytic(self, x_flat: torch.Tensor) -> torch.Tensor:
        a = _analytic_signal(x_flat)
        power = a.real**2 + a.imag**2
        peak = power.amax(dim=-1, keepdim=True)
        tiny = torch.finfo(power.dtype).tiny
        env = torch.sqrt(power + self.eps**2 * peak + tiny)
        return a / env

    def _evaluate(self, d_syn, d_obs, mask, reduction):
        nt = d_syn.shape[-1]
        syn_flat = d_syn.reshape(-1, nt)
        obs_flat = d_obs.reshape(-1, nt)
        valid = _valid_mask(syn_flat, obs_flat)
        valid = _combine_mask(valid, mask, tuple(d_syn.shape[:-1]))
        diff = self._unit_analytic(syn_flat) - self._unit_analytic(obs_flat)
        loss = diff.real**2 + diff.imag**2
        return _reduce(loss, valid, d_syn.shape, reduction)

    def __repr__(self) -> str:
        return f"Phase(eps={self.eps!r})"


class DD(Misfit):
    r"""Double-difference L2 misfit over receiver pairs.

    Penalizes the differential residual of trace pairs $(i, j)$ along the
    receiver axis (``dim=-2``):

        $\chi = \sum_{(i,j)} \| (s_i - s_j) - (o_i - o_j) \|^2$

    Differencing cancels source-side (and shared path) effects, focusing
    the inversion on structure between receivers (Yuan et al., 2016).
    A pair is live only if *both* members pass the explicit trace
    mask. Zero-amplitude traces remain valid data. Sample-wise loss over
    ``(pair, time)`` slots, reduced like
    :class:`L2`; ``reduction='none'`` (:meth:`Misfit.trace_map`) returns
    a per-*pair* map of shape ``d.shape[:-2] + (npairs,)``.

    Parameters
    ----------
    pairs : array-like, optional
        Explicit ``(2, npairs)`` integer receiver-index pairs. Default
        ``None`` pairs adjacent receivers: ``(i, i+1)``.

    References
    ----------
    Yuan, Y. O., Simons, F. J., & Tromp, J. (2016). Double-difference
    adjoint seismic tomography. Geophysical Journal International,
    206(3), 1599-1618.
    """

    def __init__(self, pairs=None):
        if pairs is not None:
            pairs = torch.as_tensor(pairs, dtype=torch.long)
            if pairs.dim() != 2 or pairs.shape[0] != 2:
                raise ValueError(
                    f"pairs must have shape (2, npairs), got {tuple(pairs.shape)}"
                )
        self.pairs = pairs

    def _pair_indices(
        self, nrec: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pairs is None:
            i = torch.arange(nrec - 1, device=device)
            return i, i + 1
        pairs = self.pairs.to(device)
        if int(pairs.min()) < 0 or int(pairs.max()) >= nrec:
            raise ValueError(
                f"pair indices must lie in [0, {nrec - 1}], got range "
                f"[{int(pairs.min())}, {int(pairs.max())}]"
            )
        return pairs[0], pairs[1]

    def _evaluate(self, d_syn, d_obs, mask, reduction):
        if d_syn.dim() < 2 or d_syn.shape[-2] < 2:
            raise ValueError(
                "DD needs a receiver axis (dim=-2) with at "
                f"least two receivers, got shape {tuple(d_syn.shape)}"
            )
        nt = d_syn.shape[-1]
        syn_flat = d_syn.reshape(-1, nt)
        valid = syn_flat.new_ones(syn_flat.shape[0])
        valid = _combine_mask(valid, mask, tuple(d_syn.shape[:-1]))
        valid = valid.view(d_syn.shape[:-1])
        i, j = self._pair_indices(d_syn.shape[-2], d_syn.device)
        r = (d_syn.index_select(-2, i) - d_syn.index_select(-2, j)) - (
            d_obs.index_select(-2, i) - d_obs.index_select(-2, j)
        )
        # A pair is live only if both members are live.
        pair_valid = valid.index_select(-1, i) * valid.index_select(-1, j)
        loss = r**2 * pair_valid.unsqueeze(-1)
        if reduction == "sum":
            return loss.sum()
        if reduction == "mean":
            return loss.mean()
        if reduction == "none":
            return loss.mean(dim=-1)
        raise ValueError(f"Invalid reduction: {reduction}")

    def __repr__(self) -> str:
        if self.pairs is None:
            return "DD()"
        return f"DD(pairs=<{self.pairs.shape[1]} pairs>)"


_REGISTRY: dict[str, type[Misfit]] = {
    "l2": L2,
    "l1": L1,
    "gc": GC,
    "cc": CC,
    "w2": W2,
    "envelope": Envelope,
    "phase": Phase,
    "dd": DD,
}


def get(name: str) -> type[Misfit]:
    """Look up a misfit class by its lowercase name.

    Parameters
    ----------
    name : str
        One of ``"l2"``, ``"l1"``, ``"gc"``, ``"cc"``, ``"w2"``,
        ``"envelope"``, ``"phase"``, ``"dd"``
        (case-insensitive).

    Returns
    -------
    type[Misfit]
        The misfit class — instantiate it with hyperparameters, e.g.
        ``get("w2")(method="shift")``.

    Raises
    ------
    ValueError
        If ``name`` is unknown.
    """
    try:
        return _REGISTRY[name.lower()]
    except KeyError:
        raise ValueError(
            f"unknown misfit {name!r}; available: {sorted(_REGISTRY)}"
        ) from None


def available() -> tuple[str, ...]:
    """Registry names resolvable by :func:`get` (and by the workflow config)."""
    return tuple(sorted(_REGISTRY))
