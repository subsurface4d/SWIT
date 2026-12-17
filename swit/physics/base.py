"""Base class for forward-modeling physics operators.

Every physics backend (finite-difference, spectral-element, analytical,
eikonal, ...) maps a model-space vector to data defined by an acquisition
geometry. :class:`BasePropagator` fixes that contract: construction is
``Propagator(model_space, acquisition)``, the range derives from the
acquisition (``acquisition.data_space``), evaluation is differentiable and
batched over the source axis, and the no-autograd data path is
``F.simulate(m, shot_idxs=...)``.

Notes
-----
Sensing operators that act purely in the data domain (e.g. ``FiberCable``,
mapping particle velocity to strain or strain rate) are *not* propagators; they
subclass :class:`~swit.operators.base.Operator` directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from swit.core.acquisition import Acquisition
from swit.core.spaces import DataSpace, ModelSpace, VectorSpace
from swit.operators.base import Operator

__all__ = ["BasePropagator"]


class BasePropagator(Operator, ABC):
    """Abstract forward-modeling operator: model space -> acquisition data.

    Parameters
    ----------
    model_space : ModelSpace
        Domain of the propagator (physical model grid and fields).
    acquisition : Acquisition
        Frozen survey description; the range is derived from it
        (``acquisition.data_space`` unless a subclass overrides).
    label : str, optional
        Descriptive name.

    Notes
    -----
    - **Wavelet override.** ``forward(m, wavelet=w)`` uses ``w`` for this
      call instead of ``acquisition.wavelet`` — the hook differentiable
      source estimation uses. The acquisition itself is never mutated.
    - **Shot batching.** ``forward(m, shot_idxs=[...])`` simulates the
      subset of sources; outputs validate against the subset range
      (``batch_dim = 1``, the src axis of ``(comp, src, rec, time)``).
    - **Validated numerics.** Backend kernels are covered by regression
      tests; do not modify them without re-baselining those tests.
    """

    linearity = "nonlinear"
    batch_dim = 1

    # ------------------------------------------------------------------
    # Gradient contract
    # ------------------------------------------------------------------
    # Autograd returns ``dJ/dm_i``, the derivative of the *discrete*
    # objective with respect to each model coefficient. When the physics
    # samples the model on the model's own grid — as a finite-difference
    # backend does — every coefficient carries the same quadrature volume,
    # so that derivative is proportional to the continuous sensitivity
    # kernel ``K(x)`` and nothing further is needed. When the physics
    # samples on a *different* grid (spectral elements: GLL nodes, with
    # non-uniform spacing and quadrature weights), the derivative picks up
    # that geometry: ``dJ/dm_i ~ K(x_i) * vol_i``, and ``vol`` carries the
    # element pattern.
    #
    # The two hooks below let a backend publish the geometry needed to undo
    # that, *without* touching its own autograd: ``forward`` and
    # ``jacobian_adjoint`` stay mathematically exact, so finite-difference
    # and dot-product tests are unaffected.
    # :meth:`swit.problem.problem.Problem.value_and_grad` applies the metric
    # as a distinct step *before* the user's preconditioner, so a
    # user-supplied ``preconditioner=`` cannot silently displace it.

    @property
    def gradient_metric(self) -> torch.Tensor | None:
        """Per-parameter weight turning ``dJ/dm`` into a kernel density.

        ``None`` (the default) means the backend's parameterization already
        has a uniform metric and its gradient needs no conversion — true of
        every grid-collocated backend.

        An overriding backend returns a nonnegative tensor broadcastable to
        ``domain.shape``, normalized to unit mean over its live region so
        that applying it does not rescale the descent direction (and hence
        does not disturb the line-search step-length calibration). Entries
        may be exactly zero where a parameter cannot influence the data at
        all — outside the mesh, or above topography. There the gradient is
        already exactly zero, so the weight only avoids ``0/0``.

        See :meth:`swit.physics.deepsem.base._SEMPropagatorBase.grid_volume`
        for the spectral-element implementation.
        """
        return None

    @property
    def active_mask(self) -> torch.Tensor | None:
        """Boolean map of the parameters the data can constrain.

        ``None`` when every parameter is live (the default). A backend whose
        mesh does not fill the model box — topography, in particular —
        returns a ``domain``-shaped mask that is ``True`` inside the meshed
        region and ``False`` outside, so regularizers, smoothers and masks
        can be kept from bleeding across that boundary.
        """
        return None

    def __init__(
        self,
        model_space: ModelSpace | VectorSpace,
        acquisition: Acquisition,
        *,
        range_space: DataSpace | VectorSpace | None = None,
        label: str | None = None,
    ):
        if not isinstance(acquisition, Acquisition):
            raise TypeError(
                f"acquisition must be an Acquisition, got {type(acquisition).__name__}"
            )
        range_ = acquisition.data_space if range_space is None else range_space
        super().__init__(model_space, range_, label=label)
        self.acquisition = acquisition

    # ------------------------------------------------------------------
    @abstractmethod
    def forward(
        self,
        m: torch.Tensor,
        *,
        shot_idxs: Sequence[int] | slice | None = None,
        wavelet: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Simulate data for model ``m`` (differentiable).

        ``shot_idxs`` and ``wavelet`` are keyword-only: range validation in
        :meth:`Operator.__call__` looks the subset up by keyword, so a
        positional call would simulate correctly and then fail validation.

        Parameters
        ----------
        m : torch.Tensor
            Model vector in the domain space.
        shot_idxs : sequence of int or slice, optional
            Source subset to simulate (default: all sources).
        wavelet : torch.Tensor, optional
            Per-call source-signature override, shape ``(nsrc_sel, nt)``
            or ``(nt,)``; defaults to the acquisition's wavelet.
        **kwargs
            Backend-specific options.

        Returns
        -------
        torch.Tensor
            Simulated data in the (possibly shot-subset) range space.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    def simulate(
        self,
        m: torch.Tensor,
        *,
        shot_idxs: Sequence[int] | slice | None = None,
        nsrc_per_batch: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Forward modeling without an autograd tape.

        Evaluates shot batches under ``torch.no_grad`` and concatenates
        along the source axis — the QC/survey-design path that must never
        pay tape memory. Backends may override with tuned versions.

        Parameters
        ----------
        m : torch.Tensor
            Model vector.
        shot_idxs : sequence of int or slice, optional
            Source subset (default: all).
        nsrc_per_batch : int, optional
            Shots per no-grad batch (default: all requested at once).
        **kwargs
            Forwarded to :meth:`forward` (e.g. ``wavelet=``).

        Returns
        -------
        torch.Tensor
            Detached data tensor.
        """
        idxs = self._normalize_shot_idxs(shot_idxs)
        with torch.no_grad():
            if nsrc_per_batch is None or nsrc_per_batch >= len(idxs):
                out = self(m, shot_idxs=idxs, **kwargs)
                return out.detach()
            chunks = [
                self(m, shot_idxs=idxs[i : i + nsrc_per_batch], **kwargs)
                for i in range(0, len(idxs), nsrc_per_batch)
            ]
            return torch.cat(chunks, dim=self.batch_dim).detach()

    # ------------------------------------------------------------------
    def _normalize_shot_idxs(
        self,
        shot_idxs: Sequence[int] | slice | torch.Tensor | np.ndarray | None,
    ) -> list[int]:
        """Shot selection as a list of global indices (default: all).

        Accepts ``None`` (all shots), a slice, a tensor/ndarray, or any
        integer sequence — the canonical input contract every backend
        shares.
        """
        nsrc = self.acquisition.nsrc
        if shot_idxs is None:
            return list(range(nsrc))
        if isinstance(shot_idxs, slice):
            return list(range(*shot_idxs.indices(nsrc)))
        if isinstance(shot_idxs, torch.Tensor | np.ndarray):
            return [int(i) for i in shot_idxs.tolist()]
        return [int(i) for i in shot_idxs]

    # ------------------------------------------------------------------
    def _resolve_wavelet(
        self,
        wavelet: torch.Tensor | np.ndarray | None,
        shot_idxs: Sequence[int] | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """The source signature for this call, as ``(nsrc_sel, nt)``.

        Uses the per-call override when given, else the acquisition's
        wavelet; converts to the compute device/dtype; slices the shot
        subset. Raises when no wavelet is available.
        """
        src = wavelet if wavelet is not None else self.acquisition.wavelet
        if src is None:
            raise ValueError(
                f"[{self.label}] no wavelet: set one on the acquisition "
                "(acq.replace(wavelet=...)) or pass wavelet= per call"
            )
        if isinstance(src, np.ndarray) and not src.flags.writeable:
            src = src.copy()  # silence torch's non-writable-array warning
        w = torch.as_tensor(src, device=device, dtype=dtype)
        nsrc = self.acquisition.nsrc
        nt = self.acquisition.nt
        if w.ndim == 1:
            if w.shape[0] != nt:
                raise ValueError(
                    f"[{self.label}] wavelet length {w.shape[0]} != nt {nt}"
                )
            n_sel = nsrc if shot_idxs is None else len(shot_idxs)
            return w.unsqueeze(0).expand(n_sel, nt)
        if w.ndim != 2:
            raise ValueError(
                f"[{self.label}] wavelet must be 1-D or 2-D, got {tuple(w.shape)}"
            )
        if w.shape[1] != nt:
            raise ValueError(f"[{self.label}] wavelet length {w.shape[1]} != nt {nt}")
        if w.shape[0] == nsrc:
            if shot_idxs is not None:
                idx = torch.as_tensor(list(shot_idxs), device=w.device)
                w = w.index_select(0, idx)
            return w
        if shot_idxs is not None and w.shape[0] == len(shot_idxs):
            return w  # caller already sliced (e.g. source estimation)
        raise ValueError(
            f"[{self.label}] wavelet shape {tuple(w.shape)} matches neither "
            f"(nsrc={nsrc}, nt) nor the requested shot subset"
        )
