r"""Surface-wave dispersion operator for a 1-D layered earth model.

The operator shell: argument validation, the domain and range
:class:`~swit.core.spaces.VectorSpace`\ s, reference buffers, option parsing,
``torch.compile`` wiring and the gradient-field mask.  The physics lives in
:mod:`~swit.physics.dispersion.kernels` and
:mod:`~swit.physics.dispersion.functional`, which import nothing from ``swit``
and are therefore testable and reusable on their own.

One class covers both wave types and all three observables.  Rayleigh and Love
differ only in which dispersion function is called — a 4x4 compound recursion
versus a 2x2 one — and that difference is a dictionary lookup in
:mod:`~swit.physics.dispersion.functional`, not a parallel class hierarchy.

Design deviation (documented)
-----------------------------
:class:`DispersionPropagator` subclasses :class:`~swit.operators.base.Operator`
directly, **not** :class:`~swit.physics.base.BasePropagator`.  The propagator
contract is ``Propagator(model_space, acquisition)`` with the range derived from
the acquisition — but dispersion has no acquisition: its domain is a fixed layer
stack ``(3, nlayer)`` and its range a dispersion-curve table
``(nmode, nperiod)``; there are no sources, receivers, wavelet or time axis, and
non-waveform physics ranges live in plain ``VectorSpace``\ s.  The constructor is
therefore ``(thickness, periods, wave, velocity_type, modes, options)``.

References
----------
Dunkin, J. W. (1965). Computation of modal solutions in layered elastic media
at high frequencies. BSSA, 55(2), 335-358.
Herrmann, R. B. (2013). Computer Programs in Seismology: an evolving tool for
instruction and research. Seismological Research Letters, 84(6), 1081-1088.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch

from swit.core import runtime
from swit.core.spaces import Axis, VectorSpace
from swit.operators.base import Operator
from swit.physics.dispersion import functional as _F

__all__ = ["COMPILE_MODES", "VELOCITY_TYPES", "DispersionPropagator"]

#: ``torch.compile`` modes accepted by the ``compile_secular`` option.
COMPILE_MODES: tuple[str, ...] = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)

#: Observables this backend can return (alias of ``functional.QUANTITIES``).
VELOCITY_TYPES: tuple[str, ...] = _F.QUANTITIES

#: Model-row convention for the ``(3, nlayer)`` domain vector.
_FIELDS: tuple[str, ...] = ("vp", "vs", "rho")


def _parse_compile_mode(mode: bool | str | int | None, cls: str) -> str | None:
    """Normalise ``compile_secular`` to a mode string or ``None``."""
    if isinstance(mode, str):
        if mode in COMPILE_MODES:
            return mode
    elif isinstance(mode, (bool, int, np.bool_, np.integer)) or mode is None:
        return "default" if bool(mode) else None
    raise ValueError(
        f"[{cls}] compile_secular must be a bool or one of {COMPILE_MODES}, "
        f"got {mode!r}"
    )


def _validated_axis(values, name: str, cls: str, *, ascending: bool) -> np.ndarray:
    """Coerce a 1-D positive axis, with the offending quantity named."""
    arr = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(
            f"[{cls}] {name} must be a 1D array of at least one entry, got "
            f"shape {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"[{cls}] {name} must contain only finite values")
    if ascending:
        if np.any(arr <= 0.0):
            raise ValueError(f"[{cls}] {name} must be finite and positive")
        if arr.size > 1 and not np.all(np.diff(arr) > 0.0):
            raise ValueError(
                f"[{cls}] {name} must be sorted in strictly ascending order"
            )
    else:
        if arr.size > 1 and np.any(arr[:-1] <= 0.0):
            raise ValueError(
                f"[{cls}] layer {name}es must be positive (the last entry is the "
                "half-space and may be zero)"
            )
        if arr[-1] < 0.0:
            raise ValueError(f"[{cls}] half-space {name} must be non-negative")
    return arr


class DispersionPropagator(Operator):
    r"""Dispersion curves for a 1-D layered earth model.

    Maps a ``(3, nlayer)`` layer stack with rows ``[vp, vs, rho]`` in SI units
    to a ``(nmode, nperiod)`` table of phase velocities, group velocities or
    Rayleigh ellipticities.  Pure PyTorch: the forward solve is a vectorised
    bracket-and-bisect over a dense phase-velocity grid, and gradients come from
    the implicit function theorem rather than a finite-difference Jacobian, so
    they are analytic, exact with respect to *all* of ``vp``, ``vs``, ``rho``
    (and layer thickness), and cost one extra kernel evaluation instead of
    ``2 * nlayer * len(grad_fields)`` forward solves.

    Parameters
    ----------
    thickness : array_like
        Layer thicknesses of shape ``(nlayer,)`` in meters.  The last entry is
        the underlying half-space; its value is ignored and may be zero.
    periods : array_like
        Periods of shape ``(nperiod,)`` in seconds, strictly ascending.
    wave : str, optional
        ``'rayleigh'`` or ``'love'``.  Default ``'rayleigh'``.
    velocity_type : str, optional
        ``'phase'``, ``'group'`` or ``'ellipticity'``.  Default ``'phase'``.
        ``'ellipticity'`` is Rayleigh-only.
    modes : tuple of int, optional
        Mode indices to compute, 0 = fundamental.  Default ``(0,)``.
    options : dict, optional
        Solver and gradient options:

        - ``dc`` : float, phase-velocity increment of the bracketing scan in
          m/s, honoured at the fast end of the search interval.  Default 5.0
          (disba's 0.005 km/s).  Modes closer together than ``dc`` may be
          merged; halve it when higher modes crowd.
        - ``nc_max`` : int, hard cap on the scan length.  Default 8192.
        - ``refine_iters`` : int, bisection steps.  Default 24; the Newton
          polish inside the implicit layer finishes at machine precision.
        - ``fill_value`` : float, written where a mode does not exist.
          Default 0.0.
        - ``grad_fields`` : tuple of str, model rows that carry gradient, a
          subset of ``('vp', 'vs', 'rho')``.  Default all three — unlike the
          finite-difference operator this supersedes, extra fields are free.
        - ``compile_secular`` : bool or str, ``torch.compile`` the dispersion
          kernel.  ``True`` means ``'default'``; see :data:`COMPILE_MODES`.
        - ``compile_fullgraph`` : bool, default ``True``, so a graph break in
          the kernel is an error rather than a silent loss of the speedup.
        - ``compile_dynamic`` : bool or None, default ``False``.
    label : str, optional
        Descriptive label.

    Raises
    ------
    ValueError
        If any constructor argument is invalid, or if the requested stack
        supports no guided modes.

    Notes
    -----
    Higher modes do not exist at every period.  Missing entries are filled with
    ``fill_value`` (0.0 by default) and carry zero gradient, which keeps them
    inert in an L2 misfit *provided the matching observed entries are also
    masked* — see :attr:`valid` for the mask of the last forward call.

    The operator is single-model by construction, because its domain is a
    ``(3, nlayer)`` ``VectorSpace``.  For ensembles use :meth:`batched`, or the
    functional API in :mod:`~swit.physics.dispersion.functional`, which
    broadcasts over arbitrary leading dimensions.

    Water layers (``vs = 0``) are not supported; see the module notes in
    :mod:`~swit.physics.dispersion.functional`.

    Examples
    --------
    >>> import torch
    >>> from swit.physics import DispersionPropagator
    >>> F = DispersionPropagator([500.0, 1000.0, 0.0], [1.0, 2.0, 4.0])
    >>> m = torch.tensor([[1800.0, 3000.0, 5000.0],
    ...                   [1000.0, 1700.0, 2900.0],
    ...                   [1900.0, 2200.0, 2600.0]], requires_grad=True)
    >>> c = F(m)                      # (1, 3) phase velocities in m/s
    >>> c.sum().backward()            # exact implicit gradients in m.grad
    """

    linearity = "nonlinear"

    def __init__(
        self,
        thickness,
        periods,
        wave: str = "rayleigh",
        velocity_type: str = "phase",
        modes: tuple[int, ...] = (0,),
        options: dict | None = None,
        label: str | None = None,
    ):
        cls = type(self).__name__
        thickness_np = _validated_axis(thickness, "thickness", cls, ascending=False)
        periods_np = _validated_axis(periods, "periods", cls, ascending=True)

        self.wave = str(wave).lower()
        if self.wave not in _F.WAVES:
            raise ValueError(
                f"[{cls}] invalid wave {wave!r}, must be one of {_F.WAVES}"
            )

        self.velocity_type = str(velocity_type).lower()
        if self.velocity_type not in VELOCITY_TYPES:
            raise ValueError(
                f"[{cls}] invalid velocity_type {velocity_type!r}, must be one "
                f"of {VELOCITY_TYPES}"
            )
        if self.velocity_type == "ellipticity" and self.wave != "rayleigh":
            raise ValueError(
                f"[{cls}] ellipticity is defined for Rayleigh waves only; Love "
                "waves are purely transverse"
            )

        self.modes = tuple(int(k) for k in modes)
        if len(self.modes) < 1:
            raise ValueError(f"[{cls}] modes must contain at least one mode index")
        if any(k < 0 for k in self.modes):
            raise ValueError(
                f"[{cls}] mode indices must be non-negative, got {self.modes}"
            )

        opts = dict(options or {})
        self.dc = float(opts.pop("dc", 5.0))
        self.nc_max = int(opts.pop("nc_max", 8192))
        self.refine_iters = int(opts.pop("refine_iters", 24))
        self.fill_value = float(opts.pop("fill_value", 0.0))
        self.grad_fields = tuple(opts.pop("grad_fields", _FIELDS))
        #: ``torch.compile`` mode for the dispersion kernel, or ``None``.
        self.compile_secular = _parse_compile_mode(
            opts.pop("compile_secular", False), cls
        )
        self.compile_fullgraph = bool(opts.pop("compile_fullgraph", True))
        self.compile_dynamic = opts.pop("compile_dynamic", False)
        if opts:
            runtime.logger.warning(
                "[%s] ignoring unknown options: %s", cls, sorted(opts)
            )

        for name, value, bound, ok in (
            ("dc", self.dc, "positive", self.dc > 0.0),
            ("nc_max", self.nc_max, "at least 8", self.nc_max >= 8),
            ("refine_iters", self.refine_iters, "at least 1", self.refine_iters >= 1),
        ):
            if not ok:
                raise ValueError(
                    f"[{cls}] option {name!r} must be {bound}, got {value}"
                )
        bad = [f for f in self.grad_fields if f not in _FIELDS]
        if bad:
            raise ValueError(
                f"[{cls}] invalid grad_fields {bad}, must be a subset of {_FIELDS}"
            )

        nlayer, nperiod = thickness_np.size, periods_np.size
        domain = VectorSpace(
            axes=[Axis("field", 3), Axis("layer", nlayer)],
            label="LayeredModel (vp, vs, rho) [SI]",
        )
        range_space = VectorSpace(
            axes=[Axis("mode", len(self.modes)), Axis("period", nperiod)],
            label=(
                f"DispersionCurves ({len(self.modes)} mode, {nperiod} period, "
                f"{self.wave} {self.velocity_type})"
            ),
        )
        super().__init__(domain, range_space, label=label or "Dispersion Propagator")

        dt_, dev = runtime.get_dtype(), runtime.get_device()
        self.register_buffer(
            "thickness", torch.as_tensor(thickness_np, dtype=dt_, device=dev)
        )
        self.register_buffer(
            "periods", torch.as_tensor(periods_np, dtype=dt_, device=dev)
        )

        self._compiled_secular = None
        self._missing_warned = False
        #: Boolean ``(nmode, nperiod)`` mask of the last forward call.
        self.valid: torch.Tensor | None = None

        runtime.logger.info(
            "Initialized %s | wave: %s | type: %s | modes: %s | nlayer: %d | "
            "nperiod: %d | dc: %g m/s | compile: %s",
            self.label,
            self.wave,
            self.velocity_type,
            self.modes,
            nlayer,
            nperiod,
            self.dc,
            self.compile_secular or "off",
        )

    # ------------------------------------------------------------------
    # compilation
    # ------------------------------------------------------------------
    def _secular_callable(self):
        """The dispersion kernel, compiled once and memoised.

        The compiled unit is deliberately the *kernel*, not the solve: the
        kernel has static shapes and is called once per scan and once per
        bisection step, so one artefact serves every call, while compiling the
        solve would specialise on the scan length and the bisection count.
        """
        if self.compile_secular is None:
            return None
        if self._compiled_secular is None:
            self._compiled_secular = torch.compile(
                _F._SECULAR[self.wave],
                mode=self.compile_secular,
                fullgraph=self.compile_fullgraph,
                dynamic=self.compile_dynamic,
            )
        return self._compiled_secular

    def warmup(self, m: torch.Tensor, *, backward: bool | None = None) -> None:
        """Trigger compilation outside a timed loop.

        A no-op when ``compile_secular`` is off.  Never writes to ``m.grad``.

        Parameters
        ----------
        m : torch.Tensor
            Representative model, shape ``(3, nlayer)``.
        backward : bool, optional
            Also warm the backward graph.  Defaults to ``m.requires_grad``.
        """
        if self.compile_secular is None:
            return
        with torch.no_grad():
            self.forward(m.detach())
        if backward if backward is not None else m.requires_grad:
            mg = m.detach().clone().requires_grad_(True)
            out = self.forward(mg)
            torch.autograd.grad((out * out).sum(), mg, allow_unused=True)

    # ------------------------------------------------------------------
    # evaluation
    # ------------------------------------------------------------------
    def _evaluate(
        self, m: torch.Tensor, thickness: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shared body of :meth:`forward` and :meth:`batched`."""
        if set(self.grad_fields) != set(_FIELDS):
            m = torch.stack(
                [
                    m[..., row, :]
                    if name in self.grad_fields
                    else m[..., row, :].detach()
                    for row, name in enumerate(_FIELDS)
                ],
                dim=-2,
            )
        th = self.thickness if thickness is None else thickness
        return _F.dispersion(
            th.to(device=m.device, dtype=m.dtype),
            m[..., 0, :],
            m[..., 1, :],
            m[..., 2, :],
            self.periods.to(device=m.device, dtype=m.dtype),
            quantity=self.velocity_type,
            wave=self.wave,
            modes=self.modes,
            dc=self.dc,
            nc_max=self.nc_max,
            refine_iters=self.refine_iters,
            fill_value=self.fill_value,
            secular=self._secular_callable(),
        )

    def forward(
        self,
        m: torch.Tensor,
        *,
        thickness: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute dispersion curves for the layered model ``m``.

        Parameters
        ----------
        m : torch.Tensor
            Model of shape ``(3, nlayer)`` with rows ``[vp, vs, rho]`` in SI
            units (m/s, m/s, kg/m^3).
        thickness : torch.Tensor, optional
            Override the layer thicknesses for this call.  Differentiable, so
            layer boundaries can be inverted for alongside the velocities.
        **kwargs
            Ignored; accepted for interface compatibility.

        Returns
        -------
        torch.Tensor
            Shape ``(nmode, nperiod)``, m/s for velocities and dimensionless for
            ellipticity.  Entries where the mode does not exist hold
            ``fill_value`` and carry zero gradient; :attr:`valid` records where.
        """
        value, valid = self._evaluate(m, thickness)
        self.valid = valid.detach()
        # `.all()` forces a device synchronisation, so it is paid on the first
        # call only rather than on every iteration of an inversion loop.  Which
        # modes exist is a property of the layer geometry, which does not change
        # across calls; `self.valid` is refreshed every call regardless, so a
        # caller that needs per-call detail reads that instead.
        if not self._missing_warned and runtime.logger.isEnabledFor(logging.WARNING):
            self._missing_warned = True
            if valid.numel() and not bool(valid.all()):
                runtime.logger.warning(
                    "[%s] %d/%d samples missing (mode absent at that period); "
                    "filled with %g. Mask these bands in the observed data.",
                    self.label,
                    int((~valid).sum()),
                    valid.numel(),
                    self.fill_value,
                )
        return value

    def batched(
        self, m: torch.Tensor, *, thickness: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate an ensemble of models in one vectorised solve.

        Bypasses the ``(3, nlayer)`` space validation of
        :meth:`~swit.operators.base.Operator.__call__`, which is single-model by
        construction.  All models share the period axis and the mode list, so
        the whole ensemble is one grid scan and one set of bisections.

        Parameters
        ----------
        m : torch.Tensor
            Shape ``(*B, 3, nlayer)``.
        thickness : torch.Tensor, optional
            Shape ``(*B, nlayer)`` or ``(nlayer,)``.

        Returns
        -------
        tuple of torch.Tensor
            ``(value, valid)``, both ``(*B, nmode, nperiod)``.
        """
        if m.dim() < 3:
            raise ValueError(
                f"[{self.label}] batched() expects at least one leading batch "
                f"axis, got shape {tuple(m.shape)}; use the operator call for a "
                "single model"
            )
        return self._evaluate(m, thickness)

    def extra_repr(self) -> str:
        return (
            f"wave={self.wave}, velocity_type={self.velocity_type}, "
            f"modes={self.modes}, nlayer={self.thickness.numel()}, "
            f"nperiod={self.periods.numel()}"
        )
