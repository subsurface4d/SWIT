"""Factory: validated :class:`~swit.workflow.schema.Config` -> live objects.

Builds exactly what a notebook user would build by hand — a propagator, a
parameterization map, and a :class:`~swit.problem.problem.Problem` — from
the config sections and the loaded input arrays. Heavy modules (physics,
models) import lazily on first use.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from typing import Any

import torch

from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace, VectorSpace
from swit.io.base import read
from swit.problem import misfits, preconditioners, priors, regularizers
from swit.problem.preprocessors import TraceNormalizer, TraceWeighter
from swit.problem.problem import Problem
from swit.workflow.schema import DEEPWAVE_PROPAGATORS, Config

__all__ = [
    "build_parameterizer",
    "build_problem",
    "build_propagator",
    "load_acquisition",
    "load_model",
    "physical_model",
]

_PROPAGATORS: dict[str, tuple[str, str]] = {
    "scalar": ("swit.physics.deepwave.scalar", "ScalarPropagator"),
    "acoustic": ("swit.physics.deepwave.acoustic", "AcousticPropagator"),
    "elastic": ("swit.physics.deepwave.elastic", "ElasticPropagator"),
    "scalar_born": ("swit.physics.deepwave.born", "ScalarBornPropagator"),
    "eikonal": ("swit.physics.eikonal.propagator", "EikonalPropagator"),
    "analytical": ("swit.physics.analytical.elastic", "AnalyticalPropagator"),
}

_PARAMETERIZERS: dict[str, str] = {
    "vp": "VpMap",
    "vprho": "VpRhoMap",
    "vpvsrho": "VpVsRhoMap",
    "vpip": "VpIpMap",
    "vpvsip": "VpVsIpMap",
    "ipisrho": "IpIsRhoMap",
    "vpratioip": "VpRatioIpMap",
}


def _construct(key: str, name: str, component: Any, args: tuple, options: dict) -> Any:
    """``component(*args, **options)`` with a config-aware error message."""
    try:
        return component(*args, **options)
    except TypeError as exc:
        try:
            params = [
                p.name
                for p in inspect.signature(component).parameters.values()
                if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
            ][len(args) :]
        except (TypeError, ValueError):
            params = []
        hint = f" (valid parameters: {params})" if params else ""
        raise ValueError(f"{key}: cannot build {name!r}: {exc}{hint}") from exc


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def load_model(path: str | Path | None, name: str) -> tuple[VectorSpace, torch.Tensor]:
    """Read a ``(space, tensor)`` model/data file, failing with the input name."""
    if not path:
        raise ValueError(f"inputs.{name} is required for this task")
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"inputs.{name}: file not found: {p}")
    return read(p)


def load_acquisition(cfg: Config) -> Acquisition:
    """The prepared survey file (``inputs.survey``)."""
    if not cfg.inputs.survey:
        raise ValueError("inputs.survey is required")
    if not Path(cfg.inputs.survey).is_file():
        raise FileNotFoundError(f"inputs.survey: file not found: {cfg.inputs.survey}")
    from swit.io.hdf5 import read_acquisition

    return read_acquisition(cfg.inputs.survey)


def _physics_grid(cfg: Config) -> ModelSpace | None:
    if not cfg.inputs.space_phy:
        return None
    from swit.io.hdf5 import read_space

    return read_space(cfg.inputs.space_phy)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# parameterization: M
# ---------------------------------------------------------------------------
def build_parameterizer(cfg: Config, space: VectorSpace) -> tuple[Any, VectorSpace]:
    """``(map, physical_space)`` from ``problem.parameterizer`` + ``inputs.space_phy``.

    Chain order: log-undo (optimization grid) -> grid interpolation ->
    constitutive map (physics grid). ``m_int``, bounds, and masks live in
    the map's domain; the propagator runs on its range. Returns
    ``(None, space)`` when nothing is configured.
    """
    sec = cfg.problem.parameterizer
    phy = _physics_grid(cfg)
    if not sec.type and phy is None:
        return None, space
    if not isinstance(space, ModelSpace):
        raise ValueError(
            "problem.parameterizer / inputs.space_phy need a ModelSpace model file"
        )

    if not sec.type:  # grid transfer only
        from swit.models.grid import GridMap

        rng = ModelSpace(phy.n, phy.d, phy.o, fields=space.fields)
        return GridMap(space, rng), rng

    cls = getattr(
        importlib.import_module("swit.models.constitutive"), _PARAMETERIZERS[sec.type]
    )

    def canon(fields: Any) -> tuple[str, ...]:
        return tuple(
            "ro" if str(f).lower() in ("ro", "rho") else str(f).lower() for f in fields
        )

    dom_fields, rng_fields = canon(cls._domain_fields), canon(cls._range_fields)
    if canon(space.fields) not in (dom_fields, rng_fields):
        raise ValueError(
            f"problem.parameterizer: {sec.type!r} expects model fields {dom_fields} "
            f"(domain) or {rng_fields} (range), got {tuple(space.fields)}"
        )
    dom = ModelSpace(space.n, space.d, space.o, fields=dom_fields)
    mid = dom if phy is None else ModelSpace(phy.n, phy.d, phy.o, fields=dom_fields)
    rng = ModelSpace(mid.n, mid.d, mid.o, fields=rng_fields)

    chain: list[Any] = []
    if sec.use_log:
        from swit.operators.transform import Log

        chain.append(Log(dom).inverse())
    if phy is not None:
        from swit.models.grid import GridMap

        chain.append(GridMap(dom, mid))
    chain.append(cls(mid, rng))
    return (chain if len(chain) > 1 else chain[0]), rng


def physical_model(cfg: Config, space: VectorSpace, m: torch.Tensor) -> torch.Tensor:
    """Apply the parameterizer (if any): domain model -> physical model."""
    pmap, _ = build_parameterizer(cfg, space)
    if pmap is None:
        return m
    with torch.no_grad():
        for op in pmap if isinstance(pmap, list) else [pmap]:
            m = op(m)
    return m


# ---------------------------------------------------------------------------
# propagator: A
# ---------------------------------------------------------------------------
def build_propagator(cfg: Config, space: VectorSpace, acq: Acquisition) -> Any:
    """The configured propagator on the *physical* model space.

    ``physics.options`` passes through to the constructor. ``nsrc_per_rank``
    is consumed by the deepwave backends; for the others it is stripped
    here and applied as ``simulate``/gradient batching by the runner.
    """
    _, space = build_parameterizer(cfg, space)
    options = dict(cfg.physics.options)
    if cfg.physics.propagator not in DEEPWAVE_PROPAGATORS:
        options.pop("nsrc_per_rank", None)
    module, cls_name = _PROPAGATORS[cfg.physics.propagator]
    cls = getattr(importlib.import_module(module), cls_name)
    return _construct(
        "physics.options", cfg.physics.propagator, cls, (space, acq), options
    )


def batch_size(cfg: Config) -> int | None:
    """``physics.options.nsrc_per_rank`` (schema-validated) as the batch size."""
    return cfg.physics.options.get("nsrc_per_rank")


# ---------------------------------------------------------------------------
# problem: L, W, P, M, R
# ---------------------------------------------------------------------------
def build_problem(
    cfg: Config,
    F: Any,
    d_obs: torch.Tensor,
    m0: torch.Tensor | None,
    *,
    space: VectorSpace,
    d_mask: torch.Tensor | None = None,
    m_mask: torch.Tensor | None = None,
) -> Problem:
    """Assemble ``phi(m) = L< W d, W A P M m > + w R(M m)``.

    Parameters
    ----------
    cfg : Config
    F : BasePropagator
        Runs on the physical space (the parameterizer's range).
    d_obs : torch.Tensor
        Observed data (resident).
    m0 : torch.Tensor or None
        Starting model in the optimization space.
    space : VectorSpace
        Optimization (model-file) space — the parameterizer's domain.
    d_mask, m_mask : torch.Tensor, optional
        Loaded masks; used only when the corresponding ``use_mask`` is on.
    """
    pcfg = cfg.problem
    misfit = _construct(
        "problem.misfit_options",
        pcfg.misfit_fn,
        misfits.get(pcfg.misfit_fn),
        (),
        pcfg.misfit_options,
    )

    pmap, rng = build_parameterizer(cfg, space)
    if pmap is not None:
        rng.check_space(F.domain)

    # R — on the physical model (the parameterizer's range)
    regularizer = None
    rcfg = pcfg.regularizer
    if rcfg.type == "tikhonov":
        regularizer = regularizers.Tikhonov(rng, order=rcfg.order)
    elif rcfg.type == "tv":
        regularizer = regularizers.TotalVariation(rng)

    # P
    preconditioner = None
    ccfg = pcfg.preconditioner
    if ccfg.smoother is not None:
        preconditioner = preconditioners.smoothing(space, sigma=ccfg.smoother)
    if ccfg.use_mask:
        if m_mask is None:
            raise ValueError("problem.preconditioner.use_mask needs inputs.m_mask")
        keep = preconditioners.mask(space, m_mask)
        preconditioner = keep if preconditioner is None else keep @ preconditioner

    # W
    preprocessor: list[Any] = []
    rec_mask = None
    wcfg = pcfg.preprocessor
    if wcfg.use_mask:
        if d_mask is None:
            raise ValueError("problem.preprocessor.use_mask needs inputs.d_mask")
        if d_mask.ndim == 2:  # per-trace live mask (nsrc, nrec)
            rec_mask = d_mask
        else:  # time window / weights on both misfit sides
            preprocessor.append(TraceWeighter(F.range, d_mask, label="d_mask"))
    if wcfg.normalize:
        preprocessor.append(TraceNormalizer(F.range, method=wcfg.normalize_method))

    prior = None
    if pcfg.prior.type:
        prior = _construct(
            "problem.prior.options",
            pcfg.prior.type,
            priors.get(pcfg.prior.type),
            (space,),
            pcfg.prior.options,
        )

    return Problem(
        F,
        d_obs,
        m0,
        misfit_fn=misfit,
        regularizer=regularizer,
        reg_weight=rcfg.reg_weight,
        map=pmap,
        preprocessor=preprocessor or None,
        preconditioner=preconditioner,
        prior=prior,
        sigma=pcfg.sigma,
        rec_mask=rec_mask,
        nsrc_per_batch=batch_size(cfg),
        label=cfg.project,
    )
