"""Configuration schema: the YAML file as a validated pydantic tree.

The layout mirrors the objective the workflow solves::

    phi(m) = L< W d , W A P M m >  +  w R(M m)

with one ``problem`` sub-block per letter (misfit ``L``, preprocessor ``W``,
propagator ``A``, preconditioner ``P``, parameterizer ``M``, regularizer
``R``), a flat ``inputs`` block of prepared ``.h5`` files, the optimizer
knobs, and an optional ``multiscale`` stage list. The *task* is not part of
the file — it is the ``--task`` argument of ``swit run``.

Unknown keys are hard errors (with a did-you-mean hint); relative paths
resolve against the config file's directory.
"""

from __future__ import annotations

import copy
import difflib
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

__all__ = [
    "Config",
    "InferenceSection",
    "InputsSection",
    "MonitorSection",
    "OptimizerSection",
    "PhysicsSection",
    "ProblemSection",
    "StageSection",
    "apply_overrides",
    "load_config",
    "stage_config",
    "validate_config",
]

PROPAGATORS = ("scalar", "acoustic", "elastic", "scalar_born", "eikonal", "analytical")
DEEPWAVE_PROPAGATORS = ("scalar", "acoustic", "elastic", "scalar_born")
OPTIMIZERS = ("sd", "nlcg", "lbfgs", "plbfgs", "trn", "ptrn", "aa", "paa", "aap", "paap")
MISFITS = ("l2", "l1", "gc", "cc", "w2", "envelope", "phase", "dd")
PARAMETERIZERS = ("vp", "vprho", "vpip", "vpvsrho", "vpvsip", "ipisrho", "vpratioip")
REGULARIZERS = ("tikhonov", "tv")
PRIORS = ("gaussian", "uniform", "laplace", "lognormal")
INFERENCE_STRATEGIES = ("nuts", "hmc", "rwmh", "svi", "svgd")
MONITOR_METHODS = ("parallel", "sequential", "double_difference")
TASKS = ("forward", "inversion", "monitor", "uncertainty")


def _lower_in(value: str | None, allowed: tuple[str, ...], what: str) -> str | None:
    """Case-insensitive name check: ``"LBFGS"`` -> ``"lbfgs"``; ``None`` passes."""
    if value is None:
        return None
    v = str(value).lower()
    if v not in allowed:
        raise ValueError(f"unknown {what} {value!r}; options: {list(allowed)}")
    return v


def _name(allowed: tuple[str, ...], what: str) -> Any:
    return AfterValidator(partial(_lower_in, allowed=allowed, what=what))


PropagatorName = Annotated[str, _name(PROPAGATORS, "propagator")]
OptimizerName = Annotated[str, _name(OPTIMIZERS, "optimizer method")]
MisfitName = Annotated[str, _name(MISFITS, "misfit")]
MonitorMethod = Annotated[str, _name(MONITOR_METHODS, "monitor method")]
InferenceName = Annotated[str, _name(INFERENCE_STRATEGIES, "inference strategy")]
ParameterizerName = Annotated[str | None, _name(PARAMETERIZERS, "parameterizer")]
RegularizerName = Annotated[str | None, _name(REGULARIZERS, "regularizer")]
PriorName = Annotated[str | None, _name(PRIORS, "prior")]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------
class InputsSection(_Section):
    """Prepared input files (all ``.h5`` written by ``swit.io``)."""

    survey: str | None = None
    m_syn: str | None = None
    m_int: str | None = None
    d_obs: str | None = None
    space_phy: str | None = None
    m_mask: str | None = None
    m_lb: str | None = None
    m_ub: str | None = None
    d_mask: str | None = None
    w_mask: str | None = None


class PhysicsSection(_Section):
    propagator: PropagatorName = "scalar"
    output_path: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("options")
    @classmethod
    def _batch(cls, v: dict[str, Any]) -> dict[str, Any]:
        npr = v.get("nsrc_per_rank")
        if npr is not None and (
            not isinstance(npr, int) or isinstance(npr, bool) or npr <= 0
        ):
            raise ValueError(f"nsrc_per_rank must be a positive int, got {npr!r}")
        return v


class OptimizerSection(_Section):
    method: OptimizerName = "lbfgs"
    niter_max: int = Field(default=10, ge=0)
    grad_scale: float = Field(default=20.0, gt=0.0)
    conv: float = Field(default=1.0e-4, ge=0.0)
    lbfgs_memory: int = Field(default=5, gt=0)
    nls_max: int = Field(default=6, gt=0)
    bound: bool = False
    debug: bool = False
    log_file: str = "FWI.log"


class WaveletSection(_Section):
    update: bool = False
    use_mask: bool = False
    stack_all: bool = False
    stack_percent: float = Field(default=0.8, gt=0.0, le=1.0)
    taper_percent: float = Field(default=0.0, ge=0.0, lt=0.5)


class ParameterizerSection(_Section):
    type: ParameterizerName = None
    use_log: bool = False


class PreconditionerSection(_Section):
    use_mask: bool = False
    smoother: list[float] | None = None

    @field_validator("smoother")
    @classmethod
    def _smoother(cls, v: list[float] | None) -> list[float] | None:
        if v is None:
            return None
        if len(v) not in (2, 3) or any(s <= 0 for s in v):
            raise ValueError(
                "smoother must be [sigma_z, sigma_x] or "
                "[sigma_z, sigma_y, sigma_x], all > 0"
            )
        return [float(s) for s in v]


class PreprocessorSection(_Section):
    use_mask: bool = False
    normalize: bool = False
    normalize_method: Literal["max", "abs", "rms"] = "max"
    mute_percentile: float | None = Field(default=None, gt=0.0, lt=1.0)


class RegularizerSection(_Section):
    type: RegularizerName = None
    reg_weight: float = Field(default=0.0, ge=0.0)
    order: Literal[0, 1, 2] = 1


class PriorSection(_Section):
    type: PriorName = None
    options: dict[str, Any] = Field(default_factory=dict)


class ProblemSection(_Section):
    misfit_fn: MisfitName = "l2"
    misfit_options: dict[str, Any] = Field(default_factory=dict)
    wavelet: WaveletSection = Field(default_factory=WaveletSection)
    parameterizer: ParameterizerSection = Field(default_factory=ParameterizerSection)
    preconditioner: PreconditionerSection = Field(default_factory=PreconditionerSection)
    preprocessor: PreprocessorSection = Field(default_factory=PreprocessorSection)
    regularizer: RegularizerSection = Field(default_factory=RegularizerSection)
    prior: PriorSection = Field(default_factory=PriorSection)
    sigma: float = Field(default=1.0, gt=0.0)


class StageSection(_Section):
    """One multiscale stage: a tag, input-file swaps, dot-path overrides."""

    tag: str
    inputs: dict[str, str] = Field(default_factory=dict)
    overrides: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tag")
    @classmethod
    def _tag(cls, v: str) -> str:
        # tags are plain names (e.g. "2_6Hz"); the "_" file-name separator
        # is inserted by the Runner
        return v.lstrip("_")

    @field_validator("inputs")
    @classmethod
    def _inputs(cls, v: dict[str, str]) -> dict[str, str]:
        bad = sorted(set(v) - set(InputsSection.model_fields))
        if bad:
            raise ValueError(
                f"unknown input keys {bad}; valid: {list(InputsSection.model_fields)}"
            )
        return v


class MonitorSection(_Section):
    method: MonitorMethod = "sequential"
    d_mon: str | None = None
    m_base: str | None = None


class InferenceSection(_Section):
    strategy: InferenceName = "nuts"
    num_samples: int = Field(default=100, gt=0)
    warmup_steps: int = Field(default=50, ge=0)
    num_chains: int = Field(default=1, gt=0)
    options: dict[str, Any] = Field(default_factory=dict)


class Config(_Section):
    """Root configuration — one job."""

    project: str = "project"
    output: str = "outputs"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "WARNING"
    device: str | None = None
    dtype: Literal["float32", "float64"] = "float32"
    seed: int | None = None

    inputs: InputsSection = Field(default_factory=InputsSection)
    physics: PhysicsSection = Field(default_factory=PhysicsSection)
    optimizer: OptimizerSection = Field(default_factory=OptimizerSection)
    problem: ProblemSection = Field(default_factory=ProblemSection)
    multiscale: list[StageSection] = Field(default_factory=list)
    monitor: MonitorSection = Field(default_factory=MonitorSection)
    inference: InferenceSection = Field(default_factory=InferenceSection)

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper(cls, v: Any) -> Any:
        return v.upper() if isinstance(v, str) else v

    @field_validator("multiscale")
    @classmethod
    def _unique_tags(cls, v: list[StageSection]) -> list[StageSection]:
        tags = [s.tag for s in v]
        if len(tags) != len(set(tags)):
            raise ValueError("multiscale stage tags must be unique")
        return v


# ---------------------------------------------------------------------------
# loading / validation
# ---------------------------------------------------------------------------
def _fields_at(loc: tuple[Any, ...]) -> list[str]:
    """Field names of the section a pydantic error location points into."""
    model: type[BaseModel] | None = Config
    for part in loc[:-1]:
        if model is None or not isinstance(part, str) or part not in model.model_fields:
            return []
        ann = model.model_fields[part].annotation
        model = ann if isinstance(ann, type) and issubclass(ann, BaseModel) else None
    return list(model.model_fields) if model is not None else []


def _format_error(exc: ValidationError, source: str) -> str:
    lines = [f"invalid configuration ({source}):"]
    for err in exc.errors():
        loc = err["loc"]
        path = ".".join(str(p) for p in loc) or "<root>"
        msg = err["msg"]
        if err["type"] == "extra_forbidden":
            hint = difflib.get_close_matches(str(loc[-1]), _fields_at(loc), n=1)
            msg = "unknown key" + (f" — did you mean {hint[0]!r}?" if hint else "")
        lines.append(f"  {path}: {msg}")
    return "\n".join(lines)


def validate_config(data: dict[str, Any], *, source: str = "config") -> Config:
    """Validate a raw mapping into a :class:`Config` (readable errors)."""
    try:
        return Config.model_validate(data or {})
    except ValidationError as exc:
        raise ValueError(_format_error(exc, source)) from None


def _resolve(value: str | None, base: Path) -> str | None:
    if value is None:
        return None
    p = Path(value).expanduser()
    return str(p if p.is_absolute() else base / p)


def _resolve_paths(cfg: Config, base: Path) -> Config:
    """Resolve every path-valued field against the config directory."""
    data = cfg.model_dump()
    data["output"] = _resolve(data["output"], base)
    data["physics"]["output_path"] = _resolve(data["physics"]["output_path"], base)
    data["monitor"]["d_mon"] = _resolve(data["monitor"]["d_mon"], base)
    data["monitor"]["m_base"] = _resolve(data["monitor"]["m_base"], base)
    data["inputs"] = {k: _resolve(v, base) for k, v in data["inputs"].items()}
    for stage in data["multiscale"]:
        stage["inputs"] = {k: _resolve(v, base) for k, v in stage["inputs"].items()}
    return Config.model_validate(data)


def load_config(path: str | Path) -> Config:
    """Load + validate a YAML file; relative paths resolve against its folder."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    cfg = validate_config(raw, source=str(path))
    return _resolve_paths(cfg, path.resolve().parent)


# ---------------------------------------------------------------------------
# overrides / stages
# ---------------------------------------------------------------------------
def apply_overrides(cfg: Config, overrides: dict[str, Any]) -> Config:
    """Apply ``{"optimizer.niter_max": 30}``-style overrides; re-validate."""
    data = cfg.model_dump()
    for dotted, value in overrides.items():
        parts = str(dotted).split(".")
        node: Any = data
        for i, part in enumerate(parts[:-1]):
            if not isinstance(node, dict) or part not in node:
                raise ValueError(
                    f"cannot apply override {dotted!r}: "
                    f"no section {'.'.join(parts[: i + 1])!r}"
                )
            node = node[part]
        if not isinstance(node, dict) or parts[-1] not in node:
            raise ValueError(f"cannot apply override {dotted!r}: no such key")
        node[parts[-1]] = copy.deepcopy(value)
    return validate_config(data, source="overrides")


def stage_config(cfg: Config, index: int) -> Config:
    """The full configuration of multiscale stage ``index``.

    Stage ``inputs`` replace the global input files; ``overrides`` apply
    on top. The caller decides the warm start (``inputs.m_int``) when the
    stage does not name one.
    """
    stage = cfg.multiscale[index]
    data = cfg.model_dump()
    data["inputs"].update(stage.inputs)
    data["multiscale"] = []
    base = validate_config(data, source=f"stage {stage.tag}")
    return apply_overrides(base, stage.overrides)
