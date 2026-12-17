"""Runner: config -> inputs -> objects -> task -> tagged output files.

One :class:`Runner` per config file. ``run(task, tag)`` dispatches to
:meth:`Runner.forward`, :meth:`Runner.inversion` (single-stage or the
``multiscale`` schedule), :meth:`Runner.monitor`, and
:meth:`Runner.uncertainty`. Every output lands flat in ``cfg.output`` as
``<name>_<tag>.h5`` (models/data), ``<name>_<tag>.npy`` (misfit maps),
``<name>_<tag>.json`` (loss histories), and ``FWI_<tag>.log`` (optimizer
table) — the ``_`` separator is inserted here, tags are plain names like
``2_6Hz``; rank 0 writes under ``torchrun``.
"""

from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from swit.core import distributed, runtime
from swit.core.acquisition import Acquisition
from swit.core.timer import Timer
from swit.io.base import write
from swit.io.hdf5 import write_acquisition
from swit.signals.metrics import nrms
from swit.signals.signature import update_wavelet
from swit.solver.optim.minimize import InversionResult, minimize
from swit.workflow.factory import (
    batch_size,
    build_problem,
    build_propagator,
    load_acquisition,
    load_model,
    physical_model,
)
from swit.workflow.schema import (
    TASKS,
    Config,
    apply_overrides,
    load_config,
    stage_config,
)

__all__ = ["Runner"]

logger = runtime.logger


def _join_tags(*parts: str) -> str:
    """Compose tag pieces (stage tag, --tag) into one underscore-joined tag."""
    return "_".join(p.lstrip("_") for p in parts if p.lstrip("_"))


def _suffix(tag: str) -> str:
    """File-name suffix for a tag: ``"2_6Hz"`` -> ``"_2_6Hz"``, ``""`` -> ``""``."""
    tag = tag.lstrip("_")
    return f"_{tag}" if tag else ""


class Runner:
    """Execute the tasks a configuration describes.

    Parameters
    ----------
    cfg : Config
        Validated configuration (paths already resolved).
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.output = Path(cfg.output)
        runtime.set_device(cfg.device)
        runtime.set_dtype(cfg.dtype)
        if cfg.seed is not None:
            runtime.set_seed(cfg.seed)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Runner:
        return cls(load_config(path))

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def check(self, task: str) -> dict[str, str]:
        """Config-level pre-flight: the files a task references must exist.

        Returns ``{label: path}`` for the CLI to print; raises on a missing
        required input. Shape/consistency errors surface at ``run``.
        """
        self._check_task(task)
        cfg = self.cfg
        required = {
            "forward": ("survey", "m_syn"),
            "inversion": ("survey", "m_int", "d_obs"),
            "monitor": ("survey", "m_int", "d_obs"),
            "uncertainty": ("survey", "m_int", "d_obs"),
        }[task]
        files: dict[str, str | None] = dict(cfg.inputs.model_dump())
        if task == "monitor":
            files["monitor.d_mon"], files["monitor.m_base"] = (
                cfg.monitor.d_mon,
                cfg.monitor.m_base,
            )
            required = (*required, "monitor.d_mon")
        for i in range(len(cfg.multiscale)):  # stage overrides validate eagerly
            scfg = stage_config(cfg, i)
            for k, v in scfg.inputs.model_dump().items():
                if v:
                    files[f"{cfg.multiscale[i].tag}.{k}"] = v
        if cfg.optimizer.bound:
            required = (*required, "m_lb", "m_ub")
        if cfg.problem.preconditioner.use_mask:
            required = (*required, "m_mask")
        if cfg.problem.preprocessor.use_mask:
            required = (*required, "d_mask")
        if cfg.problem.wavelet.update and cfg.problem.wavelet.use_mask:
            required = (*required, "w_mask")
        missing = [k for k in required if not files.get(k)]
        if missing:
            raise ValueError(f"task {task!r} needs inputs {missing}")
        absent = [f"{k}: {v}" for k, v in files.items() if v and not Path(v).is_file()]
        if absent:
            raise FileNotFoundError("input files not found:\n  " + "\n  ".join(absent))
        return {k: v for k, v in files.items() if v}

    def run(self, task: str, tag: str = "") -> None:
        """Run one task; outputs carry ``tag`` as a file-name suffix.

        Rank 0 also writes a ``manifest.json`` provenance record into
        the output directory (status/timestamps/config snapshot) — the
        file the dashboard's run discovery looks for.
        """
        self._check_task(task)
        tag = tag.lstrip("_")  # the "_" separator is added when naming files
        self.output.mkdir(parents=True, exist_ok=True)
        distributed.init()
        log_handler = self._attach_log(tag)
        manifest = self._start_manifest(task, tag)
        try:
            with Timer(f"{task}{_suffix(tag)}", logger=logger):
                getattr(self, task)(tag)
        except BaseException:
            self._finish_manifest(manifest, "failed", tag)
            raise
        else:
            self._finish_manifest(manifest, "completed", tag)
        finally:
            self._detach_log(log_handler)
            distributed.teardown()

    # ------------------------------------------------------------------
    # tasks
    # ------------------------------------------------------------------
    def forward(self, tag: str = "") -> Path:
        """``d_syn = A(m_syn)`` -> ``physics.output_path`` or ``d_syn_<tag>.h5``."""
        cfg = self.cfg
        acq = load_acquisition(cfg)
        space, m_syn = load_model(cfg.inputs.m_syn, "m_syn")
        F = build_propagator(cfg, space, acq)
        d_syn = F.simulate(
            physical_model(cfg, space, m_syn), nsrc_per_batch=batch_size(cfg)
        )
        out = (
            Path(cfg.physics.output_path)
            if cfg.physics.output_path
            else self._path("d_syn.h5", tag)
        )
        if distributed.is_main():
            out.parent.mkdir(parents=True, exist_ok=True)
            write(out, F.range, d_syn)
        logger.info("forward: wrote %s", out)
        return out

    def inversion(self, tag: str = "") -> torch.Tensor:
        """Single-stage FWI, or the ``multiscale`` schedule with warm starts."""
        cfg = self.cfg
        if not cfg.multiscale:
            return self._invert_stage(cfg, tag)
        m_fwi: torch.Tensor | None = None
        for i, stage in enumerate(cfg.multiscale):
            scfg = stage_config(cfg, i)
            logger.info(
                "inversion: stage %d/%d [%s]", i + 1, len(cfg.multiscale), stage.tag
            )
            # warm start: the previous stage's model, in memory on every rank
            # (never re-read from the rank-0-written file)
            warm = None if "m_int" in stage.inputs else m_fwi
            m_fwi = self._invert_stage(scfg, _join_tags(stage.tag, tag), m_start=warm)
        return m_fwi  # type: ignore[return-value]

    def monitor(self, tag: str = "") -> tuple[torch.Tensor, torch.Tensor]:
        """Time-lapse: baseline (``inputs.d_obs``) vs monitor (``monitor.d_mon``)."""
        cfg = self.cfg
        mcfg = cfg.monitor
        if not mcfg.d_mon:
            raise ValueError("monitor.d_mon is required for the monitor task")
        inputs = self._load_inversion_inputs(cfg)
        _, d_mon = load_model(mcfg.d_mon, "monitor.d_mon")
        d_obs, m0, space = inputs["d_obs"], inputs["m0"], inputs["space"]
        m_base = load_model(mcfg.m_base, "monitor.m_base")[1] if mcfg.m_base else None

        def leg(d: torch.Tensor, m_start: torch.Tensor, name: str) -> torch.Tensor:
            problem = self._build(cfg, inputs, d, m_start)
            result = self._minimize(
                cfg, problem, m_start, inputs["bounds"], _join_tags(name, tag)
            )
            self._check_leg(result, name)
            self._save(f"J_history_{name}.json", tag, result)
            return result.m.detach()

        if m_base is None or mcfg.method == "parallel":
            m_base = leg(d_obs, m0, "baseline")
        if mcfg.method == "parallel":
            m_mon = leg(d_mon, m0, "monitor")
        elif mcfg.method == "sequential":
            m_mon = leg(d_mon, m_base, "monitor")
        else:  # double_difference: d_mon - d_base + F(m_base), from m_base
            d_dd = (
                d_mon - d_obs + inputs["F"].simulate(physical_model(cfg, space, m_base))
            )
            m_mon = leg(d_dd, m_base, "monitor")

        self._save("m_base.h5", tag, (space, m_base))
        self._save("m_mon.h5", tag, (space, m_mon))
        self._save("dm.h5", tag, (space, m_mon - m_base))
        nrms_map = nrms(d_obs.detach().cpu().numpy(), d_mon.detach().cpu().numpy())
        self._save("nrms.npy", tag, np.asarray(nrms_map))
        logger.info(
            "monitor: NRMS mean %.3f median %.3f",
            float(np.mean(nrms_map)),
            float(np.median(nrms_map)),
        )
        return m_base, m_mon

    def uncertainty(self, tag: str = "") -> Any:
        """Bayesian inference on ``Problem.log_prob`` -> ``posterior_<tag>/``."""
        cfg = self.cfg
        icfg = cfg.inference
        inputs = self._load_inversion_inputs(cfg)
        problem = self._build(cfg, inputs, inputs["d_obs"], inputs["m0"])
        bayes = importlib.import_module("swit.solver.bayes")
        seed = cfg.seed if cfg.seed is not None else 0
        options = dict(icfg.options)
        if icfg.strategy in ("nuts", "hmc", "rwmh"):
            posterior = bayes.sample(
                problem,
                icfg.strategy,
                chains=icfg.num_chains,
                warmup=icfg.warmup_steps,
                draws=icfg.num_samples,
                seed=seed,
                **options,
            )
        elif icfg.strategy == "svi":
            posterior = bayes.fit(
                problem,
                guide=options.pop("guide", "normal"),
                steps=icfg.warmup_steps,
                lr=options.pop("lr", 1e-2),
                n_samples=icfg.num_samples,
                seed=seed,
                **options,
            )
        else:  # svgd
            posterior = bayes.svgd(
                problem,
                kernel=options.pop("kernel", "rbf"),
                n_particles=icfg.num_samples,
                steps=icfg.warmup_steps,
                seed=seed,
                **options,
            )
        space = inputs["space"]
        if distributed.is_main():
            posterior.save(self._path("posterior", tag))
        self._save("posterior_mean.h5", tag, (space, posterior.mean()))
        self._save("posterior_std.h5", tag, (space, posterior.std()))
        return posterior

    # ------------------------------------------------------------------
    # one inversion stage
    # ------------------------------------------------------------------
    def _invert_stage(
        self, cfg: Config, tag: str, m_start: torch.Tensor | None = None
    ) -> torch.Tensor:
        inputs = self._load_inversion_inputs(cfg)
        if m_start is not None:
            inputs["m0"] = m_start.to(inputs["m0"].device, inputs["m0"].dtype)
        space, m, d_obs, acq = (
            inputs["space"],
            inputs["m0"],
            inputs["d_obs"],
            inputs["acq"],
        )
        problem = self._build(cfg, inputs, d_obs, m)

        if cfg.problem.wavelet.update:
            acq = self._update_wavelet(
                cfg, problem, m, d_obs, acq, inputs.get("w_mask")
            )
            if distributed.is_main():
                self.output.mkdir(parents=True, exist_ok=True)
                write_acquisition(self._path("survey_updated.h5", tag), acq)
            inputs["F"] = build_propagator(cfg, space, acq)
            problem = self._build(cfg, inputs, d_obs, m)

        pct = cfg.problem.preprocessor.mute_percentile
        if pct is not None:
            loss_map = problem.misfit_map(m)
            self._save("loss_int_no_mute.npy", tag, loss_map)
            keep = self._dynamic_mute(loss_map, pct, inputs.get("d_mask"))
            # one decision for every rank (GPU kernels are not bitwise reproducible)
            keep_np = distributed.broadcast_object(keep.detach().cpu().numpy())
            inputs["d_mask"] = torch.as_tensor(keep_np, dtype=m.dtype, device=m.device)
            self._save("d_mask_updated.npy", tag, inputs["d_mask"])
            cfg = apply_overrides(cfg, {"problem.preprocessor.use_mask": True})
            problem = self._build(cfg, inputs, d_obs, m)

        # QC at the start: the model this stage inherits
        self._save("m_int.h5", tag, (space, m))
        self._save(
            "d_int.h5", tag, (problem.F.range, problem.simulate(m, preprocessed=False))
        )
        self._save("loss_int.npy", tag, problem.misfit_map(m))

        result = self._minimize(cfg, problem, m, inputs["bounds"], tag)
        m_fwi = result.m.detach()

        self._save("m_fwi.h5", tag, (space, m_fwi))
        self._save(
            "d_fwi.h5",
            tag,
            (problem.F.range, problem.simulate(m_fwi, preprocessed=False)),
        )
        self._save("loss_fwi.npy", tag, problem.misfit_map(m_fwi))
        self._save("J_history.json", tag, result)
        return m_fwi

    def _update_wavelet(
        self,
        cfg: Config,
        problem: Any,
        m: torch.Tensor,
        d_obs: torch.Tensor,
        acq: Acquisition,
        w_mask: torch.Tensor | None,
    ) -> Acquisition:
        """Wiener source update; rank 0's estimate is broadcast to every rank.

        Every rank runs the (tape-free) survey forward itself — a rank
        waiting inside a collective for the length of a full survey would
        trip the NCCL watchdog on large problems.
        """
        if acq.wavelet is None:
            logger.warning(
                "wavelet update requested but the survey has no wavelet — skipped"
            )
            return acq
        wcfg = cfg.problem.wavelet
        if wcfg.use_mask and w_mask is None:
            raise ValueError("problem.wavelet.use_mask needs inputs.w_mask")
        # Source estimation needs the physical amplitude ratio. Applying
        # each trace's normalization independently would erase that ratio.
        d_syn = problem.simulate(m, preprocessed=False)
        d = d_obs.to(device=d_syn.device, dtype=d_syn.dtype)
        if wcfg.use_mask:
            mask = w_mask.to(d_syn.device, d_syn.dtype)
            d, d_syn = d * mask, d_syn * mask
        w = np.asarray(acq.wavelet, dtype=np.float64)
        if w.ndim == 1:
            w = np.tile(w, (int(acq.nsrc), 1))
        w_master = torch.as_tensor(
            np.array(w, copy=True, order="C"), dtype=d_syn.dtype, device=d_syn.device
        )
        w_new = update_wavelet(
            d,
            d_syn,
            w_master,
            stack_all=wcfg.stack_all,
            stack_percent=wcfg.stack_percent,
            taper_percent=wcfg.taper_percent,
        )
        w_np = distributed.broadcast_object(w_new.detach().cpu().numpy())
        logger.info("wavelet updated")
        return acq.replace(wavelet=w_np)

    @staticmethod
    def _dynamic_mute(
        loss_map: torch.Tensor, percentile: float, d_mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Per-trace mask ``(nsrc, nrec)`` keeping the best ``percentile``.

        ``loss_map`` is ``(ncomp, nsrc, nrec)``; a trace is judged by its
        worst component. The result composes with an existing ``d_mask``
        of either the per-trace or the time-window form.
        """
        per_trace = loss_map.amax(dim=0) if loss_map.dim() == 3 else loss_map
        threshold = torch.quantile(per_trace.flatten(), percentile)
        keep = (per_trace <= threshold).to(loss_map.dtype)
        logger.info(
            "dynamic muting: threshold %.3e keeps %.0f%% of traces",
            float(threshold),
            100 * percentile,
        )
        if d_mask is None:
            return keep
        d_mask = d_mask.to(keep.device, keep.dtype)
        return d_mask * keep if d_mask.ndim == 2 else d_mask * keep.unsqueeze(-1)

    # ------------------------------------------------------------------
    # joint 4D
    # ------------------------------------------------------------------
    @staticmethod
    def _check_leg(result: InversionResult, leg: str) -> None:
        if result.stop_reason in ("nan_cost", "nonfinite_grad") or result.niter == 0:
            raise RuntimeError(
                f"monitor: {leg} inversion failed (stop_reason={result.stop_reason!r}, "
                f"niter={result.niter}) — no usable model update"
            )

    # ------------------------------------------------------------------
    # building blocks
    # ------------------------------------------------------------------
    def _load_inversion_inputs(self, cfg: Config) -> dict[str, Any]:
        """Survey, m_int, d_obs, optional masks/bounds, and the propagator."""
        acq = load_acquisition(cfg)
        space, m0 = load_model(cfg.inputs.m_int, "m_int")
        _, d_obs = load_model(cfg.inputs.d_obs, "d_obs")
        out: dict[str, Any] = {"acq": acq, "space": space, "m0": m0, "d_obs": d_obs}
        for key in ("m_mask", "d_mask", "w_mask", "m_lb", "m_ub"):
            path = getattr(cfg.inputs, key)
            out[key] = load_model(path, key)[1] if path else None
        for key in ("m_mask", "m_lb", "m_ub"):
            if out[key] is not None:
                space.check_vector(out[key])
        out["bounds"] = None
        if cfg.optimizer.bound:
            if out["m_lb"] is None or out["m_ub"] is None:
                raise ValueError(
                    "optimizer.bound=true needs inputs.m_lb and inputs.m_ub"
                )
            out["bounds"] = (out["m_lb"], out["m_ub"])
        out["F"] = build_propagator(cfg, space, acq)
        return out

    @staticmethod
    def _build(
        cfg: Config,
        inputs: dict[str, Any],
        d_obs: torch.Tensor,
        m0: torch.Tensor | None,
    ) -> Any:
        return build_problem(
            cfg,
            inputs["F"],
            d_obs,
            m0,
            space=inputs["space"],
            d_mask=inputs.get("d_mask"),
            m_mask=inputs.get("m_mask"),
        )

    def _minimize(
        self, cfg: Config, problem: Any, m0: torch.Tensor, bounds: Any, tag: str
    ) -> InversionResult:
        opt = cfg.optimizer
        with Timer(f"{opt.method}{_suffix(tag)}", logger=logger):
            result = minimize(
                problem,
                m0,
                method=opt.method,
                bounds=bounds,
                niter_max=opt.niter_max,
                conv=opt.conv,
                grad_scale=opt.grad_scale,
                lbfgs_memory=opt.lbfgs_memory,
                nls_max=opt.nls_max,
                debug=opt.debug,
                log_file=self._path(opt.log_file, tag),
            )
        if result.stop_reason == "interrupted":
            raise KeyboardInterrupt
        return result

    # ------------------------------------------------------------------
    # outputs
    # ------------------------------------------------------------------
    def _path(self, name: str, tag: str) -> Path:
        p = Path(name)
        return self.output / f"{p.stem}{_suffix(tag)}{p.suffix}"

    def _save(self, name: str, tag: str, payload: Any) -> Path | None:
        """Rank-0 write: ``(space, tensor)`` -> h5, array -> npy, result -> json."""
        if not distributed.is_main():
            return None
        path = self._path(name, tag)
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(payload, InversionResult):
            path.write_text(
                json.dumps(
                    {
                        "niter": payload.niter,
                        "success": payload.success,
                        "stop_reason": payload.stop_reason,
                        "n_grad_evals": payload.n_grad_evals,
                        "J_history": [float(j) for j in payload.J_history],
                    },
                    indent=2,
                )
            )
        elif isinstance(payload, tuple):
            space, data = payload
            write(path, space, data.detach())
        else:
            arr = (
                payload.detach().cpu().numpy()
                if isinstance(payload, torch.Tensor)
                else np.asarray(payload)
            )
            np.save(path, arr)
        return path

    # ------------------------------------------------------------------
    # manifest (rank-0 provenance record; never load-bearing)
    # ------------------------------------------------------------------
    def _start_manifest(self, task: str, tag: str) -> Any:
        """Write a ``status="running"`` manifest.json (rank 0), or None."""
        if not distributed.is_main():
            return None
        from swit.workflow.manifest import Manifest

        try:
            config = self.cfg.model_dump(mode="json")
        except Exception:  # a manifest must never break a run
            config = {}
        manifest = Manifest.create(
            self.cfg.project, task, tag or "run", config=config
        )
        try:
            manifest.save(self.output)
        except OSError:
            return None
        return manifest

    def _finish_manifest(self, manifest: Any, status: str, tag: str) -> None:
        """Stamp the final status (+ loss summary when available)."""
        if manifest is None:
            return
        extra: dict[str, Any] = {}
        history = self._path("J_history.json", tag)
        if status == "completed" and history.is_file():
            try:
                payload = json.loads(history.read_text())
                if payload.get("J_history"):
                    extra["final_misfit"] = float(payload["J_history"][-1])
                if payload.get("niter") is not None:
                    extra["total_iterations"] = int(payload["niter"])
            except (OSError, ValueError, TypeError):
                pass
        manifest.finish(status, **extra)
        try:
            manifest.save(self.output)
        except OSError:
            pass

    # ------------------------------------------------------------------
    # misc
    # ------------------------------------------------------------------
    @staticmethod
    def _check_task(task: str) -> None:
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}; options: {list(TASKS)}")

    def _attach_log(self, tag: str) -> logging.Handler | None:
        if not distributed.is_main():
            return None
        handler = logging.FileHandler(self._path("swit.log", tag))
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
        )
        logger.addHandler(handler)
        return handler

    @staticmethod
    def _detach_log(handler: logging.Handler | None) -> None:
        if handler is not None:
            logger.removeHandler(handler)
            handler.close()
