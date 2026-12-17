"Shared setup for the RBF/VSP Bayesian-inference example."

from __future__ import annotations
import json
import math
import os
import sys
from pathlib import Path
from typing import Any
import numpy as np
import torch
import swit
from swit import Acquisition, ModelSpace, runtime
from swit.core import distributed
from swit.core.spaces import Axis, VectorSpace
from swit.models import RBFMap
from swit.physics import ScalarPropagator
from swit.problem import priors
from swit.signals.wavelets import ricker

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
NZ, NX = (101, 121)
DZ, DX = (10.0, 10.0)
VP_BG = 3500.0
RBF_NX, RBF_NZ = (6, 5)
RBF_X = (100.0, 1100.0)
RBF_Z = (100.0, 900.0)
RBF_SIGMA = 0.4
RBF_TYPE = "gaussian"
DC = 300.0
NT, DT = (200, 0.002)
F0 = 30.0
NSRC, NREC = (5, 90)
SRC_Z, SRC_X = (10.0, (200.0, 1000.0))
REC_X = 550.0
REC_Z = (50.0, 940.0)
A0 = 1.0
N_DATA = NSRC * NREC * NT
NOISE_LEVEL = 0.01
N_EFF = 2000.0
GAMMA = 2.0
PRIOR_KIND = "uniform"
PRIOR_LOW, PRIOR_HIGH = (-500.0, 500.0)
PRIOR_MEAN, PRIOR_STD_G = (0.0, 100.0)
PRIOR_STD = (PRIOR_HIGH - PRIOR_LOW) / math.sqrt(12.0)
VP_CLIM = (VP_BG - 350.0, VP_BG + 350.0)
WELL_IDX, POOR_IDX = (1, 29)
SEED = 42


def init():
    """Runtime + distributed setup. Returns is_main."""
    runtime.set_seed(SEED)
    runtime.set_device(None)
    runtime.set_dtype("float64")
    runtime.set_logger("ERROR")
    distributed.init(backend=os.environ.get("SWIT_BACKEND"))
    print(
        f"""device={runtime.get_device()}, dtype={runtime.get_dtype()}, rank {distributed.rank()}/{distributed.world_size()}"""
    )
    OUT.mkdir(exist_ok=True)
    return distributed.is_main()


def spaces():
    """(physical vp grid, RBF coefficient space)."""
    space_phy = ModelSpace(n=(NZ, NX), d=(DZ, DX), fields=["vp"])
    space_opt = VectorSpace(
        axes=[Axis("field", space_phy.nfields), Axis("node", n_nodes())],
        label="RBF coefficients",
    )
    return (space_phy, space_opt)


def n_nodes() -> int:
    return RBF_NX * RBF_NZ


def rbf_nodes() -> np.ndarray:
    """Node coords ``(30, 2)`` in the ``(x, z)`` order ``RBFMap`` expects."""
    xs = np.linspace(*RBF_X, RBF_NX)
    zs = np.linspace(*RBF_Z, RBF_NZ)
    return np.array([(x, z) for z in zs for x in xs])


def true_coefficients(space_opt) -> torch.Tensor:
    """Checkerboard truth: ``-DC`` where ``(ix + iz)`` is even, else ``+DC``."""
    ix, iz = np.meshgrid(np.arange(RBF_NX), np.arange(RBF_NZ), indexing="xy")
    c = np.where((ix + iz) % 2 == 0, -DC, DC).ravel()
    return torch.as_tensor(
        c, dtype=runtime.get_dtype(), device=runtime.get_device()
    ).reshape(space_opt.shape)


def parameter_map(space_opt, space_phy):
    """The Problem's map: ``M(m) = RBF(m) + vp_bg`` (an affine BiasOperator)."""
    rbf = RBFMap(space_opt, space_phy, rbf_nodes(), sigma=RBF_SIGMA, rbf_type=RBF_TYPE)
    vp_bg = torch.full(
        (space_phy.nfields, NZ, NX),
        VP_BG,
        device=runtime.get_device(),
        dtype=runtime.get_dtype(),
    )
    return rbf + vp_bg


def acquisition() -> Acquisition:
    src = np.column_stack([np.full(NSRC, SRC_Z), np.linspace(*SRC_X, NSRC)])
    rec = np.column_stack([np.linspace(*REC_Z, NREC), np.full(NREC, REC_X)])
    return Acquisition(
        src_coord=src,
        rec_coord=rec,
        nt=NT,
        dt=DT,
        wavelet=ricker(f0=F0, nt=NT, dt=DT, amp0=A0),
        src_comp="pr",
        rec_comp=("pr",),
    )


def propagator(space_phy, acq):
    return ScalarPropagator(
        space_phy,
        acq,
        npml=20,
        f0=F0,
        free_surface=True,
        accuracy=4,
        grad_interval=5,
        nsrc_per_rank=NSRC,
    )


def simulate_all(F, m, nsrc):
    """COLLECTIVE. Each rank models its shard; one all-reduce gathers.

    ``simulate()`` ignores ``nsrc_per_rank`` and would otherwise model every
    shot on every rank. Single-process: shard = all.
    """
    d = torch.zeros(
        F.range.shape, device=runtime.get_device(), dtype=runtime.get_dtype()
    )
    mine = distributed.shard_shots(nsrc)
    if mine:
        d[:, mine] = F.simulate(m, shot_idxs=mine)
    distributed.all_reduce_(d)
    return d


def calibration(d_clean, n_data: int) -> dict[str, float]:
    """``sigma_noise``, ``n_eff`` and the effective ``sigma`` (module docstring)."""
    sigma_noise = NOISE_LEVEL * float(d_clean.abs().max())
    n_eff = max(1, round(N_EFF * n_data / N_DATA))
    return {
        "sigma_noise": sigma_noise,
        "n_eff": n_eff,
        "gamma": GAMMA,
        "n_data": int(n_data),
        "sigma": GAMMA * sigma_noise * math.sqrt(n_data / n_eff),
    }


def save_calibration(cal: dict) -> None:
    (OUT / "calibration.json").write_text(json.dumps(cal, indent=2))


def load_calibration() -> dict[str, float]:
    return json.loads(require("calibration.json").read_text())


def prior(space_opt, kind: str = PRIOR_KIND):
    """The coefficient prior; ``"uniform"`` is a hard box with no curvature."""
    if kind == "uniform":
        return priors.uniform(space_opt, PRIOR_LOW, PRIOR_HIGH)
    if kind == "gaussian":
        return priors.gaussian(space_opt, PRIOR_MEAN, PRIOR_STD_G)
    raise ValueError(f"""prior kind must be 'uniform' or 'gaussian', got {kind!r}""")


def prior_std(kind: str = PRIOR_KIND) -> float:
    return PRIOR_STD if kind == "uniform" else PRIOR_STD_G


def problem(F, d_obs, m_int, M, space_opt, kind: str = PRIOR_KIND):
    """The calibrated Problem — identical in every stage by construction."""
    prior_dist = prior(space_opt, kind)
    return swit.Problem(
        F,
        d_obs,
        m_int,
        map=M,
        misfit_fn="L2",
        prior=prior_dist,
        sigma=load_calibration()["sigma"],
        label="rbf-vsp",
    )


def clamp_to_prior(m: torch.Tensor, kind: str = PRIOR_KIND) -> torch.Tensor:
    """Pull a model strictly inside a uniform box (no-op for a gaussian prior).

    Pyro maps a bounded support through a bijector that is undefined on the
    boundary, so a warm start sitting exactly on it would give ``-inf``.
    """
    if kind != "uniform":
        return m
    margin = 0.001 * (PRIOR_HIGH - PRIOR_LOW)
    return m.clamp(PRIOR_LOW + margin, PRIOR_HIGH - margin)


POSTERIORS = {
    "hmc": "posterior_hmc",
    "laplace": "posterior_laplace",
    "vi": "posterior_vi",
    "svgd": "posterior_svgd",
}


def save_posterior(post, tag: str) -> Path:
    return post.save(OUT / POSTERIORS[tag])


def load_posterior(tag: str, required: bool = False):
    """A saved Posterior, or ``None`` when that stage has not run yet."""
    from swit.solver.bayes import Posterior

    path = OUT / POSTERIORS[tag]
    if path.exists():
        return Posterior.load(path)
    if required:
        sys.exit(f"""missing {path} — run the {tag} stage first""")
    return None


def draws(post) -> np.ndarray:
    """Pooled coefficient draws as ``(n_draws, ndim)``."""
    return post.draws.detach().cpu().numpy().reshape(post.n_draws, -1)


def to_velocity(samples, M, chunk: int = 256) -> torch.Tensor:
    """Push ``(n, ndim)`` coefficient draws through ``M`` to ``(n, nz, nx)``.

    Chunked so a 1000-draw ensemble never materializes 1000 grids on device.
    """
    s = torch.as_tensor(np.asarray(samples), dtype=runtime.get_dtype())
    if s.dim() == 2:
        s = s.unsqueeze(1)
    out = []
    with torch.no_grad():
        for i in range(0, s.shape[0], chunk):
            out.append(M(s[i : i + chunk].to(runtime.get_device())).squeeze(1).cpu())
    return torch.cat(out)


def forstner(A, B) -> float:
    """Forstner-Moonen distance ``sqrt(sum log^2 lambda_i)`` between two SPD
    covariances — the affine-invariant "how close are these Gaussians?" score.
    ``inf`` when either matrix is not positive definite."""
    a = torch.as_tensor(np.asarray(A), dtype=torch.float64)
    b = torch.as_tensor(np.asarray(B), dtype=torch.float64)
    try:
        ev = torch.linalg.eigvals(torch.linalg.solve(b, a)).real
    except RuntimeError:
        return float("inf")
    return float("inf") if bool((ev <= 0).any()) else float(torch.linalg.norm(ev.log()))


def spd(cov, rel: float = 1e-06) -> np.ndarray:
    """Diagonally load a sample covariance so it is safely positive definite."""
    cov = np.asarray(cov, dtype=float)
    return cov + rel * float(np.mean(np.diag(cov))) * np.eye(cov.shape[0])


def require(name: str) -> Path:
    """Path to an earlier stage's output, or exit with a hint."""
    path = OUT / name
    if not path.exists():
        sys.exit(f"""missing {path} — run the earlier stage first""")
    return path


def load_stage01():
    """Everything stage 01 wrote, rebuilt: (space_phy, space_opt, acq, F, M, d_obs,
    c_true, c_map, problem). The one call every inference stage opens with."""
    space_phy, space_opt = spaces()
    acq = acquisition()
    F = propagator(space_phy, acq)
    M = parameter_map(space_opt, space_phy)
    _, d_obs = swit.io.read(require("d_obs.h5"))
    _, c_true = swit.io.read(require("c_true.h5"))
    _, c_map = swit.io.read(require("c_map.h5"))
    prob = problem(F, d_obs, c_map, M, space_opt)
    return (space_phy, space_opt, acq, F, M, d_obs, c_true, c_map, prob)


def report(tag: str, payload: dict[str, Any]) -> None:
    """Merge one stage's metrics into ``outputs/metrics.json`` and echo them."""
    path = OUT / "metrics.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    meta[tag] = payload
    path.write_text(json.dumps(meta, indent=2, default=float))
    for key, value in payload.items():
        print(
            f"""  {key:22s} {value}"""
            if not isinstance(value, float)
            else f"""  {key:22s} {value:.4g}"""
        )


def metrics() -> dict[str, Any]:
    """Everything :func:`report` has recorded so far."""
    path = OUT / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else {}


def finish():
    """Barrier then teardown, so no rank destroys NCCL while a peer works."""
    distributed.barrier()
    distributed.teardown()
