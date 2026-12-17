"Shared setup for the staged surface-wave example."

from __future__ import annotations
from examples.helper.artifacts import (
    read_bundle,
    write_bundle,
)
import os
from pathlib import Path
import numpy as np
import torch
import swit
from swit.core import distributed
from swit.models import LayeredMap, VsEmpiricalMap
from swit.physics import ElasticPropagator
from swit.problem import preconditioners
from swit.signals import wavelets

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
THICKNESS = np.array([2.5, 2.5, 3.0, 4.0, 4.0, 5.0, 0.0])
VS_LAYERS = np.array([150.0, 190.0, 230.0, 280.0, 330.0, 385.0, 440.0])
NLAYER = len(THICKNESS)
TOPS = np.concatenate([[0.0], np.cumsum(THICKNESS[:-1])])
VS0_SURFACE, VS0_GRADIENT, VS0_CAP = (170.0, 9.0, 460.0)
SOFT_LENS = (100.0, 10.0, 18.0, 3.0, 140.0)
STIFF_BLOCK = (185.0, 7.0, 12.0, 2.5, 430.0)
DEEP_LENS = (145.0, 19.0, 30.0, 4.0, 300.0)
BODIES = (
    ("soft lens", SOFT_LENS),
    ("stiff block", STIFF_BLOCK),
    ("deep lens", DEEP_LENS),
)
BLEND = 0.8
SECTION_Z = 30.0
NZ, NX, DH = (51, 281, 1.0)
NZ_SHOW = int(SECTION_Z / DH) + 1
NPML = 20
NT, DT = (5000, 0.0004)
F0 = 9.0
SRC_X = np.linspace(55.0, 230.0, 16)
REC_X = np.arange(30.0, 250.1, 2.0)
BAND = {"fmin": 4.0, "fmax": 20.0}
SCAN = {"vmin": 100.0, "vmax": 500.0, "dv": 2.0}
APERTURE = {"dist_min": 8.0, "dist_max": 45.0}
F_INV = np.linspace(5.5, 18.0, 21)
SENS_Z = 25.0
SENS_X = (SRC_X[0] - 20.0, SRC_X[-1] + 20.0)
LOG_VS_BOUNDS = (np.log(100.0), np.log(600.0))


def init() -> torch.device:
    """Seed, float64, and (under torchrun) the shot-sharded process group.

    ``distributed.init`` pins rank k to cuda:k and makes ``Problem`` shard
    shots across ranks with an all-reduced gradient; it is a no-op in a
    single process, so every stage runs either way.
    """
    swit.runtime.set_seed(0)
    swit.runtime.set_dtype("float64")
    distributed.init(backend=os.environ.get("SWIT_BACKEND"))
    OUT.mkdir(exist_ok=True)
    return swit.runtime.get_device()


def is_main() -> bool:
    return distributed.is_main()


def finish() -> None:
    """Barrier + teardown, so no rank exits while a peer is still writing."""
    distributed.barrier()
    distributed.teardown()


def simulate_all(F, acq, m) -> torch.Tensor:
    """COLLECTIVE: each rank models its shot shard, one all-reduce gathers."""
    d = torch.zeros(
        F.range.shape, device=swit.runtime.get_device(), dtype=swit.runtime.get_dtype()
    )
    mine = distributed.shard_shots(acq.nsrc)
    if mine:
        d[:, mine] = F.simulate(m, shot_idxs=mine)
    distributed.all_reduce_(d)
    return d


def precond(space_opt: swit.ModelSpace):
    """Gradient preconditioner for the 2-D stages: smooth, then depth-ramp.

    Surface-wave sensitivity is concentrated in the top few metres, so a
    raw gradient barely touches the bottom of the section and the deep
    lens never moves. The weight ramps linearly from 0 at the surface to
    1 at ``SECTION_Z`` and stays 1 below.

    ``preconditioners.depth_scaling`` would be the library one-liner, but
    it normalises over the whole z axis — including the 20 m absorbing
    pad — so the section would only ever reach 0.6. Composition applies
    the smoother first (``A @ B`` is B then A).
    """
    ramp = np.clip(space_opt.z / SECTION_Z, 0.0, 1.0).astype(np.float32)
    w = torch.as_tensor(np.tile(ramp[:, None], (1, space_opt.nx))[None])
    return preconditioners.mask(space_opt, w) @ preconditioners.smoothing(space_opt, 3.0)


def interface_depths(x: np.ndarray) -> list[np.ndarray]:
    """Depth (m) of each layer base as a function of ``x`` — curved.

    An undulating weathering base, two gently dipping horizons, a broad
    basin deepening toward x ~ 160 m, and two dipping deep horizons. They
    never cross.
    """
    x = np.asarray(x, float)
    return [
        2.5 + 0.6 * np.sin(2 * np.pi * x / 100.0),
        5.0 + 0.8 * np.sin(2 * np.pi * x / 140.0 + 0.5),
        8.0 + 1.2 * np.sin(2 * np.pi * x / 200.0 + 1.0),
        12.0 + 2.0 * np.exp(-(((x - 160.0) / 60.0) ** 2)) + 0.004 * x,
        16.0 + 0.006 * x,
        21.0 + 0.01 * x,
    ]


def _blend(a, b, w):
    return a * (1.0 - w) + b * w


def true_vs(space_phy: swit.ModelSpace) -> np.ndarray:
    """The ``(nz, nx)`` target shear velocity: curved layers + three bodies."""
    zz, xx = np.meshgrid(space_phy.z, space_phy.x, indexing="ij")
    vs = np.full_like(zz, VS_LAYERS[0])
    for zi, v in zip(interface_depths(space_phy.x), VS_LAYERS[1:], strict=True):
        vs = _blend(vs, v, 0.5 * (1.0 + np.tanh((zz - zi[None, :]) / BLEND)))
    for _, (cx, cz, rx, rz, v) in BODIES:
        r = np.sqrt(((xx - cx) / rx) ** 2 + ((zz - cz) / rz) ** 2)
        vs = _blend(vs, v, 0.5 * (1.0 - np.tanh((r - 1.0) / 0.18)))
    return vs


def background_vs(z) -> np.ndarray:
    """The smooth starting profile ``vs(z)`` — a capped linear gradient."""
    return np.minimum(VS0_SURFACE + VS0_GRADIENT * np.asarray(z, float), VS0_CAP)


def start_vs(space_phy: swit.ModelSpace) -> np.ndarray:
    """``(nz, nx)`` smooth start: the gradient, laterally invariant."""
    return np.tile(background_vs(space_phy.z)[:, None], (1, space_phy.nx))


def start_stack() -> np.ndarray:
    """The same gradient sampled at layer mid-depths, as a ``(3, nlayer)``."""
    mid = TOPS + 0.5 * THICKNESS
    mid[-1] = TOPS[-1] + 4.0
    return stack(background_vs(mid))


def vs_to_vp(vs):
    """Fixed vp/vs ratio (Poisson 1/3) — the field-workflow assumption."""
    return 2.0 * vs


def vp_to_ro(vp):
    """Gardner-style density from vp."""
    return 1600.0 + 0.4 * vp


def stack(vs) -> np.ndarray:
    """Rows ``[vp, vs, rho]`` in SI from a ``vs`` profile or grid."""
    vp = vs_to_vp(np.asarray(vs, float))
    return np.stack([vp, np.asarray(vs, float), vp_to_ro(vp)])


def model_space() -> swit.ModelSpace:
    """Solver space ``(vp, vs, ro)``."""
    return swit.ModelSpace(n=(NZ, NX), d=(DH, DH), fields=["vp", "vs", "ro"])


def vs_space() -> swit.ModelSpace:
    """Parameter space of the 2-D stages: ``vs`` alone."""
    return swit.ModelSpace(n=(NZ, NX), d=(DH, DH), fields=["vs"])


def vs_map() -> VsEmpiricalMap:
    """``[vs] -> [vp, vs, ro]`` through the example's own relations."""
    return VsEmpiricalMap(
        vs_space(), model_space(), vs_to_vp=vs_to_vp, vp_to_ro=vp_to_ro
    )


def log_vs_map() -> list:
    """``Problem(map=...)``: ``x = log(vs)`` -> ``(vp, vs, ro)``."""
    from swit.operators import Log

    return [Log(vs_space()).inverse(), vs_map()]


def layered_map(space_phy: swit.ModelSpace) -> LayeredMap:
    """Paint a ``(3, nlayer)`` stack onto the grid."""
    return LayeredMap(space_phy, THICKNESS, taper=BLEND)


def show_space() -> swit.ModelSpace:
    """The top ``SECTION_Z`` m — the grid without its absorbing pad."""
    return swit.ModelSpace(n=(NZ_SHOW, NX), d=(DH, DH), fields=["vs"])


def crop(a):
    """Drop the absorbing pad from a ``(nz, nx)`` field, for plotting."""
    return a[:NZ_SHOW]


def sensitivity_zone(space_phy: swit.ModelSpace) -> np.ndarray:
    """``(nz, nx)`` bool: where the surface waves constrain ``vs``."""
    zz, xx = np.meshgrid(space_phy.z, space_phy.x, indexing="ij")
    return (zz < SENS_Z) & (xx >= SENS_X[0]) & (xx <= SENS_X[1])


def body_masks(space_phy: swit.ModelSpace) -> dict:
    """``{name: (nz, nx) bool}`` for the embedded bodies."""
    zz, xx = np.meshgrid(space_phy.z, space_phy.x, indexing="ij")
    return {
        name: ((xx - cx) / rx) ** 2 + ((zz - cz) / rz) ** 2 <= 1.0
        for name, (cx, cz, rx, rz, _) in BODIES
    }


def acquisition() -> swit.Acquisition:
    return swit.Acquisition(
        src_coord=np.stack([np.full_like(SRC_X, DH), SRC_X], axis=1),
        rec_coord=np.stack([np.full_like(REC_X, DH), REC_X], axis=1),
        nt=NT,
        dt=DT,
        wavelet=wavelets.ricker(f0=F0, nt=NT, dt=DT, amp0=100000000.0),
        src_comp="fz",
        rec_comp=("vz",),
    )


def propagator(space_phy, acq) -> ElasticPropagator:
    return ElasticPropagator(space_phy, acq, npml=NPML, f0=F0)


def stack_bounds(m_int: torch.Tensor):
    """Bounds and the vs-only gradient mask for the 1-D stack inversion.

    With ``vp`` frozen, ``vs`` must stay below ``vp / sqrt(2)`` for a
    non-negative Poisson's ratio, so the upper bound follows the starting
    ``vp``.
    """
    lo, hi = (m_int * 0.25, m_int * 4.0)
    lo[1], hi[1] = (100.0, 0.7 * m_int[0])
    keep = torch.zeros_like(m_int)
    keep[1] = 1.0
    return (lo, hi, keep)


def save(name: str, **arrays) -> None:
    """Write ``outputs/<name>`` from rank 0 only."""
    if is_main():
        write_bundle(OUT / f"""{name}""", **arrays)
        print(f"""wrote {OUT}/{name}""")


def load(name: str) -> dict:
    """Load an earlier stage's ``outputs/<name>``."""
    return dict(read_bundle(OUT / f"""{name}"""))
