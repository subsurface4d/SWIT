"""17_viscoelastic_topo: compute and save results; use 02_plot.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    save_inversion,
)
import time
import numpy as np
import torch
import swit
from swit.core import distributed
from swit.models.base import Map
from swit.operators import Log
from swit.physics.deepsem import (
    MeshSizeField,
    SEMViscoElasticPropagator2D,
    SpectralMesh2D,
    layer_fractions,
)
from swit.problem import preconditioners
from swit.signals.wavelets import ricker

swit.runtime.set_seed(7)
swit.runtime.set_device(None)
swit.runtime.set_dtype("float32")
SMOKE = bool(int(os.environ.get("SWIT_SMOKE", "0")))
distributed.init(backend=os.environ.get("SWIT_BACKEND"))
is_main = distributed.is_main()
print(
    f"""device={swit.runtime.get_device()}, smoke={SMOKE}, rank {distributed.rank()}/{distributed.world_size()}"""
)
HERE = Path(__file__).resolve().parent
out = HERE / "outputs"
out.mkdir(exist_ok=True)
CMAP = "Turbo"
SPONGE = 100.0
LINE, SECTION_Z = (500.0, 60.0)
WIDTH, DEPTH, DEGREE = (LINE + 2 * SPONGE, 280.0, 4)
OX = -SPONGE
EL_TOP, EL_BOTTOM = (8.0, 28.0)
RELIEF = 30.0


def topo(x):
    """Surface elevation as depth (z positive down; a hill is negative)."""
    x = np.asarray(x, float)
    return -RELIEF * (
        0.75 * np.exp(-(((x - 190.0) / 130.0) ** 2))
        + 0.35 * np.exp(-(((x - 380.0) / 90.0) ** 2))
    )


size_field = MeshSizeField.graded_by_depth(EL_TOP, EL_BOTTOM, -RELIEF, DEPTH)
xs = np.linspace(OX, OX + WIDTH, round(WIDTH / EL_TOP) + 1)
fracs = layer_fractions(size_field, -RELIEF, DEPTH, (LINE / 2.0,))
zt = topo(xs)
zz = zt[:, None] + fracs[None, :] * (DEPTH - zt[:, None])
verts = np.stack([np.repeat(xs, zz.shape[1]), zz.ravel()], axis=1)
ncol, nlay1 = zz.shape
nid = lambda i, j: i * nlay1 + j
i, j = np.meshgrid(np.arange(ncol - 1), np.arange(nlay1 - 1), indexing="ij")
i, j = (i.ravel(), j.ravel())
quads = np.column_stack([nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)])
mesh = SpectralMesh2D.from_quads(verts, quads, DEGREE)
print(
    f"""mesh: {mesh.n_elements} quads (degree {DEGREE}), {mesh.n_nodes} GLL nodes | relief {-mesh.coords[:, 1].min():.0f} m above datum"""
)
DH, OZ = (2.0, -RELIEF - 6.0)
NZ, NX = (int((DEPTH - OZ) / DH) + 1, int(WIDTH / DH) + 1)
NZ_SHOW = int((SECTION_Z - OZ) / DH) + 1
space_phy = swit.ModelSpace(
    n=(NZ, NX), d=(DH, DH), o=(OZ, OX), fields=["vp", "vs", "ro", "qp", "qs"]
)
VS_LAYERS = np.array([200.0, 270.0, 350.0, 440.0, 550.0, 680.0, 850.0])
SOFT_LENS = (150.0, 25.0, 55.0, 8.0, 260.0)
STIFF_BLOCK = (380.0, 18.0, 45.0, 7.0, 640.0)
DEEP_LENS = (250.0, 47.0, 100.0, 11.0, 480.0)
BODIES = (
    ("soft lens", SOFT_LENS),
    ("stiff block", STIFF_BLOCK),
    ("deep lens", DEEP_LENS),
)
BLEND = 2.0


def interfaces(x):
    """Depth below terrain (m) of each layer base — curved, never crossing."""
    x = np.asarray(x, float)
    return [
        6.0 + 1.5 * np.sin(2 * np.pi * x / 180.0),
        13.0 + 2.0 * np.sin(2 * np.pi * x / 250.0 + 0.5),
        21.0 + 3.0 * np.sin(2 * np.pi * x / 350.0 + 1.0),
        31.0 + 5.0 * np.exp(-(((x - 280.0) / 105.0) ** 2)) + 0.008 * x,
        42.0 + 0.012 * x,
        54.0 + 0.016 * x,
    ]


def qs_profile(d):
    """Smooth attenuation with depth: lossy weathered zone, cleaner rock."""
    return np.minimum(20.0 + 1.1 * d, 80.0)


zg, xg = np.meshgrid(space_phy.z, space_phy.x, indexing="ij")
d = np.maximum(zg - topo(xg), 0.0)
blend = lambda a, b, w: a * (1.0 - w) + b * w
vs_bg = np.full_like(d, VS_LAYERS[0])
for k, zi in enumerate(interfaces(space_phy.x)):
    vs_bg = blend(
        vs_bg, VS_LAYERS[k + 1], 0.5 * (1.0 + np.tanh((d - zi[None, :]) / BLEND))
    )
vs = vs_bg.copy()
for _, (cx, cd, rx, rd, v) in BODIES:
    r = np.sqrt(((xg - cx) / rx) ** 2 + ((d - cd) / rd) ** 2)
    vs = blend(vs, v, 0.5 * (1.0 - np.tanh((r - 1.0) / 0.2)))
QS = qs_profile(d).astype(np.float32)
QP = 2.0 * QS
to_model = lambda v: np.stack([1.9 * v, v, 1700.0 + 0.16 * v, QP, QS])
m_obs = space_phy.to_tensor(to_model(vs))
m_int = space_phy.to_tensor(to_model(vs_bg))
NT, DT = (1000, 0.0004) if SMOKE else (6250, 0.0004)
F0 = 6.0
src_x = np.linspace(60.0, 440.0, 8)
rec_x = np.arange(25.0, 475.0 + 1e-09, 10.0)
acq = swit.Acquisition(
    src_coord=np.stack([topo(src_x) + 2.0, src_x], axis=1),
    rec_coord=np.stack([topo(rec_x) + 2.0, rec_x], axis=1),
    nt=NT,
    dt=DT,
    wavelet=ricker(f0=F0, nt=NT, dt=DT, amp0=10000000000.0),
    src_comp="fz",
    rec_comp=("vz", "vx"),
)
F = SEMViscoElasticPropagator2D(
    space_phy,
    acq,
    mesh=mesh,
    f_ref=F0,
    n_sls=3,
    freq_band=(1.5, 25.0),
    sponge_width=SPONGE,
    sponge_strength=800.0,
    sponge_include_top=False,
    checkpoint_segments="auto",
)
active = F.active_mask
print(
    f"""chain: {tuple(F.domain.shape)} -> {tuple(F.range.shape)} | {int(active.sum())}/{active.numel()} grid cells inside the mesh"""
)


def simulate_all(m):
    """COLLECTIVE: each rank models its shard, one all-reduce gathers."""
    d_all = torch.zeros(
        F.range.shape, device=swit.runtime.get_device(), dtype=swit.runtime.get_dtype()
    )
    mine = distributed.shard_shots(acq.nsrc)
    if mine:
        d_all[:, mine] = F.simulate(m, shot_idxs=mine)
    distributed.all_reduce_(d_all)
    return d_all


t0 = time.perf_counter()
d_obs = simulate_all(m_obs)
print(
    f"""d_obs {tuple(d_obs.shape)} in {time.perf_counter() - t0:.1f} s, max |vz| = {d_obs[0].abs().max():.3e}"""
)
air = (zg < topo(xg))[:NZ_SHOW]


def shown(a):
    """Crop a ``(nz, nx)`` field to the section and blank the air."""
    a = np.asarray(a)[:NZ_SHOW].copy()
    a[air] = np.nan
    return a


space_opt = swit.ModelSpace(n=(NZ, NX), d=(DH, DH), o=(OZ, OX), fields=["vs"])


class VsOnlyMap(Map):
    """``[vs] -> [vp, vs, ro, qp, qs]`` with ``Q`` fixed and known."""

    linearity = "nonlinear"

    def __init__(self, domain, range, qp, qs, label=None):
        super().__init__(domain, range, label=label)
        self.register_buffer("qp", qp)
        self.register_buffer("qs", qs)

    def forward(self, m, **kw):
        v = m[0]
        return torch.stack([1.9 * v, v, 1700.0 + 0.16 * v, self.qp, self.qs])


M = VsOnlyMap(
    space_opt, space_phy, m_obs[3].clone(), m_obs[4].clone(), label="vs (+ fixed Q)"
)
ramp = np.clip((space_phy.z - float(topo(space_phy.x).min())) / SECTION_Z, 0.0, 1.0)
w = np.tile(ramp[:, None], (1, NX))[None] * active.cpu().numpy()[None]
P = preconditioners.mask(
    space_opt, torch.as_tensor(w, dtype=m_int.dtype)
) @ preconditioners.smoothing(space_opt, 6.0)
x0 = torch.log(space_opt.to_tensor(vs_bg[np.newaxis]))
M_chain = [Log(space_opt).inverse(), M]
prob = swit.Problem(
    F,
    d_obs,
    x0,
    misfit_fn=swit.misfits.L2,
    map=M_chain,
    preconditioner=P,
    label="viscoelastic_topo",
)
result = swit.minimize(
    prob,
    method="plbfgs",
    bounds=(np.log(150.0), np.log(1000.0)),
    niter_max=2 if SMOKE else 15,
    grad_scale=0.03,
    lbfgs_memory=5,
)
save_inversion(
    out, prob, result, m_obs, d_obs, bounds=(np.log(150.0), np.log(1000.0)), m_mask=w
)
vs_fwi = torch.exp(result.m)[0].detach().cpu().numpy()
J = result.J_history
print(
    f"""converged={result.success} niter={result.niter}  J: {J[0]:.3e} -> {J[-1]:.3e}"""
)
d_fwi = simulate_all(space_phy.to_tensor(to_model(vs_fwi)))
score = active.cpu().numpy() & (d < 50.0) & (xg >= 25.0) & (xg <= 475.0)
rms = lambda a: float(np.sqrt(np.mean((a - vs)[score] ** 2)))
if is_main:
    print(f"""vs RMS (mesh, top 50 m): {rms(vs_bg):7.1f} -> {rms(vs_fwi):7.1f}""")
    zzc, xxc = (zg, xg)
    for name, (cx, cd, rx, rd, _) in BODIES:
        m = ((xxc - cx) / rx) ** 2 + ((d - cd) / rd) ** 2 <= 1.0
        e0 = np.sqrt(np.mean((vs_bg - vs)[m] ** 2))
        e1 = np.sqrt(np.mean((vs_fwi - vs)[m] ** 2))
        print(f"""  {name:12s} RMS: {e0:7.1f} -> {e1:7.1f}""")
if is_main:
    swit.io.write(out / "m_fwi.h5", space_phy, space_phy.to_tensor(to_model(vs_fwi)))
distributed.barrier()
distributed.teardown()
