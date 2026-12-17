"""18_anisotropic: compute and save results; use 02_plot.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    read_array,
    save_inversion,
)
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
import swit
from swit.core import distributed, runtime
from swit.core.spaces import ModelSpace
from swit.operators import Bias, Log
from swit.physics.deepsem import SEMAnisotropicElasticPropagator2D
from swit.problem import preconditioners
from swit.signals.wavelets import ricker

runtime.set_dtype("float32")
runtime.set_device()
runtime.set_seed(0)
SMOKE = bool(int(os.environ.get("SWIT_SMOKE", "0")))
distributed.init(backend=os.environ.get("SWIT_BACKEND"))
is_main = distributed.is_main()
device, dtype = (runtime.get_device(), runtime.get_dtype())
print(
    f"""swit {swit.__version__} | torch {torch.__version__} | dtype {dtype} | device {device} | rank {distributed.rank()}/{distributed.world_size()}"""
)
HERE = Path(__file__).resolve().parent
out = HERE / "outputs"
out.mkdir(exist_ok=True)
VALHALL = HERE / "../models/Valhall"
FIELDS = ("vp", "vs", "ro", "epsilon", "delta")
DH = 25.0
VS_FLOOR = 300.0
SMOOTH_M = 250.0


def load(name):
    a = read_array(VALHALL / f"""Valhall-{name}-641-209-25m.npy""")
    return np.ascontiguousarray(a.T, dtype=np.float32)


vp_t, ro_t = (load("vp"), load("rho"))
eps_t, del_t = (load("epsilon"), load("delta"))
water = ro_t <= 1010.0
vs_t = np.maximum((vp_t - 1360.0) / 1.16, VS_FLOOR)
vs_t[water] = VS_FLOOR
nz, nx = vp_t.shape
space = ModelSpace(n=(nz, nx), d=(DH, DH), fields=list(FIELDS))
space_1f = ModelSpace(n=(nz, nx), d=(DH, DH), fields=["vp"])


def smooth(a):
    s = gaussian_filter(a, sigma=SMOOTH_M / DH).astype(np.float32)
    s[water] = a[water]
    return s


def pack(*fields):
    return space.to_tensor(np.stack(fields))


def const(vals):
    return space.to_tensor(
        np.tile(np.asarray(vals, np.float32)[:, None, None], (1, nz, nx))
    )


true_np = (vp_t, vs_t, ro_t, eps_t, del_t)
m_obs = pack(*true_np)
m_int = pack(*(smooth(a) for a in true_np))
n_water = int(water.sum(0).max())
print(
    f"""grid ({nz}, {nx}) @ {DH:.0f} m | vp {vp_t.min():.0f}..{vp_t.max():.0f} m/s | epsilon <= {eps_t.max():.2f}, delta <= {del_t.max():.2f} | water {n_water} samples (seabed ~{(n_water - 0.5) * DH:.0f} m)"""
)
F0 = 4.0
NT, DT = (1500, 0.001) if SMOKE else (5000, 0.001)
NSRC = 4 if SMOKE else 24
NREC = 577
SRC_Z, REC_Z = (6.0, 71.0)
M0 = 1000000000.0
acq = swit.Acquisition.regular_2d(
    nsrc=NSRC,
    src_x0=1000.0,
    src_dx=600.0 * 24 / NSRC,
    src_z=SRC_Z,
    nrec=NREC,
    rec_x0=700.0,
    rec_dx=25.0,
    rec_z=REC_Z,
    nt=NT,
    dt=DT,
    wavelet=ricker(f0=F0, nt=NT, dt=DT, amp0=1.0),
).replace(src_comp="mt", moment_tensor=M0 * np.eye(3), rec_comp=("vz", "vx"))
SEM_KW = {
    "degree": 4,
    "sponge_width": 600.0,
    "sponge_strength": 400.0,
    "sponge_include_top": False,
    "point_interp": "lagrange",
    "checkpoint_segments": "auto",
}
F = SEMAnisotropicElasticPropagator2D(space, acq, **SEM_KW).to(device)
ix = np.clip(np.round((F.mesh.coords[:, 0] - space.ox) / DH).astype(int), 0, nx - 1)
iz = np.clip(np.round((F.mesh.coords[:, 1] - space.oz) / DH).astype(int), 0, nz - 1)
print(f"""mesh: {F.mesh.n_elements} elements, degree {F.degree}""")
for name, vel in (("vp", vp_t), ("vs", vs_t)):
    print(
        f"""  vs. {name}: {F.mesh.check_quality(velocity=vel[iz, ix], f_max=2.5 * F0)}"""
    )


def simulate_all(m):
    d = torch.zeros(F.range.shape, device=device, dtype=dtype)
    mine = distributed.shard_shots(NSRC)
    if mine:
        d[:, mine] = F.simulate(m, shot_idxs=mine)
    distributed.all_reduce_(d)
    return d


d_obs = simulate_all(m_obs)
d_iso = simulate_all(pack(vp_t, vs_t, ro_t, *[np.zeros_like(eps_t)] * 2))
gap = float(((d_iso - d_obs) ** 2).sum() / (d_obs**2).sum())
print(
    f"""d_obs {tuple(d_obs.shape)} | anisotropy carries {gap:.1%} of the data energy"""
)
LO = (1200.0, 250.0, 900.0, -0.3, -0.3)
HI = (3800.0, 2600.0, 2600.0, 0.5, 0.5)
shift = const((0.0, 0.0, 0.0, 1.0, 1.0))
M = Bias(space, -shift) @ Log(space).inverse()


def to_x(m):
    return torch.log(m + shift)


lb, ub = (to_x(const(LO)), to_x(const(HI)))
live = space.to_tensor(np.tile((~water).astype(np.float32), (len(FIELDS), 1, 1)))
P = preconditioners.mask(space, live) @ preconditioners.depth_scaling(
    space, power=1.0, z0=REC_Z
)
NITER = 1 if SMOKE else 20
prob = swit.Problem(
    F, d_obs, to_x(m_int), misfit_fn=swit.misfits.L2, map=M, preconditioner=P
)
res = swit.minimize(
    prob, method="plbfgs", niter_max=NITER, grad_scale=0.03, bounds=(lb, ub)
)
save_inversion(out, prob, res, m_obs, d_obs, bounds=(lb, ub), m_mask=live)
print(f"""stop={res.stop_reason} niter={res.niter}""")
m_inv = M(res.m).detach()
if torch.cuda.is_available():
    print(f"""peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB""")
live_t = live > 0.5


def field_rmse(m, i):
    return float(((m[i] - m_obs[i])[live_t[i]] ** 2).mean().sqrt())


if is_main:
    hdr = f"""{"model":>14} | """ + " | ".join((f"""{f:>8}""" for f in FIELDS))
    print(hdr, "-" * len(hdr), sep="\n")
    for name, m in (("start (smooth)", m_int), ("inverted", m_inv)):
        cols = " | ".join((f"""{field_rmse(m, i):>8.3g}""" for i in range(len(FIELDS))))
        print(f"""{name:>14} | {cols}""")
amp = float((m_obs[0] - m_int[0]).abs().max())
for i, fname in ((3, "epsilon"), (4, "delta")):
    lim = float(np.abs(true_np[i]).max())
if is_main:
    swit.io.write(out / "m_inv.h5", space, m_inv)
distributed.barrier()
distributed.teardown()
