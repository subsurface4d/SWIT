"""10_joint_physics: compute and save results; use 02_plot.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    save_inversion,
)
import numpy as np
import swit
import torch
from swit.core import runtime

runtime.set_dtype("float32")
runtime.set_device()
runtime.set_seed(0)
device, dtype = (runtime.get_device(), runtime.get_dtype())
print(
    f"""swit {swit.__version__} | torch {torch.__version__} | dtype {dtype} | device {device}"""
)

out = Path("outputs")
out.mkdir(exist_ok=True)
from scipy.ndimage import gaussian_filter
from swit.models import build_gaussian_anomaly, build_layered_model
from swit.signals.wavelets import ricker

NZ, NX, DH = (100, 200, 10.0)
NSRC, SRC_X0, SRC_DX, SRC_Z = (8, 100.0, 240.0, 900.0)
NREC, REC_X0, REC_DX, REC_Z = (100, 10.0, 20.0, 10.0)
NT, DT = (1500, 0.001)
F0 = 10.0
SMOOTH_M = 120.0
VP_MIN, VP_MAX = (1300.0, 3000.0)
RO_MIN, RO_MAX = (1700.0, 2600.0)
NSTATION, STATION_DX = (41, 50.0)
NITER = 20
ANOMALIES = [
    ((500.0, 300.0), (120.0, 60.0), +300.0, +150.0),
    ((1500.0, 300.0), (120.0, 60.0), -250.0, -120.0),
    ((800.0, 650.0), (150.0, 80.0), -300.0, -150.0),
    ((1250.0, 650.0), (150.0, 80.0), +350.0, +180.0),
]
space = swit.ModelSpace(n=(NZ, NX), d=(DH, DH), fields=["vp", "ro"])
vp = build_layered_model(
    nx=NX,
    nz=NZ,
    dh=DH,
    depths=[250.0, 500.0, 750.0],
    velocities=[1500.0, 1800.0, 2200.0, 2600.0],
)
ro = build_layered_model(
    nx=NX,
    nz=NZ,
    dh=DH,
    depths=[250.0, 500.0, 750.0],
    velocities=[1900.0, 2000.0, 2150.0, 2300.0],
)
m_bg_np = np.stack([vp, ro]).astype(np.float32)
for center, sigmas, d_vp, d_ro in ANOMALIES:
    vp = build_gaussian_anomaly(vp, DH, center=center, sigmas=sigmas, amplitude=d_vp)
    ro = build_gaussian_anomaly(ro, DH, center=center, sigmas=sigmas, amplitude=d_ro)
m_obs_np = np.stack([vp, ro]).astype(np.float32)
m_int_np = gaussian_filter(m_obs_np, sigma=(0, SMOOTH_M / DH, SMOOTH_M / DH))
m_int_np = m_int_np.astype(np.float32)
m_obs = space.to_tensor(m_obs_np)
m_int = space.to_tensor(m_int_np)
m_bg = space.to_tensor(m_bg_np)
lb = torch.tensor([VP_MIN, RO_MIN]).view(2, 1, 1).expand(space.shape)
ub = torch.tensor([VP_MAX, RO_MAX]).view(2, 1, 1).expand(space.shape)
acq = swit.Acquisition.regular_2d(
    nsrc=NSRC,
    src_x0=SRC_X0,
    src_dx=SRC_DX,
    src_z=SRC_Z,
    nrec=NREC,
    rec_x0=REC_X0,
    rec_dx=REC_DX,
    rec_z=REC_Z,
    nt=NT,
    dt=DT,
    wavelet=ricker(f0=F0, nt=NT, dt=DT, amp0=100.0),
)
F_wave = swit.physics.AcousticPropagator(space, acq, npml=20, f0=F0, tasks_parallel=8)
stations = np.stack([np.zeros(NSTATION), np.arange(NSTATION) * STATION_DX], axis=1)
F_grav = swit.physics.GravityPropagator.from_stations(
    space, stations, options={"units": "mGal"}
)
d_obs = F_wave.simulate(m_obs)
g_obs = F_grav(m_obs).detach()
print(
    f"""d_obs {tuple(d_obs.shape)}, g_obs {tuple(g_obs.shape)} [{float(g_obs.min()):.2f}, {float(g_obs.max()):.2f}] mGal"""
)
mopt = dict(niter_max=NITER, grad_scale=20.0, bounds=(lb, ub))
p_wave = swit.Problem(F_wave, d_obs, m_int, misfit_fn=swit.misfits.L2, label="waveform")
r_fwi = swit.minimize(p_wave, method="lbfgs", **mopt)
save_inversion(out / "waveform", p_wave, r_fwi, m_obs, d_obs, bounds=mopt["bounds"])
m_fwi = r_fwi.m.detach()
print(
    f"""waveform-only: niter={r_fwi.niter} J: {r_fwi.J_history[0]:.3e} -> {r_fwi.J_history[-1]:.3e}"""
)
GRAV_RATIO = 1.0
p_grav = swit.Problem(F_grav, g_obs, m_int, misfit_fn=swit.misfits.L2, label="gravity")
_, g_w = p_wave.value_and_grad(m_int, include_reg=False, preconditioned=False)
_, g_g = p_grav.value_and_grad(m_int, include_reg=False, preconditioned=False)
w_grav = GRAV_RATIO * float(g_w[1].abs().max() / g_g[1].abs().max())
print(f"""measured weight for the gravity term: {w_grav:.3e}""")
joint = swit.JointProblem([p_wave, p_grav], weights=[1.0, w_grav])
r_joint = swit.minimize(joint, method="lbfgs", **mopt)
save_inversion(
    out / "joint_waveform", p_wave, r_joint, m_obs, d_obs, bounds=mopt["bounds"]
)
save_inversion(
    out / "joint_gravity", p_grav, r_joint, m_obs, g_obs, bounds=mopt["bounds"]
)
m_fwi_joint = r_joint.m.detach()
print(
    f"""joint: niter={r_joint.niter} J: {r_joint.J_history[0]:.3e} -> {r_joint.J_history[-1]:.3e}"""
)
x_st = stations[:, 1]
x_cell = space.o[1] + np.arange(NX) * DH
MODELS = [("observed", m_obs), ("initial", m_int), ("FWI only", m_fwi), ("joint", m_fwi_joint)]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
g_bg = F_grav(m_bg).detach().cpu().numpy()
g = {label: F_grav(m).detach().cpu().numpy() for label, m in MODELS}
mass = {
    label: float(DH) * (m[1] - m_bg[1]).sum(0).detach().cpu().numpy()
    for label, m in MODELS
}
for (label, _), color in zip(MODELS, COLORS, strict=True):
    style = dict(
        name=label,
        legendgroup=label,
        line_color=color,
        mode="lines+markers",
        marker_size=4,
    )
for label in ("initial", "FWI only", "joint"):
    r = g[label] - g["observed"]
    print(
        f"""gravity residual {label:9s}: max|r| {np.abs(r).max():.4f} mGal, rms {np.sqrt((r**2).mean()):.4f} mGal (observed anomaly ptp {np.ptp(g["observed"] - g_bg):.4f} mGal)"""
    )
swit.io.write(out / "m_fwi.h5", space, m_fwi)
swit.io.write(out / "m_fwi_joint.h5", space, m_fwi_joint)
