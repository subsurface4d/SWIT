"""16_surfacewave: compute and save results; use 06_plot_all.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    save_inversion,
)
import time
import common as C
import numpy as np
import torch
import swit
from swit.physics import DispersionPropagator
from swit.signals import dispersion

DEVICE = C.init()
data = C.load("01_data")
gathers = data["d_obs"][0]
space_phy = C.model_space()
F = DispersionPropagator(C.THICKNESS, (1.0 / C.F_INV)[::-1].copy())
space_opt = F.domain
m_int = torch.as_tensor(C.start_stack(), device=DEVICE)
lo, hi, keep = C.stack_bounds(m_int)
LM = C.layered_map(space_phy)
ISHOW = len(C.SRC_X) // 2
t0 = time.perf_counter()
curves, columns, panels = ([], [], [])
for isrc, sx in enumerate(C.SRC_X):
    offsets = C.REC_X - sx
    sel = (np.abs(offsets) >= C.APERTURE["dist_min"]) & (
        np.abs(offsets) <= C.APERTURE["dist_max"]
    )
    fv, f_ax, v_ax = dispersion.dispersion_image(
        gathers[isrc][sel], dt=C.DT, offsets=offsets[sel], **C.SCAN, **C.BAND
    )
    pick = dispersion.pick_dispersion_curve(fv, f_ax, v_ax, smooth=5)
    c_obs = np.interp(C.F_INV, f_ax, pick)
    panels.append(fv)
    curves.append(c_obs)
    P = swit.preconditioners.mask(space_opt, keep)
    prob = swit.Problem(
        F,
        torch.as_tensor(c_obs[::-1].copy(), device=DEVICE)[None],
        m_int,
        preconditioner=P,
        label=f"""1-D window x={sx:.0f} m""",
    )
    res = swit.minimize(
        prob, method="lbfgs", niter_max=30, bounds=(lo, hi), verbose=False
    )
    save_inversion(
        C.OUT / f"""masw_{isrc:02d}""",
        prob,
        res,
        space_phy.to_tensor(C.stack(data["vs_true"])),
        torch.as_tensor(c_obs[::-1].copy(), device=DEVICE)[None],
        bounds=(lo, hi),
        m_mask=keep,
        obs_space=space_phy,
    )
    columns.append(LM.profile(res.m)[1].detach().cpu().numpy())
    print(
        f"""  x = {sx:6.1f} m: J {res.J_history[0]:.2e} -> {res.J_history[-1]:.2e}  ({res.niter} its)"""
    )
print(f"""{len(C.SRC_X)} windows inverted in {time.perf_counter() - t0:.1f} s""")
cols = np.stack(columns, axis=1)
vs_pseudo = np.stack([np.interp(space_phy.x, C.SRC_X, cols[iz]) for iz in range(space_phy.nz)])
vs_true, vs0 = (data["vs_true"], data["vs0"])
zone = C.sensitivity_zone(space_phy)
rms = lambda a: float(np.sqrt(np.mean((a - vs_true)[zone] ** 2)))
print(
    f"""\nvs RMS in the sensitivity zone: start {rms(vs0):.1f} -> {rms(vs_pseudo):.1f}"""
)
C.save(
    "02_masw",
    vs=vs_pseudo,
    columns=cols,
    curves=np.stack(curves),
    f=C.F_INV,
    src_x=C.SRC_X,
)
TSHOW = 0.8
nt_show = int(TSHOW / C.DT)
C.finish()
