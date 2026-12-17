"""15_traveltime: compute and save results; use 05_plot_all.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    write_bundle,
    save_inversion,
)
import common as C
import numpy as np
import torch
import swit
from swit.problem.preprocessors import TraceNormalizer, TraceWeighter

DEVICE = C.init()
tomo = C.require("02_tomo")
wave = C.require("01_wave")
space_w = C.window_space()
m_obs_w = C.to_window(C.require("01_data")["m_obs"])
m_tomo_w = C.to_window(tomo["m"])
picks = wave["picks"]
NT_W = int(wave["nt"])
acq_w = C.waveform_acquisition(NT_W)
F_wave = swit.physics.ScalarPropagator(space_w, acq_w, npml=20, f0=C.F0_W)
d_obs = torch.as_tensor(wave["d_obs"], device=DEVICE, dtype=swit.runtime.get_dtype())
print(
    f"""window grid {space_w.n} at {C.DH_W:.0f} m | {acq_w.nsrc} OBN x {acq_w.nrec} shots | {NT_W} samples ({NT_W * C.DT_W:.1f} s)"""
)
win = C.first_break_window(picks, NT_W)
precond = swit.preconditioners.mask(
    space_w, C.water_mask(space_w)
) @ swit.preconditioners.smoothing(space_w, [800.0, 2000.0])
W = [
    TraceWeighter(F_wave.range, win, label="first-arrival window"),
    TraceNormalizer(F_wave.range, method="l2"),
]
prob = swit.Problem(
    F_wave,
    d_obs,
    m_tomo_w,
    misfit_fn=swit.misfits.CC,
    preprocessor=W,
    preconditioner=precond,
    nsrc_per_batch=4,
    label="first-arrival waveform",
)
res = swit.minimize(prob, method="lbfgs", niter_max=10, bounds=(1480.0, 8800.0))
save_inversion(
    C.OUT / "waveform",
    prob,
    res,
    m_obs_w,
    d_obs,
    bounds=(1480.0, 8800.0),
    m_mask=C.water_mask(space_w),
    d_mask=win,
)
print(
    f"""{res.niter} iterations ({res.stop_reason}), J {res.J_history[0]:.3e} -> {res.J_history[-1]:.3e}"""
)
illum_w = torch.as_tensor(C.illuminated_zone(space_w), device=DEVICE)
for tag, m in (("tomography", m_tomo_w), ("first-arrival FWI", res.m)):
    rms = float((m - m_obs_w)[illum_w].pow(2).mean().sqrt())
    print(f"""{tag:>18}: illuminated window vp RMS {rms:6.1f} m/s""")
if C.is_main():
    write_bundle(
        C.OUT / "03_fwi",
        m=res.m.detach().cpu().numpy(),
        J_history=np.asarray(res.J_history),
        win_x=(C.WIN_X0, C.WIN_X1),
    )
    print(f"""wrote {C.OUT}/03_fwi""")
C.finish()
