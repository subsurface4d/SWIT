"""15_traveltime: compute and save results; use 05_plot_all.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    write_bundle,
)
import common as C
import numpy as np
import torch
import swit
from swit.physics.eikonal import EikonalPropagator, backtrace_rays

DEVICE = C.init()
space = C.model_space()
m_obs = C.true_model(space)
m_int = C.start_model(space)
acq = C.acquisition()
print(f"""grid {space.n} at {space.dz:.0f} m | {acq.nsrc} OBN x {acq.nrec} shots""")
F = EikonalPropagator(space, acq)
d_obs_tt = F.simulate(m_obs)
d_int_tt = F.simulate(m_int)
print(
    f"""traveltimes {float(d_obs_tt.min()):.2f}-{float(d_obs_tt.max()):.2f} s | initial RMS misfit {float((d_int_tt - d_obs_tt).pow(2).mean().sqrt()) * 1000.0:.0f} ms"""
)
if C.is_main():
    write_bundle(
        C.OUT / "01_data",
        d_obs=d_obs_tt.cpu().numpy(),
        m_obs=m_obs.cpu().numpy(),
        m_int=m_int.cpu().numpy(),
    )
    print(f"""wrote {C.OUT}/01_data""")
space_w = C.window_space()
m_obs_w = C.to_window(m_obs.cpu().numpy())
picks = EikonalPropagator(space_w, C.acquisition(C.WIN_X0, C.WIN_X1)).simulate(m_obs_w)
picks = picks.cpu().numpy()
NT_W = C.record_length(picks)
acq_w = C.waveform_acquisition(NT_W)
F_wave = swit.physics.ScalarPropagator(space_w, acq_w, npml=20, f0=C.F0_W)
print(
    f"""window grid {space_w.n} at {C.DH_W:.0f} m | {acq_w.nsrc} OBN x {acq_w.nrec} shots | {NT_W} samples ({NT_W * C.DT_W:.1f} s)"""
)
d_obs = F_wave.simulate(m_obs_w, nsrc_per_batch=4)
print(f"""d_obs {tuple(d_obs.shape)}, max |p| = {float(d_obs.abs().max()):.3e}""")
if C.is_main():
    write_bundle(C.OUT / "01_wave", d_obs=d_obs.cpu().numpy(), picks=picks, nt=NT_W)
    print(f"""wrote {C.OUT}/01_wave""")
mid = acq.nsrc // 2
T_mid = F.traveltime_field(m_obs, shot_idxs=[mid])
src_rel = torch.as_tensor(acq.src_coord[[mid]] - np.array(space.o))
rec_rel = torch.as_tensor(acq.rec_coord - np.array(space.o))
rays = backtrace_rays(T_mid, (space.dz, space.dx), src_rel, rec_rel)
print(
    f"""OBN {mid}: deepest turning point {max((r[:, 0].max() for r in rays[0])) / 1000.0:.1f} km"""
)
shot_x = acq.rec_coord[:, 1] / 1000.0
resid = (d_int_tt - d_obs_tt).cpu().numpy() * 1000.0
win = C.first_break_window(picks, NT_W)
k = acq_w.nsrc // 2
C.finish()
