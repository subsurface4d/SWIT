"""19_timelapse: compute and save results; use 05_plot.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


import common as C
import numpy as np
import swit

is_main = C.init()
vp_bl, ro_bl = (C.load_crop("Vp"), C.load_crop("Ro"))
vp_ml, ro_ml = (C.load_crop("Vp", "Monitor"), C.load_crop("Ro", "Monitor"))
NZ, NY, NX = vp_bl.shape
space_phy, space_opt = C.spaces(vp_bl.shape)
print(
    f"""model {NZ}x{NY}x{NX} @ ({C.DZ},{C.DY},{C.DX}) m -> {NZ * C.DZ:.0f} x {NY * C.DY:.0f} x {NX * C.DX:.0f} m (z,y,x)"""
)
water = C.water_mask(vp_bl)
vp_int, ro_int = C.smooth_start(vp_bl, ro_bl, water)
m_obs_bl = space_phy.to_tensor(np.stack([vp_bl, ro_bl]))
m_obs_ml = space_phy.to_tensor(np.stack([vp_ml, ro_ml]))
m_int = space_phy.to_tensor(np.stack([vp_int, ro_int]))
dvp = vp_ml - vp_bl
sub = ~water
print(
    f"""true 4D signal: vp change {dvp[sub].min():+.1f} .. {dvp[sub].max():+.1f} m/s, {100 * (np.abs(dvp[sub]) > 1).mean():.1f}% of the sub-sea volume affected"""
)
acq = C.acquisition()
F = C.propagator(space_phy, acq)
nsrc = acq.nsrc
print(
    f"""{nsrc} shots at z={C.SRC_Z:.0f} m, {acq.rec_coord.shape[0]} hydrophones at z={C.REC_Z:.0f} m, F.range {tuple(F.range.shape)}"""
)
d_obs_bl = C.simulate_all(F, m_obs_bl, nsrc)
d_obs_ml = C.simulate_all(F, m_obs_ml, nsrc)
print(f"""d_obs_bl {tuple(d_obs_bl.shape)}, max |pr| = {d_obs_bl.abs().max():.3e}""")
print(
    f"""4D data residual: ||d_obs_ml - d_obs_bl|| / ||d_obs_bl|| = {float((d_obs_ml - d_obs_bl).norm() / d_obs_bl.norm()):.3%}"""
)
if is_main:
    swit.io.write(C.OUT / "m_obs_bl.h5", space_phy, m_obs_bl)
    swit.io.write(C.OUT / "m_obs_ml.h5", space_phy, m_obs_ml)
    swit.io.write(C.OUT / "m_int.h5", space_phy, m_int)
    swit.io.write(C.OUT / "d_obs_bl.h5", F.range, d_obs_bl)
    swit.io.write(C.OUT / "d_obs_ml.h5", F.range, d_obs_ml)
    print(
        f"""wrote {C.OUT}/: m_obs_bl.h5, m_obs_ml.h5, m_int.h5, d_obs_bl.h5, d_obs_ml.h5"""
    )
C.finish()
