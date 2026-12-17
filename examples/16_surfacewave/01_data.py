"""16_surfacewave: compute and save results; use 06_plot_all.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


import time
import common as C
import swit

DEVICE = C.init()
space_phy = C.model_space()
vs_true = C.true_vs(space_phy)
m_obs = space_phy.to_tensor(C.stack(vs_true))
vs0 = C.start_vs(space_phy)
print("layer   top(m)   vs_layer   vs_start(z)")
for i in range(C.NLAYER):
    print(
        f"""  {i}    {C.TOPS[i]:5.1f}    {C.VS_LAYERS[i]:7.1f}   {float(C.background_vs(C.TOPS[i])):8.1f}"""
    )
for name, (cx, cz, _, _, v) in C.BODIES:
    print(f"""{name:>12}: vs = {v:.0f} m/s at x = {cx:.0f} m, z = {cz:.0f} m""")
print(f"""true vs range: {vs_true.min():.0f}-{vs_true.max():.0f} m/s""")
acq = C.acquisition()
F = C.propagator(space_phy, acq)
t0 = time.perf_counter()
d_obs = C.simulate_all(F, acq, m_obs)
print(
    f"""modelled {acq.nsrc} shots x {acq.nrec} receivers in {time.perf_counter() - t0:.1f} s"""
)
C.save("01_data", d_obs=d_obs.cpu().numpy(), vs_true=vs_true, vs0=vs0)
shots = [0, acq.nsrc // 2, acq.nsrc - 1]
if C.is_main():
    swit.io.write(C.OUT / "01_data" / "m_obs.h5", space_phy, m_obs)
    swit.io.write(C.OUT / "01_data" / "m_int.h5", space_phy, space_phy.to_tensor(C.stack(vs0)))
    swit.io.write(C.OUT / "01_data" / "d_obs.h5", F.range, d_obs)
C.finish()
