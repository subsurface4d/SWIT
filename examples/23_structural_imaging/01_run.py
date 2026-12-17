"""23_structural_imaging: compute and save results; use 02_plot.py for figures."""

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
from swit.operators import Operator
from swit.physics import ScalarBornPropagator
from swit.signals import wavelets

swit.runtime.set_seed(0)
HERE = Path(__file__).resolve().parent
NZ, NX, DH = (80, 120, 10.0)
space = swit.ModelSpace(n=(NZ, NX), d=(DH, DH), fields=["vp"])
z = np.arange(NZ) * DH
v_bg = np.repeat((1500.0 + 0.6 * z)[:, None], NX, axis=1).astype(np.float32)
refl = np.zeros((NZ, NX), dtype=np.float32)
for zr, amp in [(25, 120.0), (45, -150.0), (60, 100.0)]:
    refl[zr] = amp
dip_z = (35 + (np.arange(NX) * 0.06).astype(int)).clip(0, NZ - 1)
refl[dip_z, np.arange(NX)] = 140.0
m_bg = space.to_tensor(v_bg[None])
m_obs = space.to_tensor(refl[None])
NT, DT = (800, 0.001)
acq = swit.Acquisition.regular_2d(
    nsrc=6,
    src_x0=100.0,
    src_dx=180.0,
    src_z=10.0,
    nrec=NX,
    rec_x0=0.0,
    rec_dx=DH,
    rec_z=10.0,
    nt=NT,
    dt=DT,
    wavelet=wavelets.ricker(f0=12.0, nt=NT, dt=DT, amp0=100.0),
)


class BornImaging(Operator):
    """Born operator with a fixed background: dm -> scattered data."""

    linearity = "linear"

    def __init__(self, born, v_background):
        super().__init__(born.domain, born.range, label="Born(fixed bg)")
        self._born = born
        self._v = v_background

    def forward(self, dm, **kw):
        return self._born(dm, v=self._v, **kw)


try:
    born = ScalarBornPropagator(space, acq, npml=20)
except ImportError as exc:
    raise SystemExit(f"""deepwave unavailable: {exc}""") from exc
L = BornImaging(born, m_bg)
d_obs = L(m_obs)
rtm = L.T(d_obs)
Lr = L(rtm)
alpha = float((Lr * d_obs).sum() / (Lr * Lr).sum())
m_int = alpha * rtm
prob = swit.Problem(L, d_obs, misfit_fn=swit.misfits.L2)
res = swit.minimize(prob, m0=m_int, method="nlcg", niter_max=20)
save_inversion(HERE / "outputs", prob, res, m_obs, d_obs, m_int=m_int)
print(
    f"""LSRTM  niter={res.niter}  J {res.J_history[0]:.3e} -> {res.J_history[-1]:.3e}"""
)


def corr(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


img_rtm = rtm[0].cpu().numpy()
img_lsm = res.m[0].cpu().numpy()
print(
    f"""correlation with true reflectivity   RTM {corr(img_rtm, refl):.3f} -> LSRTM {corr(img_lsm, refl):.3f}"""
)
swit.io.write(HERE / "dm_lsrtm.h5", space, res.m)
