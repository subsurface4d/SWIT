"Synthesize the inputs for the CLI conventional-FWI example."

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    read_array,
    write_array,
)
import numpy as np
from scipy.ndimage import gaussian_filter

MODEL_NPY = Path("../models/Marmousi2/Marmousi-Vp-1361x281-12.5m.npy")
NZ, NX, DH = (141, 240, 25.0)
WATER_VP, WATER_DEPTH = (1500.0, 450.0)
NSRC, SRC_X0, SRC_DX, SRC_Z = (12, 400.0, 500.0, 25.0)
NREC, REC_X0, REC_DX, REC_Z = (120, 25.0, 50.0, 25.0)
NT, DT = (3000, 0.002)
F0 = 4.0
A0 = 100.0
SMOOTH_M = 400.0
VP_MIN, VP_MAX = (1000.0, 4800.0)


def build_models() -> tuple[np.ndarray, np.ndarray]:
    """True Marmousi2 vp on the 25 m grid and a smooth initial model."""
    vp = read_array(MODEL_NPY)
    m_obs = np.ascontiguousarray(vp[::2, ::2].T, dtype=np.float32)
    m_obs = m_obs[:, :NX]
    assert m_obs.shape == (NZ, NX), m_obs.shape
    m_int = gaussian_filter(m_obs, sigma=SMOOTH_M / DH).astype(np.float32)
    n_water = int(WATER_DEPTH / DH)
    m_int[:n_water] = WATER_VP
    return (m_obs[np.newaxis], m_int[np.newaxis])


def main() -> None:
    import torch
    import swit
    from swit.io.hdf5 import write_acquisition
    from swit.signals import wavelets

    out = Path("./inputs")
    out.mkdir(exist_ok=True)
    space = swit.ModelSpace(n=(NZ, NX), d=(DH, DH), fields=["vp"])
    m_obs_np, m_int_np = build_models()
    m_obs = space.to_tensor(m_obs_np)
    m_int = space.to_tensor(m_int_np)
    swit.io.write(out / "m_obs.h5", space, m_obs)
    swit.io.write(out / "m_int.h5", space, m_int)
    swit.io.write(out / "m_lb.h5", space, torch.full_like(m_int, VP_MIN))
    swit.io.write(out / "m_up.h5", space, torch.full_like(m_int, VP_MAX))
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
        wavelet=wavelets.ricker(f0=F0, nt=NT, dt=DT, amp0=A0),
    )
    try:
        F = swit.physics.ScalarPropagator(space, acq, f0=F0)
    except ImportError as exc:
        raise SystemExit(f"""deepwave unavailable: {exc}""") from exc
    print(f"""modeling {NSRC} shots on a {NZ}x{NX} grid ...""")
    d_obs = F.simulate(m_obs)
    write_acquisition(out / "survey.h5", acq)
    swit.io.write(out / "d_obs.h5", F.range, d_obs)
    swit.io.write(out / "m_mask.h5", space, torch.ones_like(m_int))
    write_array(out / "d_mask.h5", torch.ones(NSRC, NREC))
    acq_6 = acq.replace(wavelet=wavelets.ricker(f0=6.0, nt=NT, dt=DT, amp0=A0))
    F_6 = swit.physics.ScalarPropagator(space, acq_6, f0=6.0)
    write_acquisition(out / "survey_6Hz.h5", acq_6)
    swit.io.write(out / "d_obs_6Hz.h5", F_6.range, F_6.simulate(m_obs))
    print(f"""wrote {out}/: m_obs, m_int, m_lb, m_up, survey, d_obs""")
    print("next: swit check config.yaml --task inversion")
    print("      swit run   config.yaml --task inversion")


if __name__ == "__main__":
    main()
