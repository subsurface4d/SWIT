"""04_multiscale: compute and save results; use 02_plot.py for figures."""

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
from swit import Acquisition, ModelSpace, Problem, io, minimize, runtime
from swit.problem.misfits import L2
from swit.problem import preconditioners, regularizers
from swit.problem.preprocessors import TraceNormalizer, TraceWeighter
from swit.models.grid import GridMap
from swit.physics import ScalarPropagator
from swit.signals.wavelets import ricker
from swit.signals.filtering import bandpass
from swit.signals.masks import build_trace_weights

runtime.set_seed(42)
runtime.set_device(None)
runtime.set_dtype("float32")
runtime.set_logger("ERROR")
print(f"""device={runtime.get_device()}, dtype={runtime.get_dtype()}""")
out = Path("outputs")
out.mkdir(exist_ok=True)
MODEL_NPY = Path("../models/Marmousi2/Marmousi-Vp-1361x281-12.5m.npy")
NZ, NX, DH = (141, 680, 25.0)
WATER_VP, WATER_DEPTH = (1500.0, 450.0)
NSRC, SRC_X0, SRC_DX, SRC_Z = (34, 400.0, 500.0, 25.0)
NREC, REC_X0, REC_DX, REC_Z = (340, 25.0, 50.0, 25.0)
NT, DT = (3000, 0.002)
F0, A0 = (4.0, 100.0)
SMOOTH_M = 400.0
VP_MIN, VP_MAX = (1000.0, 4800.0)
SMOOTHER = [10.0, 40.0]
REG_RATIO = 0.01
NITER = 10
DH_C = 50.0
STAGES = [
    ("2-6 Hz / near", (2.0, 6.0), 4000.0, 3.0),
    ("2-10 Hz / mid", (2.0, 10.0), 9000.0, 4.5),
    ("full band", None, None, None),
]
OFFSET_TAPER = 500.0
TIME_TAPER = 0.3
NORM_METHOD = "rms"
space_phy = ModelSpace(n=(NZ, NX), d=(DH, DH), fields=["vp"])
vp = read_array(MODEL_NPY)
m_obs_np = np.ascontiguousarray(vp[::2, ::2].T, dtype=np.float32)[:, :NX]
assert m_obs_np.shape == (NZ, NX), m_obs_np.shape
m_int_np = gaussian_filter(m_obs_np, sigma=SMOOTH_M / DH).astype(np.float32)
n_water = int(WATER_DEPTH / DH)
m_int_np[:n_water] = WATER_VP
m_mask_np = np.ones_like(m_obs_np)
m_mask_np[:n_water] = 0.0
m_obs_np = m_obs_np[np.newaxis]
m_int_np = m_int_np[np.newaxis]
m_mask_np = m_mask_np[np.newaxis]
m_obs = space_phy.to_tensor(m_obs_np)
m_int_phy = space_phy.to_tensor(m_int_np)
m_mask_phy = space_phy.to_tensor(m_mask_np)
acq = Acquisition.regular_2d(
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
    wavelet=ricker(f0=F0, nt=NT, dt=DT, amp0=A0),
)
F = ScalarPropagator(space_phy, acq, npml=20, f0=F0, tasks_parallel=6)
offsets = acq.rec_coord[None, :, -1] - acq.src_coord[:, None, -1]
d_obs = F.simulate(m_obs)
print(f"""d_obs {tuple(d_obs.shape)}  # (ncomp, nsrc, nrec, nt)""")
stage_inputs = {}
stage_masks = {}
for label, band, off_max, t_max in STAGES:
    if band is None:
        acq_s, d_s = (acq, d_obs)
    else:
        fmin, fmax = band
        w_bp = bandpass(np.asarray(acq.wavelet), DT, fmin, fmax, axis=-1)
        d_bp = bandpass(d_obs.cpu().numpy(), DT, fmin, fmax, axis=-1)
        acq_s = acq.replace(wavelet=w_bp)
        d_s = torch.as_tensor(d_bp, dtype=d_obs.dtype, device=d_obs.device)
    preprocessor = []
    if off_max is not None or t_max is not None:
        w = build_trace_weights(
            offsets=offsets,
            max_offset=off_max,
            offset_taper=OFFSET_TAPER,
            time_window=(0.0, t_max) if t_max is not None else None,
            nt=NT,
            dt=DT,
            taper_win=TIME_TAPER,
        )
        if w.ndim == 3:
            w = w[np.newaxis]
        w = w.astype(np.float32)
        preprocessor.append(TraceWeighter(F.range, w, label=f"""window {label}"""))
    preprocessor.append(TraceNormalizer(F.range, method=NORM_METHOD))
    stage_masks[label] = next(
        (op.w for op in preprocessor if isinstance(op, TraceWeighter)), None
    )
    stage_inputs[label] = (acq_s, d_s, preprocessor)
space_opt = ModelSpace(n=(NZ // 2 + 1, NX // 2), d=(DH_C, DH_C), fields=["vp"])
M = GridMap(space_opt, space_phy)
m_int_opt = space_opt.to_tensor(m_int_np[:, ::2, ::2])
m_mask_opt = space_opt.to_tensor(m_mask_np[:, ::2, ::2])
S = preconditioners.smoothing(space_opt, sigma=SMOOTHER)
T = preconditioners.mask(space_opt, m_mask_opt)
P = T @ S
R = regularizers.Tikhonov(space_phy, order=1)
print(
    f"""parameter space {tuple(space_opt.shape)} -> physics space {tuple(space_phy.shape)}"""
)
m = m_int_opt
histories, stage_models = ({}, {})
for label, (acq_s, d_s, preprocessor) in stage_inputs.items():
    print(f"""--- stage {label} ---""")
    F_s = ScalarPropagator(space_phy, acq_s, npml=20, f0=F0, tasks_parallel=6)
    prob = Problem(
        F_s,
        d_s,
        m,
        misfit_fn=L2,
        map=M,
        regularizer=R,
        preconditioner=P,
        preprocessor=preprocessor,
    )
    result = minimize(
        prob,
        method="plbfgs",
        reg_target_ratio=REG_RATIO,
        niter_max=NITER,
        grad_scale=40.0,
        lbfgs_memory=5,
        bounds=(VP_MIN, VP_MAX),
    )
    save_inversion(
        out / label,
        prob,
        result,
        m_obs,
        d_s,
        bounds=(VP_MIN, VP_MAX),
        m_mask=m_mask_opt,
        d_mask=stage_masks[label],
    )
    m = result.m
    histories[label], stage_models[label] = (result.J_history, m)
    print(
        f"""stage {label}: niter={result.niter} J: {result.J_history[0]:.3e} -> {result.J_history[-1]:.3e}"""
    )
m_fwi = M(m)
d_fwi = F.simulate(m_fwi)
io.write(out / "m_fwi.h5", space_phy, m_fwi)
