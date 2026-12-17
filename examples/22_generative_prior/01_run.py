"""22_generative_prior: compute and save results; use 02_plot.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    read_array,
    write_bundle,
    save_inversion,
)
import time
import numpy as np
import torch
from vae import PlumeWindow, VAEDecoderMap, load_vae, plume_ensemble
import swit
from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.models.rock import BatzleWangBrine, CO2RockPhysicsMap
from swit.operators.basic import Bias
from swit.operators.sampling import Pad, Restriction
from swit.problem import priors, regularizers
from swit.signals.wavelets import ricker
from swit.solver import bayes
from swit.solver.bayes import diagnostics

MAP_ITER = 45
HMC_CHAINS, HMC_WARMUP, HMC_DRAWS, HMC_STEPS = (2, 40, 120, 25)
runtime.set_dtype("float64")
runtime.set_device()
runtime.set_seed(22)
device, dtype = (runtime.get_device(), runtime.get_dtype())
print(f"""swit {swit.__version__} | torch {torch.__version__} | {dtype} | {device}""")
HERE = Path(__file__).resolve().parent
MODELS = HERE / "../models/Decatur-CO2"
out = HERE / "outputs"
out.mkdir(exist_ok=True)
vp_bl_full = read_array(MODELS / "vp_bl_nz346_nx401_5m.npy")
IZ0, IX0, NZ, NX = (208, 80, 112, 224)
d_grid = 5.0
space_phy = ModelSpace(
    n=(NZ, NX), d=(d_grid, d_grid), o=(IZ0 * d_grid, IX0 * d_grid), fields=["vp"]
)
vp_bl = np.ascontiguousarray(vp_bl_full[IZ0 : IZ0 + NZ, IX0 : IX0 + NX])
m_bl = space_phy.to_tensor(vp_bl[np.newaxis])
win = PlumeWindow.inside(space_phy, iz0=40, ix0=16, nz=32, nx=192)
space_plume = win.space(space_phy, fields=("sco2",))
print(
    f"""inversion grid {space_phy.n} @ {d_grid} m, z {space_phy.o[0]:.0f}-{space_phy.o[0] + (NZ - 1) * d_grid:.0f} m | plume window {space_plume.n} at z {space_plume.o[0]:.0f}-{space_plume.o[0] + 31 * d_grid:.0f} m"""
)
net, ckpt = load_vae(MODELS / "vae_co2_prior.pt")
hist = ckpt.get("history", [])
print(
    f"""loaded {net.latent_dim}-D prior from {MODELS.name}/vae_co2_prior.pt"""
    + (
        f""" (val RMSE {hist[-1]["val"]:.4f} after {len(hist)} epochs)"""
        if hist
        else ""
    )
)
s_true_np = plume_ensemble(1, nz=win.nz, nx=win.nx, dz=d_grid, dx=d_grid, seed=9999)[0]
with torch.no_grad():
    x = torch.as_tensor(s_true_np[None, None], dtype=torch.float32, device=device)
    net32 = net.float()
    s_reach = net32.decode(net32.encode(x)[0])[0, 0].cpu().numpy()
    prior_draws = net32.decode(torch.randn(4, net.latent_dim, device=device))
    prior_draws = prior_draws[:, 0].cpu().numpy()
reach = float(np.sqrt(((s_reach - s_true_np) ** 2).mean()))
print(f"""decoder reach: the best it can do on the truth is RMSE {reach:.4f}""")
TEMP, PRESSURE, SALINITY = (50.0, 14.0, 0.05)
K_MIN, RHO_MIN = (37.0, 2650.0)
vp_res = win.cut(vp_bl)
vs_res = vp_res / np.sqrt(3.0)
rho_res = 310.0 * vp_res**0.25
G_dry = rho_res * vs_res**2 / 1000000000.0
K_sat = rho_res * vp_res**2 / 1000000000.0 - 4.0 / 3.0 * G_dry
bw = BatzleWangBrine(TEMP, PRESSURE, SALINITY)
K_brine, rho_brine = (bw.bulk_modulus, bw.density * 1000.0)
phi = np.clip((RHO_MIN - rho_res) / (RHO_MIN - rho_brine), 0.05, 0.32)
K_dry = (
    K_MIN
    * (K_brine * K_MIN + K_brine * K_sat * phi - K_brine * K_sat - K_MIN * K_sat * phi)
    / (K_brine * K_MIN * phi + K_brine * K_MIN - K_brine * K_sat - K_MIN**2 * phi)
)
K_dry = np.clip(K_dry, 0.5, 0.95 * K_MIN)
as_t = lambda a: torch.as_tensor(a, dtype=dtype, device=device)
rock = CO2RockPhysicsMap(
    space_plume,
    temperature=TEMP,
    pressure=PRESSURE,
    salinity=SALINITY,
    K_dry=as_t(K_dry),
    G_dry=as_t(G_dry),
    K_min=K_MIN,
    Rho_min=RHO_MIN,
    phi=as_t(phi),
)
rho_co2, k_co2, _ = CO2RockPhysicsMap.co2_properties(PRESSURE, TEMP)
print(
    f"""brine K {K_brine:.2f} GPa rho {rho_brine:.0f} kg/m3 | CO2 K {k_co2:.3f} GPa rho {1000 * rho_co2:.0f} kg/m3 | porosity {phi.mean():.3f} | K_dry {K_dry.mean():.1f} GPa"""
)
vae_map = VAEDecoderMap(net, space_plume)
space_opt = vae_map.domain
sel_vp = Restriction(rock.range, [0], axis="field")
embed = Pad(sel_vp.range, win.pad)
add_bl = Bias(embed.range, m_bl)
M = add_bl @ embed @ sel_vp @ rock @ vae_map
M.range.check_space(space_phy)
print(f"""M: {M.domain.shape} -> {M.range.shape}  ({M.linearity})""")
s_true = space_plume.to_tensor(s_true_np[np.newaxis])
dvp_true = rock(s_true)[:1]
m_obs = m_bl + embed(dvp_true)
z0 = torch.zeros(net.latent_dim, dtype=dtype, device=device)
print(
    f"""true plume: max S_CO2 {float(s_true.max()):.2f} | dvp {float(dvp_true.min()):.0f}..{float(dvp_true.max()):.0f} m/s"""
)
f0, dt_s, nt = (45.0, 0.0003, 1600)
rec_z = np.linspace(1060.0, 1580.0, 40)
src_coord = np.array([[1320.0, 440.0]])
rec_coord = np.stack([rec_z, np.full_like(rec_z, 1480.0)], axis=1)
acq = Acquisition(
    src_coord=src_coord,
    rec_coord=rec_coord,
    nt=nt,
    dt=dt_s,
    wavelet=ricker(f0, nt, dt_s, amp0=100000.0),
    src_comp="pr",
    rec_comp=("pr",),
)
F = swit.physics.ScalarPropagator(space_phy, acq, free_surface=False, npml=20)
d_clean = F.simulate(m_obs)
noise = 0.15 * float(d_clean.std())
d_obs = d_clean + noise * torch.randn_like(d_clean)
d_syn_bl = F.simulate(m_bl)
print(
    f"""nsrc {acq.nsrc} nrec {acq.nrec} nt {nt} | noise {noise:.3e} | 4D signal / noise {float((d_clean - d_syn_bl).std()) / noise:.2f}"""
)
n_ind = acq.nsrc * acq.nrec
sigma = noise / np.sqrt(n_ind)
print(f"""likelihood scale: {noise:.3e} / sqrt({n_ind}) = {sigma:.3e}""")
damping = regularizers.Tikhonov(space_opt, order=0)
damping.on = "parameter"
prior = priors.gaussian(space_opt, mean=0.0, std=1.0)
prob = swit.Problem(
    F,
    d_obs,
    z0,
    map=M,
    regularizer=damping,
    reg_weight=sigma**2,
    prior=prior,
    sigma=sigma,
)
print(f"""log_prob at the prior mean: {float(prob.log_prob(z0)):.1f}""")
t0 = time.time()
map_res = swit.minimize(prob, method="lbfgs", niter_max=MAP_ITER, verbose=False)
save_inversion(out / "fwi", prob, map_res, m_obs, d_obs)
z_map = map_res.m
print(
    f"""MAP: {map_res.stop_reason} after {map_res.niter} iterations, J {map_res.J_history[0]:.3e} -> {map_res.J_history[-1]:.3e} ({time.time() - t0:.0f} s)"""
)
post_lap = bayes.laplace(prob, z_map, n_samples=2000, seed=0)
lap_std = post_lap.draws.std(0)
step_size = 0.08 * float(lap_std.min())
print(
    f"""Laplace std: {float(lap_std.min()):.3f}..{float(lap_std.max()):.3f} (prior is 1.0) -> HMC step {step_size:.4f}"""
)
t0 = time.time()
post = bayes.sample(
    prob,
    "hmc",
    chains=HMC_CHAINS,
    warmup=HMC_WARMUP,
    draws=HMC_DRAWS,
    init=z_map,
    num_steps=HMC_STEPS,
    step_size=step_size,
    adapt_step_size=False,
    mass_matrix=None,
    seed=0,
)
stats = post.metadata.get("chain_stats", [{}])[0]
print(
    f"""HMC: {post.n_draws} draws in {time.time() - t0:.0f} s | acceptance {stats.get("mean_accept_prob", float("nan")):.2f} | divergences {stats.get("divergences", "?")}"""
)
print(diagnostics.summarize(post))


def plume_stats(posterior):
    """Saturation and dvp draws from a posterior over latent codes."""
    with torch.no_grad():
        s = vae_map.forward(posterior.draws.to(device))[:, 0]
        dvp = rock.saturated_properties(s)[0] - rock.vp_res
    return (s, dvp)


s_post, dvp_post = plume_stats(post)
s_lap, _ = plume_stats(post_lap)
with torch.no_grad():
    s_map = vae_map(z_map)[0]
    dvp_map = rock.saturated_properties(s_map)[0] - rock.vp_res
s_ref = s_true[0]
p_co2 = (s_post > 0.05).to(dtype).mean(0)
vol = s_post.sum(dim=(1, 2))
print(
    f"""plume volume (sum S_CO2): true {float(s_ref.sum()):.0f} | posterior {float(vol.mean()):.0f} +- {float(vol.std()):.0f}"""
)


def score(s_est, name, draws=None):
    """RMSE / IoU against the truth, plus 90 %-interval coverage."""
    rmse = float(((s_est - s_ref) ** 2).mean().sqrt())
    a, b = (s_ref > 0.05, s_est > 0.05)
    iou = float((a & b).sum()) / max(float((a | b).sum()), 1.0)
    cov = float("nan")
    if draws is not None:
        q = torch.tensor([0.05, 0.95], dtype=dtype, device=device)
        lo, hi = torch.quantile(draws, q, dim=0)
        cov = float(((s_ref >= lo) & (s_ref <= hi)).to(dtype).mean())
    print(f"""  {name:<16s} RMSE {rmse:6.4f}   IoU {iou:5.3f}   coverage {cov:5.3f}""")


print("\nplume-window scores")
score(torch.zeros_like(s_ref), "no inversion")
score(as_t(s_reach), "decoder reach")
score(s_map, "MAP")
score(s_post.mean(0), "HMC mean", draws=s_post)
score(s_lap.mean(0), "Laplace mean", draws=s_lap)

N_FRAMES, DEC = (40, 2)
chain0 = post.samples[0]
frames = np.linspace(0, len(chain0) - 1, N_FRAMES).astype(int)
irec = int((d_obs[0, 0] - d_syn_bl[0, 0]).abs().sum(dim=-1).argmax())
base_tr = d_syn_bl[0, 0, irec, ::DEC]
sat_frames, trace_frames, lp_frames = ([], [], [])
for k in frames:
    zk = chain0[k].to(device=device, dtype=dtype)
    with torch.no_grad():
        sat_frames.append(vae_map(zk)[0].cpu().numpy())
        pred = prob.simulate(zk)[0, 0, irec, ::DEC] - base_tr
        trace_frames.append(pred.cpu().numpy())
    lp_frames.append(float(prob.log_prob(zk)))
sat = np.round(np.stack(sat_frames), 3)
sat[sat < 0.02] = 0.0
obs = (d_obs[0, 0, irec, ::DEC] - base_tr).cpu().numpy()
amp = float(np.abs(obs).max())
movie_args = {
    "vp_background": np.round(vp_bl, 1),
    "saturations": sat,
    "s_true": s_true_np,
    "trace_obs": np.round(obs / amp, 4),
    "traces_pred": np.round(np.stack(trace_frames) / amp, 4),
    "t": np.arange(0, nt, DEC) * dt_s,
    "log_prob": np.array(lp_frames),
    "src_coord": src_coord,
    "rec_coord": rec_coord,
    "rec_label": f""" — receiver at {rec_coord[irec, 0]:.0f} m depth""",
}
write_bundle(
    out / "movie_frames",
    space_n=space_phy.n,
    space_d=space_phy.d,
    space_o=space_phy.o,
    plume_n=space_plume.n,
    plume_d=space_plume.d,
    plume_o=space_plume.o,
    **movie_args,
)
post.save(out / "posterior_hmc")
swit.io.write(out / "sco2_true.h5", space_plume, s_ref[None])
swit.io.write(out / "sco2_hmc_mean.h5", space_plume, s_post.mean(0)[None])
swit.io.write(out / "sco2_hmc_std.h5", space_plume, s_post.std(0)[None])
print(f"""\nwrote {out}/ and {HERE / "figures"}/""")
