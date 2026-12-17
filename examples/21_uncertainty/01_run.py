"""21_uncertainty: compute and save results; use 02_plot.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    save_inversion,
)
import warnings
import numpy as np
import torch
import swit
from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import Axis, VectorSpace
from swit.models.geologic import UNITS, LevelSetMap, smooth_step
from swit.problem import priors
from swit.signals.wavelets import ricker
from swit.solver import bayes
from swit.solver.bayes import diagnostics

runtime.set_dtype("float64")
runtime.set_device()
runtime.set_seed(0)
device, dtype = (runtime.get_device(), runtime.get_dtype())
print(
    f"""swit {swit.__version__} | torch {torch.__version__} | dtype {dtype} | device {device}"""
)
HERE = Path(__file__).resolve().parent
out = HERE / "outputs"
out.mkdir(exist_ok=True)
NUTS_CHAINS, NUTS_WARMUP, NUTS_DRAWS = (2, 100, 200)
SVGD_PARTICLES, SVGD_STEPS = (24, 120)
LAPLACE_DRAWS = 1000
NZ, NX, DH = (60, 110, 25.0)
Z_SEA = 250.0
VP_WATER = UNITS["water"].vp
VP_SALT = UNITS["salt"].vp
space_phy = swit.ModelSpace(n=(NZ, NX), d=(DH, DH), fields=["vp"])
z = np.arange(NZ) * DH
x = np.arange(NX) * DH
ZZ, XX = np.meshgrid(z, x, indexing="ij")
vp_host = torch.as_tensor(
    np.where(ZZ <= Z_SEA, VP_WATER, 1900.0 + 0.55 * (ZZ - Z_SEA)),
    dtype=dtype,
    device=device,
)
salt_mask = smooth_step(
    torch.as_tensor(ZZ - Z_SEA, dtype=dtype, device=device), 2.0 * DH
)
print(
    f"""grid {NZ}x{NX} @ {DH:g} m = {z[-1] / 1000.0:.2f} x {x[-1] / 1000.0:.2f} km | host vp {float(vp_host.min()):.0f}..{float(vp_host.max()):.0f} m/s | salt {VP_SALT:.0f} m/s"""
)


class SaltLevelSetMap(LevelSetMap):
    """RBF level-set salt body embedded in a *known* background field.

    Parameters
    ----------
    domain, range
        `prod(n_nodes)` RBF weights -> the `("vp",)` grid.
    vp_host : torch.Tensor
        Known host velocity `(nz, nx)` — water over the gradient.
    mask : torch.Tensor
        `(nz, nx)` in `[0, 1]`: where the body is allowed to exist.
    vp_salt : float, optional
        Constant body velocity (default: the `UNITS["salt"]` value).
    """

    def __init__(self, domain, range, vp_host, mask, *, vp_salt=VP_SALT, **kw):
        super().__init__(domain, range, **kw)
        self.register_buffer("vp_host", vp_host)
        self.register_buffer("salt_mask", mask)
        self.vp_salt = float(vp_salt)

    def indicator(self, m: torch.Tensor) -> torch.Tensor:
        """Masked smeared indicator `H_eps(phi)`, shape `(B, nz, nx)`.

        Averaged over posterior draws this *is* the probability-of-salt
        map: each draw contributes a (nearly) 0/1 body, so the mean of
        the stack is a frequency.
        """
        return self.salt_mask * self.step(self.phi(m))

    def forward(self, m: torch.Tensor, **kwargs) -> torch.Tensor:
        _, batched = self._as_batch(m)
        h = self.indicator(m)
        vp = (self.vp_host + (self.vp_salt - self.vp_host) * h).unsqueeze(1)
        return vp if batched else vp.squeeze(0)


N_NODES = (5, 9)
n_w = N_NODES[0] * N_NODES[1]
space_opt = VectorSpace(axes=[Axis("w", n_w)])
M = SaltLevelSetMap(
    space_opt,
    space_phy,
    vp_host,
    salt_mask,
    n_nodes=N_NODES,
    sigma_factor=1.5,
    transition=3.0 * DH,
)
print(
    f"""level set: {n_w} weights on a {N_NODES} lattice | RBF sigma {M.sigma:.0f} m | interface +-{M.transition:.0f} m | basis {tuple(M.basis.shape)}"""
)


def ellipse_sdf(zc, xc, az, ax):
    """Crude signed distance to an ellipse: positive inside, in metres."""
    r = np.sqrt(((ZZ - zc) / az) ** 2 + ((XX - xc) / ax) ** 2)
    return (1.0 - r) * min(az, ax)


def project(phi_target):
    """Least-squares RBF weights reproducing a target level-set field."""
    tgt = torch.as_tensor(phi_target.reshape(-1, 1), dtype=dtype, device=device)
    return torch.linalg.lstsq(M.basis, tgt).solution.reshape(-1).contiguous()


def iou(a, b, thr=0.5):
    """Intersection over union of two soft indicators."""
    A, B = (a > thr, b > thr)
    return float((A & B).sum()) / float((A | B).sum())


phi_true = np.maximum(
    ellipse_sdf(900.0, 1400.0, 420.0, 230.0), ellipse_sdf(560.0, 1400.0, 130.0, 560.0)
)
w_true = project(phi_true)
w0 = project(ellipse_sdf(880.0, 1250.0, 330.0, 260.0))
m_obs, m_int = (M(w_true), M(w0))
h_true, h0 = (M.indicator(w_true)[0], M.indicator(w0)[0])
phi_target = torch.as_tensor(phi_true > 0.0, device=device)
AREA = DH**2 / 1000000.0
print(
    f"""truth: salt area {float((h_true > 0.5).sum()) * AREA:.3f} km^2 | IoU(basis projection, exact body) {iou(h_true, phi_target):.3f} | perimeter {float(M.perimeter(w_true)):.2f}"""
)
print(
    f"""start: IoU vs truth {iou(h0, h_true):.3f} | area {float((h0 > 0.5).sum()) * AREA:.3f} km^2"""
)
F0, DT, NT = (6.0, 0.0025, 900)
acq = Acquisition.regular_2d(
    nsrc=6,
    src_x0=200.0,
    src_dx=475.0,
    src_z=25.0,
    nrec=NX - 10,
    rec_x0=125.0,
    rec_dx=DH,
    rec_z=25.0,
    nt=NT,
    dt=DT,
    wavelet=ricker(F0, NT, DT, amp0=100000.0),
)
try:
    F = swit.physics.ScalarPropagator(
        space_phy, acq, npml=20, free_surface=True, f0=F0, nsrc_per_rank=acq.nsrc
    )
except ImportError as exc:
    sys.exit(f"""deepwave unavailable: {exc}""")
vmin, vmax = (float(m_obs.min()), float(m_obs.max()))
print(
    f"""nsrc={acq.nsrc} nrec={acq.nrec} nt={acq.nt} dt={DT * 1000.0:g} ms | points/wavelength ~{vmin / (2.5 * F0) / DH:.1f} | Courant {vmax * DT / DH:.2f}"""
)
d_clean = F.simulate(m_obs)
sigma = 0.02 * float(d_clean.std())
d_obs = d_clean + sigma * torch.randn_like(d_clean)
print(f"""sigma = {sigma:.3e} (2% of the data std)""")
W_STD = 150.0
prior = priors.gaussian(space_opt, mean=w0, std=W_STD)
prob = swit.Problem(F, d_obs, w0, map=M, prior=prior, sigma=sigma)
print(f"""log_prob(start) = {float(prob.log_prob(w0)):.1f}""")
print(f"""log_prob(truth) = {float(prob.log_prob(w_true)):.1f}   (should be higher)""")
res = swit.minimize(prob, method="lbfgs", niter_max=40)
save_inversion(out / "fwi", prob, res, m_obs, d_obs)
w_map = res.m
h_map = M.indicator(w_map)[0]
print(
    f"""L-BFGS: stop={res.stop_reason} niter={res.niter} J {res.J_history[0]:.3e} -> {res.J_history[-1]:.3e}"""
)
print(
    f"""  IoU vs truth {iou(h_map, h_true):.3f} (start {iou(h0, h_true):.3f}) | perimeter {float(M.perimeter(w_map)):.2f} (truth {float(M.perimeter(w_true)):.2f})"""
)
post = {}
post["Laplace"] = bayes.laplace(prob, w_map, n_samples=LAPLACE_DRAWS, seed=0)
print(
    f"""Laplace: |grad log_prob| at the expansion point = {post["Laplace"].metadata["map_grad_norm"]:.3e}"""
)
try:
    post["SVGD"] = bayes.svgd(prob, "rbf", n_particles=SVGD_PARTICLES, steps=SVGD_STEPS)
    post["NUTS"] = bayes.sample(
        prob, "nuts", chains=NUTS_CHAINS, warmup=NUTS_WARMUP, draws=NUTS_DRAWS, seed=0
    )
    print(diagnostics.summarize(post["NUTS"]))
except ImportError as exc:
    print(f"""pyro-ppl/arviz not importable ({exc}); continuing with Laplace only""")
stats = {}
for name, p in post.items():
    draws = p.draws.to(device=device, dtype=dtype)
    h = M.indicator(draws)
    vp = M(draws)[:, 0]
    stats[name] = (h.mean(0), vp.mean(0), vp.std(0), h)
for name, (pmap, _, vstd, _) in stats.items():
    fuzzy = int(((pmap > 0.05) & (pmap < 0.95)).sum())
    print(
        f"""{name:8s} n_draws={post[name].n_draws:5d} | IoU(P>0.5, truth) {iou(pmap, h_true):.3f} | transition cells {fuzzy:5d} ({fuzzy * AREA:.3f} km^2) | max vp std {float(vstd.max()):6.0f} m/s"""
    )
smax = max((float(stats[n][2].max()) for n in stats))


def top_of_salt(h, thr=0.5):
    """Shallowest salt depth per x, `(n, nx)`, NaN where a draw has none."""
    inside = h > thr
    idx = inside.to(torch.int8).argmax(dim=1)
    depth = idx.to(h.dtype) * DH
    return depth.masked_fill(~inside.any(dim=1), float("nan"))


tos_true = top_of_salt(h_true.unsqueeze(0))[0].cpu().numpy()
curves, labels = ([tos_true], ["truth"])
for name in stats:
    t = top_of_salt(stats[name][3]).cpu().numpy()
    present = np.mean(np.isfinite(t), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p10, p50, p90 = np.nanpercentile(t, [10, 50, 90], axis=0)
    p10, p50, p90 = (np.where(present > 0.5, q, np.nan) for q in (p10, p50, p90))
    curves += [p50, p10, p90]
    labels += [f"""{name} P50""", f"""{name} P10""", f"""{name} P90"""]
    ok = np.isfinite(tos_true) & np.isfinite(p50)
    print(
        f"""{name:8s} top of salt over {ok.sum():3d} traces: bias {np.mean((p50 - tos_true)[ok]):+6.0f} m | mean P10-P90 band {np.mean((p90 - p10)[ok]):5.0f} m | truth inside {np.mean(((tos_true >= p10) & (tos_true <= p90))[ok]):.0%}"""
    )
area = {n: (stats[n][3] > 0.5).sum(dim=(1, 2)).cpu().numpy() * AREA for n in stats}
a_true = float((h_true > 0.5).sum()) * AREA
for n, a in area.items():
    print(
        f"""{n:8s} salt area {a.mean():.3f} +- {a.std():.3f} km^2 (truth {a_true:.3f}, z-score {(a.mean() - a_true) / max(a.std(), 1e-09):+.1f})"""
    )
ref = "NUTS" if "NUTS" in area else next(iter(area))
swit.io.write(out / "m_obs.h5", space_phy, m_obs)
swit.io.write(out / "m_fwi.h5", space_phy, M(w_map))
for name, p in post.items():
    p.save(out / f"""posterior_{name.lower()}""")
    swit.io.write(
        out / f"""p_salt_{name.lower()}.h5""", space_phy, stats[name][0].unsqueeze(0)
    )
print("inspect with: python3 02_plot.py")

for name, (_, mean_vp, std_vp, _) in stats.items():
    swit.io.write(
        out / f"posterior_{name.lower()}" / "m_mean.h5", space_phy, mean_vp.unsqueeze(0)
    )
    swit.io.write(
        out / f"posterior_{name.lower()}" / "m_std.h5", space_phy, std_vp.unsqueeze(0)
    )
