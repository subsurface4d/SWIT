"""09_parameterization: compute and save results; use 02_plot.py for figures."""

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
from swit.models import DCTMap
from swit.operators import Identity, Sigmoid
from swit.problem.regularizers import StructureSmoothing, Tikhonov, TotalVariation

swit.runtime.set_seed(0)
HERE = Path(__file__).resolve().parent
NZ, NX, DH = (64, 96, 10.0)
space_phy = swit.ModelSpace(n=(NZ, NX), d=(DH, DH), fields=["vp"])
x = np.arange(NX) * DH
z = np.arange(NZ) * DH
xx, zz = np.meshgrid(x, z)
target = (
    1800.0 + 0.8 * zz + 150.0 * np.sin(2 * np.pi * xx / 500.0) * np.exp(-zz / 400.0)
)
m_target = space_phy.to_tensor(target.astype(np.float32)[None])


def rmse(a, b):
    return float(((a - b) ** 2).mean() ** 0.5)


recon_panels, recon_titles = ([target], [f"""target ({NZ * NX} cells)"""])
for kz, kx in [(2, 2), (4, 4), (8, 10)]:
    space_opt = swit.VectorSpace(
        axes=[swit.Axis("field", 1), swit.Axis("kz", kz), swit.Axis("kx", kx)]
    )
    dct = DCTMap(space_opt, space_phy)
    recon = dct(dct.T(m_target))
    from examples.helper.artifacts import write_array
    write_array(HERE / 'outputs' / f'dct_{kz}_{kx}' / 'm_obs.h5', m_target, space_phy)
    write_array(HERE / 'outputs' / f'dct_{kz}_{kx}' / 'm_reconstructed.h5', recon, space_phy)
    err = rmse(recon, m_target)
    recon_panels.append(recon[0].cpu().numpy())
    recon_titles.append(f"""{kz * kx} DCT coeffs (RMSE {err:.0f})""")
    print(f"""DCT {kz * kx:3d} coeffs -> reconstruction RMSE {err:5.1f}""")
bound = Sigmoid(space_phy, lo=1500.0, hi=3500.0)
latent = space_phy.to_tensor(
    (4.0 * np.random.default_rng(0).standard_normal((1, NZ, NX))).astype(np.float32)
)
v_bounded = bound(latent)
write_array(HERE / 'outputs' / 'sigmoid' / 'm_bounded.h5', v_bounded, space_phy)
print(
    f"""Sigmoid-reparameterized velocity stays in [{float(v_bounded.min()):.0f}, {float(v_bounded.max()):.0f}] m/s (target box 1500-3500)"""
)
theta = 0.35
s = zz * np.cos(theta) - xx * np.sin(theta)
clean = np.full((NZ, NX), 2000.0, dtype=np.float32)
for thr, val in [(120.0, 2300.0), (300.0, 2650.0), (480.0, 3000.0)]:
    clean[s > thr] = val
clean[24:38, 58:82] = 1700.0
noisy = (clean + 90.0 * np.random.default_rng(1).standard_normal(clean.shape)).astype(
    np.float32
)
m_clean = space_phy.to_tensor(clean[None])
d_noisy = space_phy.to_tensor(noisy[None])
identity = Identity(space_phy)


def denoise(regularizer, weight):
    prob = swit.Problem(
        identity,
        d_noisy,
        d_noisy,
        misfit_fn="l2",
        regularizer=regularizer,
        reg_weight=weight,
    )
    result = swit.minimize(prob, method="lbfgs", niter_max=50)
    save_inversion(
        HERE / "outputs" / type(regularizer).__name__, prob, result, m_clean, d_noisy
    )
    return result.m


runs = {
    "Tikhonov": denoise(Tikhonov(space_phy, order=1), 0.2),
    "TotalVariation": denoise(TotalVariation(space_phy), 50.0),
    "StructureSmoothing": denoise(
        StructureSmoothing(space_phy, dip=theta, anisotropy=0.0), 8.0
    ),
}
print(f"""denoising RMSE   noisy {rmse(d_noisy, m_clean):.0f}""", end="")
for name, m in runs.items():
    print(f""" | {name} {rmse(m, m_clean):.0f}""", end="")
print()
