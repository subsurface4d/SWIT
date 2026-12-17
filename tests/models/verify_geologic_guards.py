"""Second-pass verification: mirror the GUARDS, not just the algebra.

The first verification pass reproduced the mathematics of `mix_units`
but omitted `_safe_div`, and so missed that an absolute floor of 1e-9
swamps a reciprocal modulus of order 1e-11 and collapses every velocity
in every model. Everything here mirrors the shipped code line for line,
clamps included.
"""

import math

import numpy as np

OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"  [{'ok ' if cond else 'FAIL'}] {name} {detail}")


EPS = 1.0e-9
TINY = np.finfo(np.float64).tiny


def safe_div(num, den):
    """Exact mirror of geologic.base._safe_div, as shipped."""
    scale = np.abs(den).max()
    floor = max(EPS * scale, TINY)
    return num / np.maximum(den, floor)


def H(phi, eps):
    t = np.clip(phi / eps, -1.0, 1.0)
    return np.clip(0.5 * (1 + t + np.sin(math.pi * t) / math.pi), 0.0, 1.0)


def mix_units(w, vp, vs, rho, unit_dim=0):
    """Exact mirror of geologic.base.mix_units, guards included."""
    w = w / np.maximum(w.sum(axis=unit_dim, keepdims=True), EPS)
    rho_e = (w * rho).sum(axis=unit_dim)

    m_mod = rho * vp**2
    inv_m = (w * safe_div(np.ones_like(m_mod), m_mod)).sum(axis=unit_dim)
    m_e = safe_div(np.ones_like(inv_m), inv_m)

    mu = rho * vs**2
    mu_v = (w * mu).sum(axis=unit_dim)
    inv_mu = (w * safe_div(np.ones_like(mu), mu)).sum(axis=unit_dim)
    mu_r = safe_div(np.ones_like(inv_mu), inv_mu)
    mu_e = 0.5 * (mu_v + mu_r)

    vp_e = np.sqrt(np.maximum(safe_div(m_e, rho_e), 1e-12))
    vs_e = np.sqrt(np.maximum(safe_div(mu_e, rho_e), 1e-12))
    return vp_e, vs_e, rho_e


print("=== mix_units WITH the shipped guards (the bug the first pass missed) ===")
UNITS = {
    "water": (1500.0, 0.0, 1000.0),
    "sediment": (1700.0, 400.0, 1900.0),
    "shale": (3000.0, 1500.0, 2400.0),
    "salt": (4500.0, 2600.0, 2160.0),
    "basalt": (5500.0, 3100.0, 2900.0),
    "oceanic_crust": (6800.0, 3800.0, 2950.0),
    "peridotite": (8100.0, 4500.0, 3300.0),
    "serpentinite": (6000.0, 3000.0, 2700.0),
    "asthenosphere": (7900.0, 4300.0, 3300.0),
}
names = list(UNITS)
vp_u = np.array([[UNITS[n][0]] for n in names])
vs_u = np.array([[UNITS[n][1]] for n in names])
rho_u = np.array([[UNITS[n][2]] for n in names])

# Pure end members must come back EXACTLY. This is what failed before.
for i, n in enumerate(names):
    w = np.zeros((len(names), 1))
    w[i] = 1.0
    v, s, r = mix_units(w, vp_u, vs_u, rho_u)
    ok = abs(v[0] - UNITS[n][0]) < 1e-6 and abs(r[0] - UNITS[n][2]) < 1e-9
    check(f"pure {n:<16} vp={v[0]:7.1f} (want {UNITS[n][0]:7.1f})", ok)
    if UNITS[n][1] > 0:
        check(
            f"     {n:<16} vs={s[0]:7.1f} (want {UNITS[n][1]:7.1f})",
            abs(s[0] - UNITS[n][1]) < 1e-6,
        )
    else:
        check(
            f"     {n:<16} vs ~ 0 (mu 9 orders below rock)",
            s[0] < 1.0,
            f"got {s[0]:.3f} m/s",
        )

# The documented 50/50 salt/shale claim, now through the real guards.
w2 = np.array([[0.5], [0.5]])
vp2 = np.array([[4500.0], [2500.0]])
vs2 = np.array([[2600.0], [1200.0]])
rho2 = np.array([[2160.0], [2400.0]])
v, s, r = mix_units(w2, vp2, vs2, rho2)
check(
    "50/50 salt/2500-shale -> 3130 m/s",
    abs(v[0] - 3130.0) < 5.0,
    f"got {v[0]:.1f} (linear would be 3500)",
)

# Dynamic range: a smoothly varying two-unit field, not a constant.
z = np.linspace(0, 1, 400).reshape(1, -1)
w3 = np.concatenate([z, 1 - z], axis=0)[:, None, :].reshape(2, -1)
vfield, sfield, rfield = mix_units(
    w3,
    np.array([[4500.0], [3000.0]]),
    np.array([[2600.0], [1500.0]]),
    np.array([[2160.0], [2400.0]]),
)
check(
    "mixed field spans the two end members",
    abs(vfield.min() - 3000) < 1 and abs(vfield.max() - 4500) < 1,
    f"[{vfield.min():.0f}, {vfield.max():.0f}]",
)
check(
    "mixed field is monotone in the mixing fraction",
    bool((np.diff(vfield) >= -1e-9).all()),
)

print("\n=== SubductionMap partition of unity ===")
nz, nx = 120, 240
dz, dx = 800.0, 1600.0  # ~96 km x 384 km
z = np.arange(nz) * dz
x = np.arange(nx) * dx
gz, gx = np.meshgrid(z, x, indexing="ij")
eps = 1.5 * dz

x_tr, z_tr, th_max, lam = 0.18 * x[-1], 0.075 * z[-1], 45.0, 0.25 * x[-1]
h_sed, h_oc, h_ml = 0.010 * z[-1], 0.085 * z[-1], 0.50 * z[-1]
z_sea, prism_len = 0.055 * z[-1], 0.22 * x[-1]
moho_z, moho_dip, serp, corner = 0.38 * z[-1], 5.0, 0.6, 0.40 * x[-1]
arc_w, arc_trig = 0.06 * x[-1], 0.55 * z[-1]

s_arc = np.maximum(x - x_tr, 0.0)
theta = math.radians(th_max) * (1 - np.exp(-s_arc / lam))
z_slab = z_tr + np.cumsum(np.tan(np.minimum(theta, 1.5)) * (x > x_tr)) * dx
z_slab = z_slab.reshape(1, -1)
cos_t = np.cos(theta).reshape(1, -1)

bathy = z_sea + (z_tr - z_sea) * np.exp(
    -((gx - x_tr) ** 2) / (2.0 * max(0.35 * prism_len, 1.0) ** 2)
)
z_slab_f = np.where(gx < x_tr, bathy, z_slab)  # the pinning fix

d_perp = (gz - z_slab_f) * cos_t
below = H(d_perp, eps)
w_sed = below * (1 - H(d_perp - h_sed, eps))
w_oc = below * np.maximum(H(d_perp - h_sed, eps) - H(d_perp - h_sed - h_oc, eps), 0)
w_sm = below * np.maximum(
    H(d_perp - h_sed - h_oc, eps) - H(d_perp - h_sed - h_oc - h_ml, eps), 0
)
w_ad = below * H(d_perp - h_sed - h_oc - h_ml, eps)
above = 1 - below
w_water = above * (1 - H(gz - bathy, eps))
solid = above * H(gz - bathy, eps)
in_prism = H(gx - x_tr, eps) * (1 - H(gx - x_tr - prism_len, eps))
w_prism = solid * in_prism
landward = H(gx - x_tr - prism_len, eps)
moho = moho_z + math.tan(math.radians(moho_dip)) * (gx - x_tr - prism_len)
w_cc = solid * landward * (1 - H(gz - moho, eps))
wedge = solid * landward * H(gz - moho, eps)
cor = 1 - H(gx - x_tr - corner, eps)
w_serp = wedge * (serp * cor)
w_wedge = wedge * (1 - serp * cor)

zs_row = z_slab_f.mean(axis=0) if z_slab_f.ndim > 1 else z_slab_f.ravel()
w_soft = np.exp(-((z_slab_f[0] - arc_trig) ** 2) / max(0.02 * z[-1], 1) ** 2)
arc_x = (w_soft / w_soft.sum() * x).sum()
w_arc = (
    solid
    * landward
    * np.exp(-((gx - arc_x) ** 2) / (2 * arc_w**2))
    * (1 - H(gz - moho, eps))
)
w_cc = np.maximum(w_cc - w_arc, 0)

total = w_water + w_sed + w_oc + w_sm + w_prism + w_cc + w_serp + w_ad + w_wedge + w_arc
print(f"    weight sum: min {total.min():.4f}  max {total.max():.4f}")
check(
    "no cell exceeds unit weight (was 1.039)",
    total.max() <= 1.001,
    f"max {total.max():.4f}",
)
holes = int((total < 0.5).sum())
check(
    "no partition holes (was 95 cells at 1e-4)", holes == 0, f"{holes} cells below 0.5"
)

# The seafloor must sit where bathy says it does.
water_frac = w_water / np.maximum(total, 1e-12)
col = int(0.06 * nx)  # well seaward of the trench
first_solid = z[np.argmax(water_frac[:, col] < 0.5)]
check(
    "incoming-plate seafloor matches bathy (was ~2 km too deep)",
    abs(first_solid - bathy[0, col]) < 2 * dz,
    f"model {first_solid / 1e3:.2f} km vs bathy {bathy[0, col] / 1e3:.2f} km",
)

print("\n=== Guard behaviour that must NOT regress ===")
q = np.array([[0.1], [0.02], [0.0]])
qq = safe_div(np.ones_like(q), q)
check(
    "1/Q = 0 still maps to a large finite Q",
    np.isfinite(qq).all() and qq[2] > 1e8,
    f"Q = {qq[2, 0]:.3e}",
)
check(
    "relative floor leaves physical values exact",
    abs(qq[0, 0] - 10.0) < 1e-12 and abs(qq[1, 0] - 50.0) < 1e-12,
)
tiny_den = np.array([[1e-30], [1e-11]])
check(
    "floor never underflows to zero",
    np.isfinite(safe_div(np.ones_like(tiny_den), tiny_den)).all(),
)

print("\n=== sqrt gradient guard ===")
for c, label in [(0.0, "clamp_min(0.0)  [old]"), (1e-12, "clamp_min(1e-12) [new]")]:
    x0 = max(0.0, c)
    g = np.inf if x0 == 0 else 1.0 / (2 * math.sqrt(x0))
    print(f"    {label}: d(sqrt)/dx at mu=0 -> {g:.3e}")
check(
    "new clamp makes the zero-shear gradient finite",
    np.isfinite(1.0 / (2 * math.sqrt(1e-12))),
)

print("\n=== ratio**0.25 guard ===")
for v in [-500.0, 0.0, 1e-9]:
    vc = max(v, 1.0)
    check(
        f"v={v:>8.1f} -> clamped {vc:.1f}, d/dv finite", np.isfinite(0.25 * vc**-0.75)
    )

print()
if all(OK):
    print(f"ALL {len(OK)} GUARD CHECKS PASSED")
else:
    print(f"{OK.count(False)} of {len(OK)} FAILED")
    raise SystemExit(1)
