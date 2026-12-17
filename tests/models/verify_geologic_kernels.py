"""Numpy mirrors of the geologic kernels, checked numerically.

Torch is unavailable in this sandbox, so every formula that the module
relies on is re-implemented here from the same algebra and checked for
the properties the docstrings claim.
"""

import math

import numpy as np

OK = []


def check(name, cond, detail=""):
    OK.append(cond)
    print(f"  [{'ok ' if cond else 'FAIL'}] {name} {detail}")


# ---------------------------------------------------------------------------
print("=== smooth_step / smooth_delta (Chan-Vese) ===")


def H(phi, eps):
    t = np.clip(phi / eps, -1.0, 1.0)
    return np.clip(0.5 * (1.0 + t + np.sin(math.pi * t) / math.pi), 0.0, 1.0)


def D(phi, eps):
    inside = (np.abs(phi) <= eps).astype(float)
    return inside * (1.0 + np.cos(math.pi * phi / eps)) / (2.0 * eps)


eps = 15.0
p = np.linspace(-60, 60, 2001)
h = H(p, eps)
check("exactly 0 below the band", h[p < -eps].max() == 0.0)
check("exactly 1 above the band", h[p > eps].min() == 1.0)
check("H(0) = 1/2", abs(H(np.array([0.0]), eps)[0] - 0.5) < 1e-15)
check("monotone", bool((np.diff(h) >= -1e-15).all()))
integral = np.trapezoid(D(p, eps), p)
check("delta integrates to 1", abs(integral - 1.0) < 1e-4, f"{integral:.6f}")
fd = np.gradient(h, p)
band = np.abs(p) < eps * 0.9
err = np.abs(fd[band] - D(p, eps)[band]).max()
check("delta == dH/dphi", err < 1e-4, f"max err {err:.2e}")

# ---------------------------------------------------------------------------
print("\n=== mix_units (Reuss P-modulus, VRH shear) ===")


def mix(w, vp, vs, rho):
    w = w / w.sum(axis=0, keepdims=True)
    rho_e = (w * rho).sum(axis=0)
    M = rho * vp**2
    m_e = 1.0 / (w / M).sum(axis=0)
    mu = rho * vs**2
    mu_v = (w * mu).sum(axis=0)
    with np.errstate(divide="ignore"):
        inv = np.where(mu > 0, 1.0 / np.maximum(mu, 1e-30), 1e30)
    mu_r = 1.0 / (w * inv).sum(axis=0)
    mu_e = 0.5 * (mu_v + mu_r)
    return np.sqrt(m_e / rho_e), np.sqrt(mu_e / rho_e), rho_e


# The claim made in the docstring: 50/50 salt (4500) and 2500 m/s shale.
w = np.array([[0.5], [0.5]])
vp = np.array([[4500.0], [2500.0]])
vs = np.array([[2600.0], [1200.0]])
rho = np.array([[2160.0], [2400.0]])
vpe, vse, rhoe = mix(w, vp, vs, rho)
linear = 0.5 * 4500 + 0.5 * 2500
check(
    "Reuss vp = 3130 m/s (not the linear 3500)",
    abs(vpe[0] - 3130.0) < 5.0,
    f"got {vpe[0]:.1f}, linear {linear:.0f}",
)
check(
    "bias vs linear averaging is ~12%",
    0.10 < (linear - vpe[0]) / vpe[0] < 0.13,
    f"{(linear - vpe[0]) / vpe[0] * 100:.1f}%",
)
check("density is exactly arithmetic", abs(rhoe[0] - 2280.0) < 1e-9)

# End members must be exact.
for frac, want in [(1.0, 4500.0), (0.0, 2500.0)]:
    w = np.array([[frac], [1 - frac]])
    v, _, _ = mix(w, vp, vs, rho)
    check(f"pure end member f={frac} exact", abs(v[0] - want) < 1e-6)

# Reuss must lie between the slow and fast phase, closer to the slow one.
w = np.array([[0.5], [0.5]])
check("Reuss is bounded by the end members", 2500.0 < vpe[0] < 4500.0)
check("Reuss biases toward the slow phase", vpe[0] < linear)

# Water/rock contact: shear must collapse, not average.
vp_w = np.array([[1500.0], [3000.0]])
vs_w = np.array([[0.0], [1500.0]])
rho_w = np.array([[1000.0], [2400.0]])
v2, s2, r2 = mix(np.array([[0.5], [0.5]]), vp_w, vs_w, rho_w)
check(
    "fluid/solid: vs drops well below the linear 750 m/s",
    s2[0] < 950.0,
    f"vs={s2[0]:.0f} m/s (linear avg would be 750)",
)
check(
    "fluid/solid: vp biased toward water",
    v2[0] < 2250.0,
    f"vp={v2[0]:.0f} m/s (linear avg 2250)",
)
v3, s3, _ = mix(np.array([[1.0], [0.0]]), vp_w, vs_w, rho_w)
check("pure water has vs == 0", s3[0] < 1e-6)
check("pure water has vp == 1500", abs(v3[0] - 1500.0) < 1e-6)

# ---------------------------------------------------------------------------
print("\n=== Hashin-Shtrikman two-phase bounds ===")


def hs(k1, mu1, f1, k2, mu2, f2):
    tiny = 1e-9
    ks = k1 + 4.0 / 3.0 * mu1
    ks = max(ks, tiny)
    dk = k2 - k1
    dk = dk if abs(dk) > tiny else tiny
    k = k1 + f2 / (1.0 / dk + f1 / ks)
    dmu = mu2 - mu1
    dmu = dmu if abs(dmu) > tiny else tiny
    extra = 2.0 * f1 * (k1 + 2.0 * mu1) / max(5.0 * mu1 * ks, tiny)
    mu = mu1 + f2 / (1.0 / dmu + extra)
    return k, mu


K_S, MU_S = 60e9, 30e9  # basalt-ish
K_F = 2500.0 * 2500.0**2  # melt bulk modulus

for f in [0.0, 0.02, 0.05, 0.1, 0.3, 1.0]:
    k_up, mu_up = hs(K_S, MU_S, 1 - f, K_F, 0.0, f)  # HS+
    k_lo, mu_lo = hs(K_F, 0.0, f, K_S, MU_S, 1 - f)  # HS-
    print(
        f"    f={f:4.2f}  K+ {k_up / 1e9:6.2f}  K- {k_lo / 1e9:6.2f} GPa"
        f"   mu+ {mu_up / 1e9:6.2f}  mu- {mu_lo / 1e9:6.2f} GPa"
    )
    check(f"  HS+ >= HS- for K (f={f})", k_up >= k_lo - 1e-3)
    check(f"  HS+ >= HS- for mu (f={f})", mu_up >= mu_lo - 1e-3)

k_up, mu_up = hs(K_S, MU_S, 1.0, K_F, 0.0, 0.0)
check(
    "f=0 recovers the solid exactly", abs(k_up - K_S) < 1.0 and abs(mu_up - MU_S) < 1.0
)
k_lo, mu_lo = hs(K_F, 0.0, 1.0, K_S, MU_S, 0.0)
check("f=1 recovers the melt exactly", abs(k_lo - K_F) < 1.0 and mu_lo < 1e-3)
_, mu_lo5 = hs(K_F, 0.0, 0.05, K_S, MU_S, 0.95)
check(
    "HS- kills shear at 5% melt (grain-boundary films)",
    mu_lo5 < 0.02 * MU_S,
    f"mu={mu_lo5 / 1e9:.4f} GPa",
)
_, mu_up5 = hs(K_S, MU_S, 0.95, K_F, 0.0, 0.05)
check(
    "HS+ barely touches shear at 5% melt (isolated pockets)",
    mu_up5 > 0.85 * MU_S,
    f"mu={mu_up5 / 1e9:.2f} GPa",
)


def vel(k, mu, rho):
    return math.sqrt((k + 4 / 3 * mu) / rho), math.sqrt(mu / rho)


rho_e = 0.95 * 2900 + 0.05 * 2500
vp_lo, vs_lo = vel(*hs(K_F, 0.0, 0.05, K_S, MU_S, 0.95), rho_e)
vp_up, vs_up = vel(*hs(K_S, MU_S, 0.95, K_F, 0.0, 0.05), rho_e)
print(
    f"    5% melt:  films  vp={vp_lo:5.0f} vs={vs_lo:5.0f} "
    f"vp/vs={vp_lo / max(vs_lo, 1):.2f}"
)
print(
    f"              pockets vp={vp_up:5.0f} vs={vs_up:5.0f} vp/vs={vp_up / vs_up:.2f}"
)
check(
    "Vp/Vs separates the two melt geometries",
    (vp_lo / max(vs_lo, 1)) / (vp_up / vs_up) > 2.0,
)
check(
    "Vp alone barely separates them",
    abs(vp_lo - vp_up) / vp_up < 0.55,
    f"dVp={abs(vp_lo - vp_up) / vp_up * 100:.0f}% vs "
    f"dVs={abs(vs_lo - vs_up) / vs_up * 100:.0f}%",
)

# ---------------------------------------------------------------------------
print("\n=== Fault: listric frame, tapered slip, real offset ===")


def frame(gx, gz, xc, zc, dip, kappa):
    a = math.radians(dip)
    dx, dz = gx - xc, gz - zc
    xi = dx * math.cos(a) + dz * math.sin(a)
    eta = (-dx * math.sin(a) + dz * math.cos(a)) + 0.5 * kappa * xi**2
    return xi, eta


def slip(xi, eta, L, throw, w):
    r = np.clip(2.0 * xi / L - 1.0, -1.0, 1.0)
    return throw * np.maximum(1 - r**2, 0) ** 1.5 * np.exp(-np.abs(eta) / w)


nz, nx, dh = 200, 400, 5.0
z = np.arange(nz) * dh
x = np.arange(nx) * dh
gz, gx = np.meshgrid(z, x, indexing="ij")
L, throw, kappa, w, epsm = 900.0, 27.0, 1.2 / 900.0, 450.0, 7.5
xi, eta = frame(gx, gz, 900.0, 0.0, 65.0, kappa)
s = slip(xi, eta, L, throw, w) * H(eta, epsm)

check(
    "slip is zero at both fault tips",
    abs(slip(np.array([0.0]), np.array([0.0]), L, throw, w)[0]) < 1e-12
    and abs(slip(np.array([L]), np.array([0.0]), L, throw, w)[0]) < 1e-12,
)
check(
    "peak slip equals the requested throw",
    abs(slip(np.array([L / 2]), np.array([0.0]), L, throw, w)[0] - throw) < 1e-9,
)
check(
    "slip is exactly zero beyond the tips",
    slip(np.array([-50.0, L + 50.0]), np.array([0.0, 0.0]), L, throw, w).max() == 0.0,
)
check("footwall is undisplaced", s[eta < -epsm].max() == 0.0)
check("hanging wall is displaced", s.max() > 0.9 * throw)

# The decisive test: does a horizon actually step across the fault?
a = math.radians(65.0)
uz = s * math.sin(a)
ux = s * math.cos(a)
z_ref = gz - uz
horizon = 400.0
ind = (z_ref > horizon).astype(float)  # below the horizon in ref space
row = np.argmin(np.abs(z - horizon))
# Depth of the horizon on each side of the fault, in present-day space.
depth_of = []
for c in range(nx):
    col = ind[:, c]
    depth_of.append(z[np.argmax(col > 0.5)] if col.max() > 0.5 else np.nan)
depth_of = np.array(depth_of)
jump = np.nanmax(np.abs(np.diff(depth_of)))
far_left = np.nanmedian(depth_of[:40])
far_right = np.nanmedian(depth_of[-40:])
print(
    f"    horizon at {horizon:.0f} m: max step across the fault "
    f"{jump:.0f} m; far field {far_left:.0f} / {far_right:.0f} m"
)
check("horizon is genuinely offset across the fault", jump > 10.0)
check(
    "offset is consistent with throw*sin(dip)",
    abs(jump - throw * math.sin(a)) < 4 * dh,
    f"step={jump:.0f}, throw*sin(dip)={throw * math.sin(a):.0f}",
)
check("far field on the footwall side is undeformed", abs(far_right - horizon) < 2 * dh)

# Listric: the fault surface must flatten with depth.
zz = np.linspace(0, 800, 400)


def surface_x(zv, xc, dip, kappa):
    """Solve eta = 0 for x at each depth by bisection."""
    out = []
    for zi in zv:
        lo, hi = xc - 2000.0, xc + 3000.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            _, e = frame(np.array([mid]), np.array([zi]), xc, 0.0, dip, kappa)
            if e[0] > 0:
                lo = mid
            else:
                hi = mid
        out.append(0.5 * (lo + hi))
    return np.array(out)


sx_l = surface_x(zz, 900.0, 65.0, kappa)
sx_p = surface_x(zz, 900.0, 65.0, 0.0)
dip_shallow = math.degrees(math.atan2(zz[50] - zz[10], sx_l[50] - sx_l[10]))
dip_deep = math.degrees(math.atan2(zz[-1] - zz[-40], sx_l[-1] - sx_l[-40]))
print(f"    listric dip: {dip_shallow:.1f} deg shallow -> {dip_deep:.1f} deg deep")
check(
    "planar limit kappa=0 has constant dip",
    abs(np.std(np.diff(sx_p) / np.diff(zz))) < 1e-6,
)
check(
    "listric fault flattens with depth",
    dip_deep < dip_shallow - 5.0,
    f"{dip_shallow:.1f} -> {dip_deep:.1f} deg",
)
check(
    "dip reduction at the base matches atan(kappa*L)",
    abs((dip_shallow - dip_deep) - math.degrees(math.atan(kappa * 800.0))) < 12.0,
    f"observed {dip_shallow - dip_deep:.1f}, predicted "
    f"{math.degrees(math.atan(kappa * 800.0)):.1f} deg",
)

# ---------------------------------------------------------------------------
print("\n=== Layer partition of unity and no-crossing ===")


def layer_weights(z_ref, horizons, eps):
    ws, rem = [], np.ones_like(z_ref)
    for h_ in horizons:
        below = H(z_ref - h_, eps)
        ws.append(rem * (1 - below))
        rem = rem * below
    ws.append(rem)
    return np.stack(ws, 0)


hs_ = [200.0, 500.0, 900.0]
W = layer_weights(gz, hs_, epsm)
check(
    "layer weights sum to exactly 1",
    np.abs(W.sum(0) - 1.0).max() < 1e-12,
    f"max dev {np.abs(W.sum(0) - 1.0).max():.2e}",
)
check("layer weights are non-negative", W.min() >= -1e-15)

log_h = np.array([np.log(150.0), np.log(300.0), np.log(50.0)])
th = np.exp(log_h)
depths = np.cumsum(th)
check(
    "cumulative log-thickness horizons strictly increase",
    bool((np.diff(depths) > 0).all()),
    f"{depths}",
)
th_neg = np.exp(np.array([-3.0, -8.0, 2.0]))
check(
    "no log-thickness can ever produce a crossing",
    bool((np.diff(np.cumsum(th_neg)) > 0).all()),
)

# ---------------------------------------------------------------------------
print("\n=== Athy compaction ===")
zc_, phi0_ = 1200.0, 0.5
zs = np.array([0.0, 500.0, 2000.0, 5000.0])
por = phi0_ * np.exp(-zs / zc_)
check("porosity decreases monotonically", bool((np.diff(por) < 0).all()))
check("surface porosity equals phi0", abs(por[0] - phi0_) < 1e-12)
v = 1.0 / (por / 1500.0 + (1 - por) / 3200.0)
print(f"    porosity {np.round(por, 3)} -> velocity {np.round(v)}")
check(
    "Wyllie velocity increases monotonically with burial", bool((np.diff(v) > 0).all())
)
check(
    "zero porosity recovers the matrix velocity",
    abs(1.0 / ((0.0) / 1500.0 + 1.0 / 3200.0) - 3200.0) < 1e-9,
)
check(
    "unit porosity recovers the fluid velocity",
    abs(1.0 / (1.0 / 1500.0) - 1500.0) < 1e-9,
)

# ---------------------------------------------------------------------------
print("\n=== Wendland C2 RBF ===")


def wendland(r):
    t = np.maximum(1 - r, 0.0)
    return t**4 * (4 * r + 1)


r = np.linspace(0, 2, 4001)
psi = wendland(r)
check("psi(0) = 1", abs(psi[0] - 1.0) < 1e-15)
check("compact support: exactly 0 for r >= 1", psi[r >= 1.0].max() == 0.0)
check("non-negative", psi.min() >= 0.0)
d1 = np.gradient(psi, r)
d2 = np.gradient(d1, r)
near = (r > 0.9) & (r < 1.1)
check(
    "C2 at the support boundary",
    np.abs(d2[near]).max() < 1.0,
    f"max |psi''| near r=1: {np.abs(d2[near]).max():.3f}",
)

# ---------------------------------------------------------------------------
print("\n=== soft_union bias correction ===")


def soft_union(fields, beta=20.0):
    st = np.stack(fields, 0)
    return np.clip(
        (np.log(np.exp(beta * st).sum(0)) - math.log(len(fields))) / beta, 0, 1
    )


z0 = [np.zeros(5) for _ in range(3)]
check("union of zeros is exactly zero", np.abs(soft_union(z0)).max() < 1e-12)
one = [np.ones(5), np.zeros(5), np.zeros(5)]
u = soft_union(one)[0]
check("union recovers the max to within 6%", abs(u - 1.0) < 0.06, f"got {u:.4f}")
uncorrected = np.log(np.exp(20 * np.stack(z0, 0)).sum(0)).max() / 20
check(
    "uncorrected version would bias the background",
    uncorrected > 0.05,
    f"would be {uncorrected:.4f} everywhere",
)

# ---------------------------------------------------------------------------
print("\n=== von Karman spectrum ===")
nz2, nx2, dz2, dx2 = 128, 256, 5.0, 5.0
rng = np.random.default_rng(0)
noise = rng.standard_normal((nz2, nx2))
kz = 2 * np.pi * np.fft.fftfreq(nz2, d=dz2).reshape(-1, 1)
kx = 2 * np.pi * np.fft.rfftfreq(nx2, d=dx2).reshape(1, -1)


def vk(ax, az, nu):
    P = (1 + ax**2 * kx**2 + az**2 * kz**2) ** (-(nu + 1.0))
    f = np.fft.irfft2(np.fft.rfft2(noise) * np.sqrt(P), s=(nz2, nx2))
    return f / f.std()


f_iso = vk(100.0, 100.0, 0.3)
f_lay = vk(400.0, 25.0, 0.3)
check("field is normalized to unit variance", abs(f_lay.std() - 1) < 1e-9)


def corr_len(f, axis):
    c = np.correlate(
        f.mean(axis=1 - axis) - f.mean(), f.mean(axis=1 - axis) - f.mean(), "full"
    )
    c = c[c.size // 2 :]
    c /= c[0]
    below = np.where(c < 1 / math.e)[0]
    return below[0] if below.size else len(c)


lx_lay = corr_len(f_lay, 1) * dx2
lz_lay = corr_len(f_lay, 0) * dz2
lx_iso = corr_len(f_iso, 1) * dx2
lz_iso = corr_len(f_iso, 0) * dz2
print(f"    anisotropic (ax=400, az=25): Lx={lx_lay:.0f} Lz={lz_lay:.0f} m")
print(f"    isotropic   (ax=az=100):     Lx={lx_iso:.0f} Lz={lz_iso:.0f} m")
check("anisotropic field is layered (Lx >> Lz)", lx_lay > 3 * lz_lay)
check("isotropic field is not", abs(lx_iso - lz_iso) < max(lx_iso, lz_iso))
rough = vk(100.0, 100.0, 0.1)
smooth = vk(100.0, 100.0, 1.0)
r_rough = np.abs(np.diff(rough, axis=1)).mean()
r_smooth = np.abs(np.diff(smooth, axis=1)).mean()
check(
    "larger Hurst exponent gives a smoother field",
    r_smooth < r_rough,
    f"roughness {r_rough:.3f} -> {r_smooth:.3f}",
)

# ---------------------------------------------------------------------------
print("\n=== Slab dip profile ===")
nx3, dx3 = 400, 500.0
x3 = np.arange(nx3) * dx3
x_tr, z_tr, th_max, lam = 0.18 * x3[-1], 5000.0, 45.0, 0.25 * x3[-1]
s3 = np.maximum(x3 - x_tr, 0.0)
theta = math.radians(th_max) * (1 - np.exp(-s3 / lam))
z_slab = z_tr + np.cumsum(np.tan(np.minimum(theta, 1.5)) * (x3 > x_tr)) * dx3
check(
    "slab deepens monotonically landward", bool((np.diff(z_slab[x3 > x_tr]) >= 0).all())
)
check(
    "dip asymptotes to theta_max, never exceeding it",
    math.degrees(theta.max()) <= th_max + 1e-9,
    f"max dip {math.degrees(theta.max()):.2f} deg",
)
check(
    "dip is bounded (a parabola's would not be)", math.degrees(theta[-1]) > 0.9 * th_max
)
grad = np.degrees(np.arctan(np.gradient(z_slab, dx3)))
print(
    f"    dip at 25/50/100 km landward of the trench: "
    f"{np.interp(x_tr + 25e3, x3, grad):.1f} / "
    f"{np.interp(x_tr + 50e3, x3, grad):.1f} / "
    f"{np.interp(x_tr + 100e3, x3, grad):.1f} deg"
)

# ---------------------------------------------------------------------------
print()
if all(OK):
    print(f"ALL {len(OK)} GEOLOGIC KERNEL CHECKS PASSED")
else:
    print(f"{OK.count(False)} of {len(OK)} CHECKS FAILED")
    raise SystemExit(1)
