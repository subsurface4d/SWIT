"""24_viscoelastic_3d: compute and save results; use 02_plot.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


import numpy as np
import torch
import swit
from swit.core import runtime
from swit.core.spaces import ModelSpace
from swit.physics import FiberCable, FiberCableGeometry
from swit.physics.deepsem import (
    MeshSizeField,
    SEMElasticPropagator3D,
    SEMViscoElasticPropagator3D,
    SpectralMesh3D,
    extrude_footprint,
    layer_fractions,
)
from swit.signals.wavelets import ricker

runtime.set_dtype("float32")
runtime.set_device()
runtime.set_seed(0)
SMOKE = bool(int(os.environ.get("SWIT_SMOKE", "0")))
device, dtype = (runtime.get_device(), runtime.get_dtype())
print(
    f"""swit {swit.__version__} | torch {torch.__version__} | dtype {dtype} | device {device}"""
)
HERE = Path(__file__).resolve().parent
out = HERE / "outputs"
out.mkdir(exist_ok=True)
OX, WIDTH = (-20000.0, 140000.0)
OY, BREADTH = (-15000.0, 90000.0)
Z_BOTTOM = 48000.0
SPONGE_W = 20000.0


def topography(x, y):
    """Surface elevation as depth (z positive down): a hill is negative z."""
    x, y = (np.asarray(x, float), np.asarray(y, float))
    xk, yk = (x / 1000.0, y / 1000.0)
    across = (yk - (38.0 + 0.3 * (xk - 20.0))) / 10.0
    along = (xk - 45.0) / 35.0
    range_ = 2500.0 * np.exp(-(across**2) - along**4)
    ridge = 800.0 * np.exp(-(((xk - 88.0) / 12.0) ** 2 + ((yk - 52.0) / 8.0) ** 2))
    return -(range_ + ridge)


DEGREE = 4
EL_TOP, EL_BOTTOM = (4000.0, 12000.0)


def structured_footprint(ox, oy, width, breadth, h):
    """Regular quad mesh of a rectangle: (nodes (M, 2), quads (Q, 4))."""
    nx_el, ny_el = (int(round(width / h)), int(round(breadth / h)))
    xs = ox + np.linspace(0.0, width, nx_el + 1)
    ys = oy + np.linspace(0.0, breadth, ny_el + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.column_stack([gx.ravel(), gy.ravel()])

    def nid(i, j):
        return i * (ny_el + 1) + j

    i, j = np.meshgrid(np.arange(nx_el), np.arange(ny_el), indexing="ij")
    i, j = (i.ravel(), j.ravel())
    quads = np.column_stack(
        [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
    )
    return (nodes, quads)


size_field = MeshSizeField.graded_by_depth(EL_TOP, EL_BOTTOM, 0.0, Z_BOTTOM)
foot_xy, foot_quads = structured_footprint(OX, OY, WIDTH, BREADTH, EL_TOP)
fracs = layer_fractions(
    size_field, 0.0, Z_BOTTOM, (OX + WIDTH / 2.0, OY + BREADTH / 2.0)
)
verts, hexes = extrude_footprint(
    foot_xy, foot_quads, fracs, Z_BOTTOM, topography=topography
)
mesh = SpectralMesh3D.from_hex(verts, hexes, DEGREE)
print(
    f"""mesh: {mesh.n_elements} hexes (degree {DEGREE}), {mesh.n_nodes} GLL nodes | {len(fracs) - 1} depth layers | relief {-verts[:, 2].min() / 1000:.2f} km above sea level"""
)
import torch as _t
from swit.models.geologic import listric_fault_warp

DH = 1250.0
OZ = -3500.0
NX = int(np.ceil(WIDTH / DH)) + 1
NY = int(np.ceil(BREADTH / DH)) + 1
NZ = int(np.ceil((Z_BOTTOM - OZ) / DH)) + 1
FIELDS = ("vp", "vs", "ro", "qp", "qs")
space = ModelSpace(n=(NZ, NY, NX), d=(DH, DH, DH), o=(OZ, OY, OX), fields=list(FIELDS))
zg = OZ + DH * np.arange(NZ)
yg = OY + DH * np.arange(NY)
xg = OX + DH * np.arange(NX)
Z0, Y0, X0 = np.meshgrid(zg, yg, xg, indexing="ij")
FAULT_EPS = 900.0
FAULTS = [
    dict(
        name="range-front thrust",
        strike=73.0,
        x0=30000.0,
        y0=30000.0,
        z0=-500.0,
        dip=35.0,
        length=48000.0,
        throw=2800.0,
        curvature=0.0,
    ),
    dict(
        name="basin-bounding normal",
        strike=253.0,
        x0=50000.0,
        y0=22000.0,
        z0=0.0,
        dip=60.0,
        length=22000.0,
        throw=-1600.0,
        curvature=1.2 / 22000.0,
    ),
    dict(
        name="transpressional strike-slip",
        strike=73.0,
        x0=25000.0,
        y0=40000.0,
        z0=0.0,
        dip=85.0,
        length=30000.0,
        throw=700.0,
        curvature=0.0,
    ),
]


def apply_fault(x, y, z, f):
    """Back-warp (x, y, z) across one fault; returns the pre-faulting frame.

    The 2-D kernel works in the vertical plane containing the dip
    direction, so we project onto the horizontal dip direction ``d``,
    warp there, and rotate the displacement back into (x, y).
    """
    strike = np.radians(f["strike"])
    dx, dy = (np.cos(strike), -np.sin(strike))
    u = (x - f["x0"]) * dx + (y - f["y0"]) * dy

    def T(v):
        return _t.as_tensor(np.asarray(v, dtype=np.float64))

    u_ref, z_ref, slip = listric_fault_warp(
        T(u),
        T(z),
        T(0.0),
        T(f["z0"]),
        T(f["dip"]),
        T(f["length"]),
        T(f["throw"]),
        T(f["curvature"]),
        T(0.5 * f["length"]),
        FAULT_EPS,
    )
    du = (u_ref - T(u)).numpy()
    return (x + du * dx, y + du * dy, z_ref.numpy(), slip.numpy())


X, Y, Z = (X0, Y0, Z0)
slip_total = np.zeros_like(Z0)
for f in FAULTS:
    X, Y, Z, slip = apply_fault(X, Y, Z, f)
    slip_total = np.maximum(slip_total, np.abs(slip))
    peak = slip.flat[np.argmax(np.abs(slip))]
    print(
        f"""fault: {f["name"]:28s} dip {f["dip"]:4.0f} deg  peak slip {peak:+7.0f} m"""
    )
z_surf = topography(X0, Y0)
d_surf = Z - z_surf


def basin_thickness(x, y):
    """Sediment thickness (m) at a map position — also used to label channels."""
    t = 6000.0 * np.exp(
        -(((x / 1000.0 - 65.0) / 30.0) ** 2 + ((y / 1000.0 - 16.0) / 17.0) ** 2)
    )
    return t * np.clip(1.0 + topography(x, y) / 1500.0, 0.0, 1.0)


basin = basin_thickness(X, Y)
moho = 32000.0 - 2.4 * topography(X, Y)
BLEND = 800.0


def ramp(a, edge):
    """Smooth 0 -> 1 step of ``a`` across ``edge``."""
    return 0.5 * (1.0 + np.tanh((a - edge) / BLEND))


gate = 0.5 * (1.0 + np.tanh((basin - 2000.0) / 800.0))
in_basin = gate * (1.0 - ramp(d_surf, basin))
f_sed1 = in_basin * (1.0 - ramp(d_surf, 0.25 * basin))
f_sed2 = in_basin * ramp(d_surf, 0.25 * basin) * (1.0 - ramp(d_surf, 0.55 * basin))
f_sed3 = in_basin * ramp(d_surf, 0.55 * basin)
f_mantle = ramp(Z, moho)
f_lower = ramp(Z, 24000.0) * (1.0 - f_mantle)
f_mid = ramp(Z, 14000.0) * (1.0 - f_lower - f_mantle)
f_upper = np.clip(1.0 - in_basin - f_mid - f_lower - f_mantle, 0.0, 1.0)
frac = np.stack([f_sed1, f_sed2, f_sed3, f_upper, f_mid, f_lower, f_mantle])
frac = frac / frac.sum(0, keepdims=True)
UNITS = {
    "vp": (3400.0, 4000.0, 4600.0, 6000.0, 6500.0, 7000.0, 8050.0),
    "vs": (2000.0, 2350.0, 2700.0, 3450.0, 3750.0, 4050.0, 4600.0),
    "ro": (2200.0, 2350.0, 2500.0, 2700.0, 2830.0, 2950.0, 3350.0),
    "qp": (50.0, 70.0, 100.0, 800.0, 1000.0, 1200.0, 1500.0),
    "qs": (20.0, 30.0, 50.0, 400.0, 500.0, 600.0, 800.0),
}
m_np = np.stack(
    [np.einsum("u...,u->...", frac, np.array(UNITS[f], np.float64)) for f in FIELDS]
)
A_H, A_V, NU, SIGMA_SEED = (10000.0, 2500.0, 0.3, 7)


def von_karman_3d(shape, d, a, nu, seed):
    """Unit-variance von Kármán field on a regular 3-D grid."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(shape)
    ks = [2.0 * np.pi * np.fft.fftfreq(n, dd) for n, dd in zip(shape[:-1], d[:-1])]
    ks.append(2.0 * np.pi * np.fft.rfftfreq(shape[-1], d[-1]))
    k2 = sum(
        (
            (ai * k.reshape([-1 if j == i else 1 for j in range(3)])) ** 2
            for i, (k, ai) in enumerate(zip(ks, a))
        )
    )
    power = (1.0 + k2) ** (-(nu + 1.5))
    field = np.fft.irfftn(np.fft.rfftn(noise) * np.sqrt(power), s=shape)
    return field / field.std()


texture = von_karman_3d((NZ, NY, NX), (DH, DH, DH), (A_V, A_H, A_H), NU, SIGMA_SEED)
texture = np.clip(texture, -2.5, 2.5)
SIGMA = np.array([0.05, 0.05, 0.04, 0.03, 0.025, 0.015, 0.01])
sigma = np.einsum("u...,u->...", frac, SIGMA)
pert = 1.0 + sigma * texture
for i, f in enumerate(FIELDS):
    if f in ("vp", "vs", "ro"):
        m_np[i] = m_np[i] * (pert if f != "ro" else 1.0 + 0.4 * sigma * texture)
m_np = m_np.astype(np.float32)
m_obs = space.to_tensor(m_np)
VP_MAX, VS_MIN = (float(m_np[0].max()), float(m_np[1].min()))
print(
    f"""model grid ({NZ}, {NY}, {NX}) @ {DH / 1000:.2f} km | vp {m_np[0].min():.0f}..{VP_MAX:.0f} m/s | vs_min {VS_MIN:.0f} m/s | Qs {m_np[4].min():.0f}..{m_np[4].max():.0f} | basin <= {basin.max() / 1000:.1f} km, Moho {moho.min() / 1000:.0f}..{moho.max() / 1000:.0f} km | von Karman sigma <= {sigma.max():.0%}"""
)
F0 = 0.12
F_REF = 0.12
NT, DT = (600 if SMOKE else 4500, 0.02)


def dc_moment_tensor(strike, dip, rake, scalar_moment):
    """Double-couple moment tensor, returned in SWIT's (z, y, x) indexing.

    ``strike`` is measured clockwise from North, ``dip`` from horizontal,
    ``rake`` in the fault plane (all degrees); ``scalar_moment`` is the scalar moment
    in N m. Built in (N, E, D) and relabelled with x = East, y = North,
    z = Down.
    """
    s, d, r = np.radians([strike, dip, rake])
    mnn = -scalar_moment * (
        np.sin(d) * np.cos(r) * np.sin(2 * s)
        + np.sin(2 * d) * np.sin(r) * np.sin(s) ** 2
    )
    mee = scalar_moment * (
        np.sin(d) * np.cos(r) * np.sin(2 * s)
        - np.sin(2 * d) * np.sin(r) * np.cos(s) ** 2
    )
    mdd = scalar_moment * np.sin(2 * d) * np.sin(r)
    mne = scalar_moment * (
        np.sin(d) * np.cos(r) * np.cos(2 * s)
        + 0.5 * np.sin(2 * d) * np.sin(r) * np.sin(2 * s)
    )
    mnd = -scalar_moment * (
        np.cos(d) * np.cos(r) * np.cos(s) + np.cos(2 * d) * np.sin(r) * np.sin(s)
    )
    med = -scalar_moment * (
        np.cos(d) * np.cos(r) * np.sin(s) - np.cos(2 * d) * np.sin(r) * np.cos(s)
    )
    return np.array(
        [[mdd, mnd, med], [mnd, mnn, mne], [med, mne, mee]], dtype=np.float64
    )


EVENTS = [
    ("strike-slip, beneath the range", 25.0, 40.0, 12.0, 73.0, 88.0, 175.0, 3e17),
    ("thrust, foreland", 72.0, 6.0, 20.0, 253.0, 35.0, 90.0, 2e17),
]
src_coord = np.array(
    [[d * 1000.0, y * 1000.0, x * 1000.0] for _, x, y, d, *_ in EVENTS]
)
mt = np.stack([dc_moment_tensor(st, di, ra, scalar_moment) for *_, st, di, ra, scalar_moment in EVENTS])
for (name, *_, scalar_moment), src in zip(EVENTS, src_coord):
    mw = (np.log10(scalar_moment * 10000000.0) - 16.1) / 1.5
    print(f"""event: {name:34s} Mw {mw:.1f}  at z = {src[0] / 1000:.0f} km""")
CHANN_LEN, GAUGE_LEN, BURIAL = (250.0, 500.0, 200.0)
t = np.linspace(0.0, 1.0, 800)
fib_x = 2000.0 + 96000.0 * t
fib_y = (
    24000.0
    - 6000.0 * t
    + 3000.0 * np.sin(2 * np.pi * fib_x / 55000.0)
    + 1500.0 * np.sin(2 * np.pi * fib_x / 23000.0)
)
fib_z = topography(fib_x, fib_y) + BURIAL
traj = np.column_stack([fib_z, fib_y, fib_x])
arc = float(np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1)))
n_chann = int((arc - GAUGE_LEN) // CHANN_LEN) - 1
cable = FiberCableGeometry(
    traj, chann_len=CHANN_LEN, chann_num=n_chann, gauge_len=GAUGE_LEN, order="zyx"
)
rec_coord = cable.query_rec_loc()
print(
    f"""fiber: {arc / 1000:.1f} km route, {cable.nchann} channels @ {CHANN_LEN:.0f} m (gauge {GAUGE_LEN:.0f} m) -> {rec_coord.shape[0]} wavefield sampling points"""
)
acq = swit.Acquisition(
    src_coord=src_coord,
    rec_coord=rec_coord,
    nt=NT,
    dt=DT,
    wavelet=ricker(f0=F0, nt=NT, dt=DT, amp0=1.0),
    src_comp="mt",
    rec_comp=("vz", "vy", "vx"),
    moment_tensor=mt,
    fiber_cable=cable,
)
gx2, gy2 = np.meshgrid(xg, yg, indexing="xy")
elev = -topography(gx2, gy2)
iy_crust = int(round((30000.0 - OY) / DH))
iy_basin = int(round((16000.0 - OY) / DH))
SEM_KW = dict(
    mesh=mesh,
    sponge_width=SPONGE_W,
    sponge_strength=12.0,
    sponge_power=2.0,
    sponge_include_top=False,
    point_interp="lagrange",
)
F_visco = SEMViscoElasticPropagator3D(
    space,
    acq.replace(fiber_cable=None),
    f_ref=F_REF,
    n_sls=3,
    freq_band=(0.03, 0.5),
    **SEM_KW,
).to(device)
space_el = ModelSpace(
    n=(NZ, NY, NX), d=(DH, DH, DH), o=(OZ, OY, OX), fields=["vp", "vs", "ro"]
)
F_elastic = SEMElasticPropagator3D(
    space_el, acq.replace(fiber_cable=None), **SEM_KW
).to(device)
m_elastic = m_obs[:3].contiguous()
D = FiberCable(acq, m_comp="vel", d_comp="strain_rate")
G_visco, G_elastic = (D @ F_visco, D @ F_elastic)
gi = tuple(
    (
        np.clip(np.round((mesh.coords[:, a] - o) / DH).astype(int), 0, n - 1)
        for a, o, n in ((2, OZ, NZ), (1, OY, NY), (0, OX, NX))
    )
)
vp_nodal, vs_nodal = (m_np[0][gi], m_np[1][gi])
q_dt = mesh.check_quality(velocity=vp_nodal, f_max=2.5 * F0)
q_res = mesh.check_quality(velocity=vs_nodal, f_max=2.5 * F0)
print(f"""mesh quality: {q_dt}""")
print(
    f"""stable dt {q_dt.stable_dt * 1000.0:.1f} ms (using {DT * 1000.0:.0f} ms) | {q_res.min_elements_per_wavelength:.2f} elements per shortest S wavelength at {2.5 * F0:.2f} Hz"""
)
if DT > q_dt.stable_dt:
    print(f"""  WARNING: dt = {DT} s exceeds the CFL limit — reduce DT""")
print(
    f"""relaxation band {F_visco.freq_band[0]:.3f}-{F_visco.freq_band[1]:.3f} Hz, {F_visco.n_sls} mechanisms, f_ref = {F_visco.f_ref} Hz"""
)
print(
    f"""chain: {tuple(space.shape)} -> {tuple(G_visco.range.shape)} (DAS strain rate)"""
)
import time

t0 = time.perf_counter()
v_visco = F_visco.simulate(m_obs)
d_syn_viscoelastic = D(v_visco)
t1 = time.perf_counter()
d_syn_elastic = G_elastic.simulate(m_elastic)
t2 = time.perf_counter()
print(
    f"""viscoelastic {t1 - t0:.1f} s | elastic {t2 - t1:.1f} s | DAS data {tuple(d_syn_viscoelastic.shape)}"""
)
peak_v, peak_e = (float(d_syn_viscoelastic.abs().max()), float(d_syn_elastic.abs().max()))
energy = float((d_syn_viscoelastic**2).sum() / (d_syn_elastic**2).sum())
print(
    f"""peak DAS strain rate {peak_v:.2e} 1/s | attenuation takes {1.0 - peak_v / peak_e:+.1%} off the peak, {1.0 - energy:+.1%} off the total energy"""
)
seg = np.linalg.norm(np.diff(traj, axis=0), axis=1)
s_traj = np.concatenate([[0.0], np.cumsum(seg)])
s_chann = cable.chann_beg + CHANN_LEN * np.arange(cable.nchann)
ch_x = np.interp(s_chann, s_traj, fib_x)
ch_y = np.interp(s_chann, s_traj, fib_y)
ch_sed = basin_thickness(ch_x, ch_y)
on_basin = ch_sed > 2000.0
groups = [("bedrock", ~on_basin), ("basin (>2 km fill)", on_basin)]
print(f"""{"channels":>20} | {"n":>4} | energy retained vs elastic""")
for label, sel in groups:
    if not sel.any():
        continue
    ev = float((d_syn_viscoelastic[:, :, sel] ** 2).sum())
    ee = float((d_syn_elastic[:, :, sel] ** 2).sum())
    print(f"""{label:>20} | {int(sel.sum()):>4} | {ev / ee:.1%}""")
das_space = acq.das_space
ich = cable.nchann // 2
tt = DT * np.arange(NT)
swit.io.write(out / "m_obs.h5", space, m_obs.cpu())
swit.io.write(out / "d_syn_viscoelastic.h5", das_space, d_syn_viscoelastic.cpu(), acquisition=acq)
swit.io.write(out / "d_syn_elastic.h5", das_space, d_syn_elastic.cpu(), acquisition=acq)
print(f"""wrote {out}/: m_obs.h5, d_syn_viscoelastic.h5, d_syn_elastic.h5""")
print(f"""figures in {HERE / "figures"}/ (+ html/)""")

from examples.helper.artifacts import save_forward

save_forward(out / "viscoelastic", space, m_obs, das_space, d_syn_viscoelastic)
save_forward(out / "elastic", space_el, m_elastic, das_space, d_syn_elastic)
