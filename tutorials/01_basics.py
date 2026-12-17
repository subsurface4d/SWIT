# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Tutorial 01: Spaces, Acquisition, and IO
#
# **Learning goals**
#
# 1. Describe tensors with `Axis` / `VectorSpace` / `ModelSpace` /
#    `DataSpace` / `ProductSpace` — the metadata layer everything else
#    builds on.
# 2. Control device / dtype / validation with `swit.runtime`.
# 3. Build a frozen `Acquisition` (geometry + time axis + wavelet + masks)
#    and derive its `DataSpace`.
# 4. Round-trip models through `swit.io` (HDF5) and know where SEG-Y fits.

# %%
import numpy as np
import torch

import swit

# %% [markdown]
# ### 1. Axis: one labeled dimension
#
# An `Axis` is a named, regularly sampled dimension: `n` points, spacing
# `d`, origin `o`, and a unit. Spaces are just tuples of axes.

# %%
z = swit.Axis("z", 40, 10.0, 0.0, "m")
print(z, z.extent, z.coords[:4])

# %% [markdown]
# ### 2. ModelSpace: the Earth-model grid
#
# `ModelSpace` is a `VectorSpace` specialized for regular Cartesian grids,
# depth first, with a leading **field axis**: shape `(nfields, nz, nx)` in
# 2-D. Factory methods (`zeros`, `ones`, `randn`, `to_tensor`) create
# tensors on the runtime device/dtype.

# %%
space = swit.ModelSpace(n=(40, 60), d=(10.0, 10.0), o=(0.0, 0.0), fields=["vp"])
m = space.zeros()
print(space)
print(
    "shape:",
    space.shape,
    "| nz, nx:",
    space.nz,
    space.nx,
    "| dz:",
    space.dz,
    "| extent:",
    space.extent,
)

# %%
# Fill a three-layer medium and display it.
m[:, :13, :] = 1500.0
m[:, 13:26, :] = 2000.0
m[:, 26:, :] = 2500.0

fig = swit.viewer.plot_model(m, space, titles="Three-layer vp")
fig

# %% [markdown]
# A realistic model is the same object at a larger scale. `marmousi_model`
# (in the tutorial `helper/`) returns a folded, water-topped section — the
# model the later chapters compute on. `plot_model` renders **every field**
# of a multi-parameter `ModelSpace` at once; here vp, vs, and density of the
# elastic variant.

# %%
from tutorials.helper import marmousi_model

msp, m_marm, _ = marmousi_model(elastic=True)
print("realistic space:", msp)
fig = swit.viewer.plot_model(m_marm, msp)
fig

# %% [markdown]
# ### 3. DataSpace and ProductSpace
#
# Waveform data lives in `DataSpace` with the fixed layout
# `(ncomp, nsrc, nrec, nt)`. `ProductSpace` concatenates spaces into one
# flat vector — the foundation for joint inversion and time-lapse
# vintages (chapters 06 and 10).

# %%
dspace = swit.DataSpace(nsrc=3, nrec=60, nt=400, dt=0.002)
print(dspace, dspace.shape)

vintages = swit.ProductSpace([space, space], label="timelapse")
x = vintages.zeros()  # flat (2 * space.size,)
m_base, m_mon = vintages.split(x)  # structured parts
print(vintages.nparts, x.shape, m_base.shape)

# %% [markdown]
# ### 4. Runtime defaults
#
# Every factory consults `swit.runtime` for device and dtype, so notebooks
# never sprinkle `.to(device)` calls. `runtime.use(...)` scopes an
# override to a `with` block.

# %%
print(swit.runtime.get_state())

with swit.runtime.use(dtype="float64"):
    print("inside:", space.zeros().dtype)
print("outside:", space.zeros().dtype)

# %% [markdown]
# ### 5. Acquisition: frozen geometry + time axis + wavelet
#
# `Acquisition` is an immutable description of the experiment: source and
# receiver coordinates (meters, `(z, x)` columns), `nt`/`dt`, the source
# wavelet, component codes, and optional live-trace masks. Being frozen,
# it is *never mutated* — `replace()` returns an updated copy.

# %%
from swit.signals import wavelets

acq = swit.Acquisition.regular_2d(
    nsrc=3,
    src_x0=100.0,
    src_dx=200.0,
    src_z=10.0,
    nrec=60,
    rec_x0=0.0,
    rec_dx=10.0,
    rec_z=10.0,
    nt=400,
    dt=0.002,
)
print(acq)
print("data space:", acq.data_space.shape)  # (ncomp, nsrc, nrec, nt)

# %%
# Attach (or swap) a wavelet without mutating anything.
acq = acq.replace(wavelet=wavelets.ricker(f0=15.0, nt=acq.nt, dt=acq.dt))
fig = swit.viewer.plot_wavelet(acq.wavelet, acq.dt, fmax=60.0)
fig

# %%
# Irregular surveys stay on the dense regular grid: a boolean rec_mask
# marks which (source, receiver) slots are live; pad traces are zero.
mask = np.ones((acq.nsrc, acq.nrec), dtype=bool)
mask[0, 40:] = False  # shot 0 lost its far spread
acq_irr = acq.replace(rec_mask=mask)
print("live traces:", int(acq_irr.live_mask.sum()), "of", acq.nsrc * acq.nrec)
print(acq_irr.src_table())  # pandas view of the geometry

# %%
fig = swit.viewer.plot_acquisition(acq, space)
fig

# %% [markdown]
# The same class describes *any* geometry — pass `src_coord` / `rec_coord`
# tables (meters, `(z, x)` columns) directly. Two common non-surface
# layouts, and how the geometry sets the `DataSpace`:

# %%
# Cross-hole / VSP: sources down a left borehole, receivers down a right one.
z_bore = np.arange(40.0, 380.0, 30.0)
src_vsp = np.stack([z_bore, np.full_like(z_bore, 40.0)], axis=1)
rec_vsp = np.stack(
    [np.arange(20.0, 390.0, 12.0), np.full(len(np.arange(20.0, 390.0, 12.0)), 560.0)],
    axis=1,
)
acq_vsp = swit.Acquisition(
    src_coord=src_vsp,
    rec_coord=rec_vsp,
    nt=600,
    dt=0.001,
    wavelet=wavelets.ricker(f0=20.0, nt=600, dt=0.001),
)
print("VSP data space (1 comp):", acq_vsp.data_space.shape)

# Ocean-bottom nodes: a surface source line, multi-component seabed receivers.
s_x = np.arange(40.0, 590.0, 60.0)
r_x = np.arange(0.0, 590.0, 12.0)
acq_obn = swit.Acquisition(
    src_coord=np.stack([np.full_like(s_x, 10.0), s_x], axis=1),
    rec_coord=np.stack([np.full_like(r_x, 200.0), r_x], axis=1),
    nt=600,
    dt=0.001,
    rec_comp=("pr", "vz", "vx"),
    wavelet=wavelets.ricker(f0=12.0, nt=600, dt=0.001),
)
print("OBN data space (3 comp):", acq_obn.data_space.shape)  # ncomp = 3

fig = swit.viewer.plot_acquisition(acq_vsp, space)
fig

# %% [markdown]
# ### 5b. The same class in 3-D: land, VSP, and topography
#
# Nothing changes when the survey goes 3-D — `src_coord` / `rec_coord`
# simply carry `(z, y, x)` columns and `plot_acquisition` switches to a map
# (x–y) view. Three field-scale layouts, one `Acquisition` each.

# %%
# A regular 3-D land survey: gridded source and receiver carpets. The
# `regular_3d` factory builds both meshes for you.
w3d = wavelets.ricker(f0=10.0, nt=600, dt=0.002)
acq_land = swit.Acquisition.regular_3d(
    nsrc_y=4,
    nsrc_x=4,
    src_y0=150.0,
    src_dy=220.0,
    src_x0=150.0,
    src_dx=220.0,
    src_z=10.0,
    nrec_y=16,
    nrec_x=16,
    rec_y0=40.0,
    rec_dy=60.0,
    rec_x0=40.0,
    rec_dx=60.0,
    rec_z=10.0,
    nt=600,
    dt=0.002,
    wavelet=w3d,
    src_comp="fz",
    rec_comp=("vz",),
)
print("3-D land data space:", acq_land.data_space.shape)  # (ncomp, nsrc, nrec, nt)
fig = swit.viewer.plot_acquisition(acq_land, titles="3-D land survey (map view)")
fig

# %%
# A 3-D VSP: a surface source carpet with receivers strung down one
# borehole. In map view the well projects to a single (x, y) point — the
# depth spread lives on the z column of `rec_coord`.
sy, sx = np.meshgrid(
    np.arange(120.0, 900.0, 180.0), np.arange(120.0, 900.0, 180.0), indexing="ij"
)
src_vsp3 = np.stack([np.full(sy.size, 10.0), sy.ravel(), sx.ravel()], axis=1)
z_well = np.arange(40.0, 700.0, 20.0)
rec_vsp3 = np.stack(
    [z_well, np.full_like(z_well, 500.0), np.full_like(z_well, 500.0)], axis=1
)
acq_vsp3 = swit.Acquisition(
    src_coord=src_vsp3,
    rec_coord=rec_vsp3,
    nt=600,
    dt=0.002,
    wavelet=w3d,
    src_comp="fz",
    rec_comp=("vz",),
)
print(
    "3-D VSP data space:",
    acq_vsp3.data_space.shape,
    "| well depths:",
    f"{z_well[0]:.0f}-{z_well[-1]:.0f} m",
)
fig = swit.viewer.plot_acquisition(acq_vsp3, titles="3-D VSP (map view)")
fig

# %% [markdown]
# Real surveys drape over terrain. Here sources and receivers follow a
# volcano cone: the elevation `z(x, y)` sets each station's depth column, so
# the geometry is fully 3-D even though the map view shows only the
# footprint. The companion `image` of the cone makes the relief explicit.

# %%
xr = np.arange(0.0, 2000.0, 40.0)
yr = np.arange(0.0, 2000.0, 40.0)
XX, YY = np.meshgrid(xr, yr, indexing="xy")
r = np.hypot(XX - 1000.0, YY - 1000.0)
elev = -900.0 * np.exp(-((r / 600.0) ** 2))  # cone: z up = negative depth

# Receivers on every node of the draped grid; a coarse source subset.
rec_topo = np.stack([elev.ravel(), YY.ravel(), XX.ravel()], axis=1)
si = (slice(None, None, 4), slice(None, None, 4))
src_topo = np.stack([elev[si].ravel(), YY[si].ravel(), XX[si].ravel()], axis=1)
acq_volcano = swit.Acquisition(
    src_coord=src_topo,
    rec_coord=rec_topo,
    nt=600,
    dt=0.002,
    wavelet=w3d,
    src_comp="fz",
    rec_comp=("vz",),
)
print("3-D topography data space:", acq_volcano.data_space.shape)
fig = swit.viewer.plot_acquisition(acq_volcano, titles="volcano survey (map view)")
fig

# %%
# The draped elevation the stations sit on (z downward, so the cone dips).
fig = swit.viewer.image(
    elev,
    titles="station elevation z(x, y)",
    xlabel="x (m)",
    ylabel="y (m)",
    cmap="model",
)
fig

# %% [markdown]
# ### 6. IO: one façade, suffix-dispatched backends
#
# `swit.io.read` / `swit.io.write` dispatch on the file suffix
# (`.h5` native, `.npy/.npz` NumPy, `.sgy/.segy` SEG-Y, `.H` SEP) and
# round-trip the space metadata with the data.

# %%
import tempfile
from pathlib import Path

tmp = Path(tempfile.mkdtemp())
swit.io.write(tmp / "model.h5", space, m)
space2, m2 = swit.io.read(tmp / "model.h5")

print("space round-trips:", space2 == space)
print("data round-trips: ", bool(torch.equal(m2.cpu(), m.cpu())))

# %% [markdown]
# Field data enters the same way — one call parses SEG-Y headers into an
# `Acquisition` and returns the trace data (chapter 04 uses the pieces):
#
# ```python
# acq, d_obs = swit.io.read_segy("shots.sgy")     # needs segyio
# ```
#
# **Next:** chapter 02 introduces the `Operator` layer that consumes these
# spaces.
