"""Equivalence and structure tests for ``compile_march`` on the SEM backends.

Run in the ``swit`` environment (needs torch, and a working C++ toolchain for
the inductor tests):

    pytest tests/physics/deepsem/test_sem_compile.py -v

Two things are checked, and the second is the one that matters most.

1. **Equivalence.** Compiling the timestep must not change the answer: forward
   traces and model gradients agree with the eager march to float64 round-off,
   with and without gradient checkpointing.

2. **Structure.** The compiled unit is a *single step*, so the number of
   compiled graphs must be independent of ``nt`` and of the number of
   checkpoint chunks. The earlier design compiled ``_march`` itself, which
   unrolled the time loop and specialised on the chunk bounds — one recompile
   per chunk, until dynamo hit ``cache_size_limit`` and silently fell back to
   eager. ``test_graph_count_independent_of_chunking`` is the regression guard
   for exactly that, and it runs on a counting backend so it costs no inductor
   time.
"""

import numpy as np
import pytest
import torch
import torch._dynamo

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.physics.deepsem import (
    COMPILE_MODES,
    SEMAcousticPropagator2D,
    SEMElasticPropagator2D,
    SEMViscoElasticPropagator2D,
)
from swit.signals.wavelets import ricker

runtime.set_device("cpu")
runtime.set_dtype(torch.float64)

NZ, NX, D = 20, 20, 10.0
NT, DT, F0 = 120, 1.0e-3, 12.0
SEM_OPTS = {"degree": 3}


# --------------------------------------------------------------------------
# skip machinery: torch.compile needs a toolchain that CI images do not always
# have, and we would rather skip loudly than fail for an unrelated reason.
# --------------------------------------------------------------------------
def _inductor_available() -> bool:
    try:
        f = torch.compile(lambda x: x * 2 + 1, fullgraph=True)
        return bool(torch.allclose(f(torch.ones(4)), torch.full((4,), 3.0)))
    except Exception:  # pragma: no cover
        return False


requires_inductor = pytest.mark.skipif(
    not _inductor_available(), reason="torch.compile/inductor unavailable here"
)


# --------------------------------------------------------------------------
# cases
# --------------------------------------------------------------------------
def _geometry():
    src = np.array([[NZ // 2 * D, 3 * D], [NZ // 3 * D, 4 * D]])
    rec_z = np.linspace(3 * D, (NZ - 3) * D, 8)
    return src, np.stack([rec_z, np.full_like(rec_z, (NX - 3) * D)], axis=1)


def _model(values):
    m = torch.stack([torch.full((NZ, NX), float(v)) for v in values]).to(torch.float64)
    gen = torch.Generator().manual_seed(7)
    return m * (1.0 + 0.02 * torch.randn(m.shape, generator=gen, dtype=m.dtype))


def _cases():
    src, rec = _geometry()
    acoustic = (
        SEMAcousticPropagator2D,
        ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp", "ro")),
        _model([2000.0, 2000.0]),
        Acquisition(
            src,
            rec,
            NT,
            DT,
            wavelet=ricker(F0, NT, DT, amp0=1e5),
            src_comp="pr",
            rec_comp=("pr",),
        ),
        {},
    )
    e_space = ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp", "vs", "ro"))
    e_model = _model([2000.0, 1155.0, 2000.0])
    elastic = (
        SEMElasticPropagator2D,
        e_space,
        e_model,
        Acquisition(
            src,
            rec,
            NT,
            DT,
            wavelet=ricker(F0, NT, DT, amp0=1e9),
            src_comp="fz",
            rec_comp=("vz", "vx"),
        ),
        {},
    )
    q_space = ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp", "vs", "ro", "qp", "qs"))
    visco = (
        SEMViscoElasticPropagator2D,
        q_space,
        _model([2000.0, 1155.0, 2000.0, 60.0, 40.0]),
        Acquisition(
            src,
            rec,
            NT,
            DT,
            wavelet=ricker(F0, NT, DT, amp0=1e9),
            src_comp="fz",
            rec_comp=("vz", "vx"),
        ),
        {"f_ref": F0, "n_sls": 2},
    )
    return {"acoustic": acoustic, "elastic": elastic, "viscoelastic": visco}


@pytest.fixture(params=list(_cases()), scope="module")
def case(request):
    return request.param, _cases()[request.param]


def _forward_and_grad(F, m):
    m = m.clone().requires_grad_(True)
    d = F(m)
    (d**2).sum().backward()
    return d.detach(), m.grad.detach()


def _rel(a, b):
    scale = float(a.abs().max())
    return float((a - b).abs().max()) / scale if scale else float((a - b).abs().max())


# --------------------------------------------------------------------------
# 1. equivalence
# --------------------------------------------------------------------------
@requires_inductor
@pytest.mark.slow
@pytest.mark.parametrize("segments", [0, 5])
def test_compiled_matches_eager(case, segments):
    """Compiling the step changes neither the traces nor the gradient."""
    name, (Prop, space, m, acq, extra) = case
    opts = dict(SEM_OPTS, checkpoint_segments=segments, **extra)

    d0, g0 = _forward_and_grad(Prop(space, acq, **opts), m)
    d1, g1 = _forward_and_grad(Prop(space, acq, compile_march=True, **opts), m)

    assert _rel(d0, d1) < 1e-10, f"{name}: traces differ ({_rel(d0, d1):.3e})"
    assert _rel(g0, g1) < 1e-9, f"{name}: gradient differs ({_rel(g0, g1):.3e})"


@requires_inductor
@pytest.mark.slow
def test_compiled_simulate_matches_eager(case):
    """The no-grad path (``simulate``) is equally unaffected."""
    name, (Prop, space, m, acq, extra) = case
    opts = dict(SEM_OPTS, **extra)
    d0 = Prop(space, acq, **opts).simulate(m)
    d1 = Prop(space, acq, compile_march=True, **opts).simulate(m)
    assert _rel(d0, d1) < 1e-10, f"{name}: simulate differs ({_rel(d0, d1):.3e})"


# --------------------------------------------------------------------------
# 2. structure: one compiled artefact for the whole run
# --------------------------------------------------------------------------
class _GraphCounter:
    """A dynamo backend that counts distinct compilations and runs eagerly."""

    def __init__(self):
        self.graphs = []

    def __call__(self, gm, example_inputs):
        self.graphs.append(gm)
        return gm.forward


def _compile_with_counter(F):
    """Force ``F`` to use a counting backend instead of inductor."""
    counter = _GraphCounter()
    F.compile_march = "default"  # truthy: makes _step_callable compile
    F._cudagraphs = False
    F._compiled_step = torch.compile(
        F._step,
        backend=counter,
        fullgraph=True,
        dynamic=False,
    )
    return counter


@pytest.mark.parametrize("segments", [2, 7, 19])
def test_graph_count_independent_of_chunking(case, segments):
    """The compile count must not grow with the number of checkpoint chunks.

    This is the regression guard for the old ``torch.compile(self._march)``
    design, where every chunk was a fresh ``(it0, it1)`` specialisation.
    """
    name, (Prop, space, m, acq, extra) = case
    F = Prop(space, acq, checkpoint_segments=segments, **dict(SEM_OPTS, **extra))
    torch._dynamo.reset()
    counter = _compile_with_counter(F)

    m_g = m.clone().requires_grad_(True)
    (F(m_g) ** 2).sum().backward()

    # forward runs the step under no_grad (inside checkpoint) and the recompute
    # runs it with grad enabled — two guard sets, hence at most two graphs.
    assert len(counter.graphs) <= 2, (
        f"{name}: {len(counter.graphs)} compilations for {segments} chunks — "
        f"the compiled unit is not chunk-independent"
    )


def test_graph_count_independent_of_nt(case):
    """Nor with ``nt``: the step, not the march, is what gets compiled."""
    name, (Prop, space, m, acq, extra) = case
    src, rec = _geometry()
    counts = []
    for nt in (30, 90):
        acq_n = Acquisition(
            src,
            rec,
            nt,
            DT,
            wavelet=ricker(F0, nt, DT, amp0=1e5),
            src_comp=acq.src_comp,
            rec_comp=acq.rec_comp,
        )
        F = Prop(space, acq_n, **dict(SEM_OPTS, **extra))
        torch._dynamo.reset()
        counter = _compile_with_counter(F)
        with torch.no_grad():
            F.simulate(m)
        counts.append(len(counter.graphs))
    assert counts[0] == counts[1] == 1, f"{name}: graph counts {counts} for nt 30/90"


# --------------------------------------------------------------------------
# 3. option plumbing
# --------------------------------------------------------------------------
def test_compile_mode_parsing():
    src, rec = _geometry()
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp",))
    acq = Acquisition(
        src, rec, NT, DT, wavelet=ricker(F0, NT, DT), src_comp="pr", rec_comp=("pr",)
    )

    assert SEMAcousticPropagator2D(space, acq, **SEM_OPTS).compile_march is None
    assert (
        SEMAcousticPropagator2D(
            space, acq, compile_march=False, **SEM_OPTS
        ).compile_march
        is None
    )
    assert (
        SEMAcousticPropagator2D(
            space, acq, compile_march=True, **SEM_OPTS
        ).compile_march
        == "default"
    )
    # config files hand back ints / numpy bools, not python bools
    for falsy, truthy in ((0, 1), (np.bool_(False), np.bool_(True))):
        assert (
            SEMAcousticPropagator2D(
                space, acq, compile_march=falsy, **SEM_OPTS
            ).compile_march
            is None
        )
        assert (
            SEMAcousticPropagator2D(
                space, acq, compile_march=truthy, **SEM_OPTS
            ).compile_march
            == "default"
        )
    for mode in COMPILE_MODES:
        F = SEMAcousticPropagator2D(space, acq, compile_march=mode, **SEM_OPTS)
        assert F.compile_march == mode
        assert F._cudagraphs == (mode in ("reduce-overhead", "max-autotune"))
    with pytest.raises(ValueError, match="compile_march"):
        SEMAcousticPropagator2D(space, acq, compile_march="turbo", **SEM_OPTS)


def test_eager_step_is_not_wrapped():
    """With compilation off, ``_step_callable`` hands back the plain method."""
    src, rec = _geometry()
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp",))
    acq = Acquisition(
        src, rec, NT, DT, wavelet=ricker(F0, NT, DT), src_comp="pr", rec_comp=("pr",)
    )
    F = SEMAcousticPropagator2D(space, acq, **SEM_OPTS)
    assert F._step_callable() == F._step
    assert F._compiled_step is None


def test_warmup_is_noop_without_compile():
    src, rec = _geometry()
    space = ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp",))
    acq = Acquisition(
        src, rec, NT, DT, wavelet=ricker(F0, NT, DT), src_comp="pr", rec_comp=("pr",)
    )
    F = SEMAcousticPropagator2D(space, acq, **SEM_OPTS)
    m = _model([2000.0])[:1]
    F.warmup(m)  # must not raise
    assert F._compiled_step is None


@requires_inductor
@pytest.mark.slow
def test_warmup_inside_no_grad(case):
    """A warm-up called from a no-grad benchmarking block still builds the
    adjoint graph (``warmup`` re-enables grad for that phase)."""
    name, (Prop, space, m, acq, extra) = case
    F = Prop(space, acq, compile_march=True, **dict(SEM_OPTS, **extra))
    with torch.no_grad():
        F.warmup(m.clone().requires_grad_(True), steps=2)
    assert F._compiled_step is not None, f"{name}: warmup did not compile"


@requires_inductor
@pytest.mark.slow
def test_warmup_compiles_and_leaves_grad_alone(case):
    """Warm-up populates the compile cache and never writes ``m.grad``."""
    name, (Prop, space, m, acq, extra) = case
    F = Prop(space, acq, compile_march=True, **dict(SEM_OPTS, **extra))
    m_g = m.clone().requires_grad_(True)
    F.warmup(m_g, steps=2)
    assert F._compiled_step is not None, f"{name}: warmup did not compile"
    assert m_g.grad is None, f"{name}: warmup wrote into m.grad"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
