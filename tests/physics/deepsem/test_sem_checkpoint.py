"""Equivalence tests for SEM gradient checkpointing.

Run in the ``swit`` environment (needs torch):

    pytest tests/physics/deepsem/test_sem_checkpoint.py -v
    # or, standalone:
    python tests/physics/deepsem/test_sem_checkpoint.py

Asserts, for the acoustic ('pr'), elastic point-force ('fz'), and elastic
moment-tensor ('mt') SEM propagators, that with ``checkpoint_segments`` on:

- the forward output is *bitwise identical* to the uncheckpointed march
  (the chunked loop runs the same ops in the same order, CPU float64);
- the model gradient matches to float64 round-off;
- ``simulate()`` (no-grad) is unaffected.
"""

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import ModelSpace
from swit.physics.deepsem import SEMAcousticPropagator2D, SEMElasticPropagator2D
from swit.signals.wavelets import ricker

runtime.set_device("cpu")
runtime.set_dtype(torch.float64)

NZ, NX, D = 24, 24, 10.0
NT, DT, F0 = 180, 1.0e-3, 12.0
SEM_OPTS = {"degree": 3}


def _geometry():
    src = np.array([[NZ // 2 * D, 3 * D], [NZ // 3 * D, 4 * D]])
    rec_z = np.linspace(3 * D, (NZ - 3) * D, 10)
    rec = np.stack([rec_z, np.full_like(rec_z, (NX - 3) * D)], axis=1)
    return src, rec


def _model(fields_values):
    m = torch.stack([torch.full((NZ, NX), float(v)) for v in fields_values]).to(
        torch.float64
    )
    gen = torch.Generator().manual_seed(7)
    return m * (1.0 + 0.02 * torch.randn(m.shape, generator=gen, dtype=m.dtype))


def _cases():
    src, rec = _geometry()
    w = ricker(F0, NT, DT, amp0=1e5)
    acoustic = (
        SEMAcousticPropagator2D,
        ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp", "ro")),
        _model([2000.0, 2000.0]),
        Acquisition(src, rec, NT, DT, wavelet=w, src_comp="pr", rec_comp=("pr",)),
    )
    e_space = ModelSpace(n=(NZ, NX), d=(D, D), fields=("vp", "vs", "ro"))
    e_model = _model([2000.0, 1155.0, 2000.0])
    elastic_f = (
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
    )
    mt = np.array([[[1.0, 0.0, 0.5], [0.0, 0.0, 0.0], [0.5, 0.0, 1.0]]] * 2) * 1e9
    elastic_mt = (
        SEMElasticPropagator2D,
        e_space,
        e_model,
        Acquisition(
            src,
            rec,
            NT,
            DT,
            wavelet=ricker(F0, NT, DT, amp0=1.0),
            src_comp="mt",
            rec_comp=("vz", "vx"),
            moment_tensor=mt,
        ),
    )
    return {"acoustic_pr": acoustic, "elastic_fz": elastic_f, "elastic_mt": elastic_mt}


@pytest.fixture(params=list(_cases()), scope="module")
def case(request):
    return request.param, _cases()[request.param]


def _forward_and_grad(F, m):
    m = m.clone().requires_grad_(True)
    d = F(m)
    J = (d**2).sum()
    J.backward()
    return d.detach(), m.grad.detach()


@pytest.mark.parametrize("segments", [4, 13])
def test_checkpoint_matches_plain(case, segments):
    name, (Prop, space, m, acq) = case
    F = Prop(space, acq, **SEM_OPTS)

    F.checkpoint_segments = 0
    d0, g0 = _forward_and_grad(F, m)
    F.checkpoint_segments = segments
    d1, g1 = _forward_and_grad(F, m)

    assert torch.equal(d0, d1), (
        f"{name}: forward output differs under checkpointing "
        f"(max abs diff {(d0 - d1).abs().max():.3e})"
    )
    gdiff = float((g0 - g1).abs().max() / g0.abs().max())
    assert gdiff < 1e-12, f"{name}: gradient mismatch, rel diff {gdiff:.3e}"


def test_simulate_unaffected(case):
    name, (Prop, space, m, acq) = case
    F = Prop(space, acq, checkpoint_segments=8, **SEM_OPTS)
    d_ckpt = F.simulate(m)
    F.checkpoint_segments = 0
    d_plain = F.simulate(m)
    assert torch.equal(d_ckpt, d_plain), f"{name}: simulate() differs"


def test_shot_subset_and_wavelet_override(case):
    _name, (Prop, space, m, acq) = case
    if acq.src_comp == "mt":
        pytest.skip("wavelet override exercised on force/pressure sources")
    F = Prop(space, acq, checkpoint_segments=5, **SEM_OPTS)
    m1 = m.clone().requires_grad_(True)
    w = torch.as_tensor(acq.wavelet, dtype=torch.float64) * 0.5
    d = F(m1, shot_idxs=[1], wavelet=w)
    d.sum().backward()
    assert d.shape[1] == 1 and m1.grad is not None


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
