"""Shared pytest fixtures for the SWIT test suite.

Provides repo paths and toy physical fixtures: a small ``ModelSpace``,
regular and irregular ``Acquisition``s, and a layered velocity model.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def toy_model_space():
    """Small 2-D vp model space (fast for law/IO tests)."""
    from swit.core.spaces import ModelSpace

    return ModelSpace(n=(20, 30), d=(10.0, 10.0), fields=["vp"])


@pytest.fixture()
def toy_layered_model(toy_model_space):
    """Three-layer vp model tensor in ``toy_model_space``."""
    import torch

    m = toy_model_space.zeros()
    m[:, :7, :] = 1500.0
    m[:, 7:14, :] = 2500.0
    m[:, 14:, :] = 3500.0
    assert torch.isfinite(m).all()
    return m


@pytest.fixture()
def toy_acquisition():
    """Regular 2-D acquisition matching ``toy_model_space``."""
    import numpy as np

    from swit.core.acquisition import Acquisition

    nt = 64
    dt = 0.002
    wavelet = np.zeros(nt)
    wavelet[8] = 1.0
    return Acquisition.regular_2d(
        nsrc=3,
        src_x0=20.0,
        src_dx=100.0,
        src_z=10.0,
        nrec=11,
        rec_x0=0.0,
        rec_dx=29.0,
        rec_z=10.0,
        nt=nt,
        dt=dt,
        wavelet=wavelet,
    )


@pytest.fixture()
def toy_irregular_acquisition(toy_acquisition):
    """Same layout with a rec_mask marking zero-filled pad traces."""
    import numpy as np

    acq = toy_acquisition
    mask = np.ones((acq.nsrc, acq.nrec), dtype=bool)
    mask[0, 7:] = False  # shot 0: only 7 live receivers
    mask[2, :2] = False  # shot 2: first two dead
    return acq.replace(rec_mask=mask)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Repository root directory."""
    return REPO_ROOT
