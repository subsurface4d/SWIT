"""Wavelet estimation must retain physical amplitudes and explicit masks."""

import numpy as np
import pytest
import torch

from swit.core import runtime
from swit.core.acquisition import Acquisition
from swit.core.spaces import VectorSpace
from swit.operators.base import Operator
from swit.problem.preprocessors import TraceNormalizer
from swit.problem.problem import Problem
from swit.workflow.runner import Runner
from swit.workflow.schema import Config


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("use_mask", [False, True])
def test_wavelet_recovers_amplitude_with_normalization(normalize, use_mask):
    with runtime.use(device="cpu", dtype="float64"):
        w = np.zeros(32)
        w[8] = 1.0  # flat spectrum: exact stabilized Wiener factor is known
        acq = Acquisition(
            src_coord=np.array([[0.0, 0.0]]),
            rec_coord=np.array([[0.0, 10.0], [0.0, 20.0]]),
            nt=32,
            dt=0.01,
            wavelet=w,
        )

        class Source(Operator):
            def __init__(self):
                super().__init__(VectorSpace((1,)), acq.data_space)
                self.register_buffer("wavelet", torch.tensor(w))

            def forward(self, m, **kw):
                return (m * self.wavelet).reshape(1, 1, 1, -1).expand(self.range.shape)

        original_wavelet = acq.wavelet.copy()
        F = Source()
        m = F.domain.ones()
        obs = 10 * F(m)
        mask = None
        if use_mask:
            obs[:, :, 1] *= 100  # excluded receiver must not bias the estimate
            mask = torch.ones_like(obs)
            mask[:, :, 1] = 0
        pre = TraceNormalizer(F.range, method="max") if normalize else None
        problem = Problem(F, obs, m, preprocessor=pre)
        cfg = Config.model_validate(
            {
                "device": "cpu",
                "dtype": "float64",
                "problem": {"wavelet": {"use_mask": use_mask, "taper_percent": 0.0}},
            }
        )
        updated = Runner(cfg)._update_wavelet(cfg, problem, m, obs, acq, mask)
        np.testing.assert_allclose(updated.wavelet, w[None] * (10 / 1.01), atol=1e-10)
        np.testing.assert_array_equal(acq.wavelet, original_wavelet)
