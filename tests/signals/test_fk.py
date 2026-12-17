"""Tests for swit.signals.fk (f-k transform/separations)."""

from __future__ import annotations

import numpy as np
import pytest

from swit.signals.fk import (
    fk_filter,
    fk_forward,
    fk_inverse,
    separate_down_p,
    separate_p_s,
    separate_up_down,
)

DT = 0.002
DX = 5.0
NX = 24
NT = 128


def _ricker(t, f0, t0):
    a = (np.pi * f0 * (t - t0)) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _dipping_event(velocity: float, t0: float) -> np.ndarray:
    """Linear event with arrival time ``t0 + x / velocity`` (signed v)."""
    t = np.arange(NT) * DT
    x = np.arange(NX) * DX
    return np.stack([_ricker(t, 25.0, t0 + xi / velocity) for xi in x])


def _energy(d: np.ndarray) -> float:
    return float(np.sum(d**2))


class TestForwardInverse:
    def test_roundtrip_identity(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((16, 40))
        fk, _, _ = fk_forward(data, DT, DX)
        back = fk_inverse(fk).real
        np.testing.assert_allclose(back, data, atol=1e-12)

    def test_padded_roundtrip_crops_to_original(self):
        rng = np.random.default_rng(1)
        data = rng.standard_normal((16, 40))
        fk, _, _ = fk_forward(data, DT, DX, new_shape=(48, 120))
        back = fk_inverse(fk, new_shape=data.shape).real
        np.testing.assert_allclose(back, data, atol=1e-12)

    def test_axes_are_centered_and_scaled(self):
        data = np.zeros((16, 40))
        fk, k_axis, f_axis = fk_forward(data, DT, DX)
        assert fk.shape == (16, 40)
        assert np.all(np.diff(k_axis) > 0) and np.all(np.diff(f_axis) > 0)
        assert k_axis[16 // 2] == 0.0 and f_axis[40 // 2] == 0.0
        np.testing.assert_allclose(np.diff(f_axis), 1.0 / (40 * DT))
        np.testing.assert_allclose(np.diff(k_axis), 1.0 / (16 * DX))

    def test_non_2d_rejected(self):
        with pytest.raises(ValueError):
            fk_forward(np.zeros(8), DT, DX)
        with pytest.raises(ValueError):
            fk_inverse(np.zeros(8))


class TestFkFilter:
    def test_eliminate_plus_extract_is_identity(self):
        rng = np.random.default_rng(2)
        data = rng.standard_normal((NX, NT))
        kept = fk_filter(data, DT, DX, 1000.0, 2000.0, mode="eliminate")
        cut = fk_filter(data, DT, DX, 1000.0, 2000.0, mode="extract")
        np.testing.assert_allclose(kept + cut, data, atol=1e-10)

    def test_fan_removes_in_band_event(self):
        event = _dipping_event(1500.0, 0.06)
        resid = fk_filter(
            event, DT, DX, 1000.0, 2000.0, mode="eliminate", pad_x=2, pad_t=2
        )
        kept = fk_filter(
            event, DT, DX, 1000.0, 2000.0, mode="extract", pad_x=2, pad_t=2
        )
        # With a hard mask and 2x padding, energy that rings into the
        # (cropped) pad zone caps "extract" retention on this small
        # 24-trace aperture: kept ~ 0.47 E, resid ~ 0.17 E. The mirrored
        # fan retains < 0.01 E, so the fan is still strongly selective.
        assert _energy(resid) < 0.25 * _energy(event)
        assert _energy(kept) > 0.4 * _energy(event)
        mirrored = fk_filter(
            event, DT, DX, -2000.0, -1000.0, mode="extract", pad_x=2, pad_t=2
        )
        assert _energy(mirrored) < 0.01 * _energy(event)

    def test_out_of_band_event_untouched_by_eliminate(self):
        event = _dipping_event(4000.0, 0.06)
        out = fk_filter(
            event, DT, DX, 500.0, 1000.0, mode="eliminate", pad_x=2, pad_t=2
        )
        np.testing.assert_allclose(_energy(out), _energy(event), rtol=0.05)

    def test_invalid_options_raise(self):
        data = np.zeros((8, 16))
        with pytest.raises(ValueError):
            fk_filter(data, DT, DX, 0.0, 1.0, mode="banish")
        with pytest.raises(ValueError):
            fk_filter(data, DT, DX, 0.0, 1.0, smooth="median")

    def test_smoothed_masks_still_real_output(self):
        rng = np.random.default_rng(3)
        data = rng.standard_normal((12, 32))
        for smooth, kw in (
            ("gaussian", {"gaussian_sigma": 2.0}),
            ("uniform", {"uniform_size": 3}),
        ):
            out = fk_filter(data, DT, DX, 500.0, 2000.0, smooth=smooth, **kw)
            assert out.shape == data.shape
            assert np.isrealobj(out)


class TestSeparateUpDown:
    def test_downgoing_event_lands_in_down(self):
        down = _dipping_event(+1500.0, 0.06)  # arrival later at larger x
        up_part, down_part = separate_up_down(down, DT, DX)
        e_up, e_dw = _energy(up_part), _energy(down_part)
        assert e_dw > 5.0 * e_up
        assert e_dw > 0.3 * _energy(down)

    def test_upgoing_event_lands_in_up(self):
        up = _dipping_event(-1500.0, 0.14)  # arrival earlier at larger x
        up_part, down_part = separate_up_down(up, DT, DX)
        e_up, e_dw = _energy(up_part), _energy(down_part)
        assert e_up > 5.0 * e_dw
        assert e_up > 0.3 * _energy(up)

    def test_mixed_field_splits_both_ways(self):
        mixed = _dipping_event(+1500.0, 0.06) + _dipping_event(-1500.0, 0.14)
        up_part, down_part = separate_up_down(mixed, DT, DX)
        assert _energy(up_part) > 0.1 * _energy(mixed)
        assert _energy(down_part) > 0.1 * _energy(mixed)
        assert up_part.shape == down_part.shape == mixed.shape


class TestSeparatePS:
    def test_outputs_are_exact_complements(self):
        rng = np.random.default_rng(4)
        data = rng.standard_normal((NX, NT))
        p, s = separate_p_s(data, DT, DX, vmin=800.0)
        np.testing.assert_allclose(p + s, data, atol=1e-8)

    def test_fast_event_in_p_slow_event_in_s(self):
        fast = _dipping_event(3000.0, 0.06)
        slow = _dipping_event(400.0, 0.02)
        p_fast, s_fast = separate_p_s(fast, DT, DX, vmin=800.0)
        p_slow, s_slow = separate_p_s(slow, DT, DX, vmin=800.0)
        assert _energy(p_fast) > 5.0 * _energy(s_fast)
        assert _energy(s_slow) > 5.0 * _energy(p_slow)


class TestSeparateDownP:
    def test_keeps_fast_downgoing_energy_only(self):
        fast_down = _dipping_event(+3000.0, 0.06)
        slow_down = _dipping_event(+400.0, 0.02)
        up = _dipping_event(-3000.0, 0.14)
        e_fd = _energy(separate_down_p(fast_down, DT, DX, vmin=800.0))
        e_sd = _energy(separate_down_p(slow_down, DT, DX, vmin=800.0))
        e_up = _energy(separate_down_p(up, DT, DX, vmin=800.0))
        # On this short 24-trace aperture a 3000 m/s event carries much
        # energy near k = 0 (apparent v > 9000), which the 200-9000 fan
        # excludes, and the sigma-11 mask blur leaks some upgoing energy
        # across k = 0: measured ratios are ~6.4x (vs slow) and ~2.8x
        # (vs upgoing) for the frozen cascade.
        assert e_fd > 5.0 * e_sd
        assert e_fd > 2.0 * e_up

    def test_returns_single_array_same_shape(self):
        data = np.zeros((8, 32))
        out = separate_down_p(data, DT, DX, vmin=500.0)
        assert isinstance(out, np.ndarray)
        assert out.shape == data.shape
