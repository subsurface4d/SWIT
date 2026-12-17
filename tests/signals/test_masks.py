"""Tests for swit.signals.masks (mute/weight design)."""

from __future__ import annotations

import numpy as np
import pytest

from swit.signals.masks import (
    build_trace_weights,
    design_taper,
    mute_above,
    mute_below,
    mute_offset,
    mute_time_window,
    pick_first_breaks,
)

DT = 0.002
NT = 200


class TestPickFirstBreaks:
    def test_flat_step_onset_exact(self):
        onset = 60
        gather = np.zeros((12, NT))
        gather[:, onset:] = 1.0
        picks = pick_first_breaks(gather, DT, threshold=0.1, smooth=3)
        np.testing.assert_allclose(picks, onset * DT, atol=1e-12)

    def test_moveout_onsets_within_two_samples(self):
        nrec = 24
        onsets = 40 + np.arange(nrec)  # one-sample-per-trace moveout
        gather = np.zeros((nrec, NT))
        for i, n0 in enumerate(onsets):
            gather[i, n0:] = 1.0
        picks = pick_first_breaks(gather, DT, threshold=0.1, smooth=5)
        err_samples = np.abs(picks / DT - onsets)
        assert err_samples.max() <= 2.0

    def test_zero_trace_picks_time_zero(self):
        gather = np.zeros((3, 64))
        gather[0, 10:] = 1.0
        gather[2, 10:] = 1.0
        picks = pick_first_breaks(gather, DT, smooth=1)
        assert picks[1] == 0.0

    def test_gather_stack_shape(self):
        data = np.zeros((2, 6, NT))
        data[..., 50:] = 1.0
        picks = pick_first_breaks(data, DT, smooth=3)
        assert picks.shape == (2, 6)
        np.testing.assert_allclose(picks, 50 * DT)

    def test_1d_input_rejected(self):
        with pytest.raises(ValueError):
            pick_first_breaks(np.zeros(64), DT)


class TestDesignTaper:
    t = np.arange(NT) * DT

    def test_flat_window_and_zeros_outside(self):
        mask = design_taper(self.t, 0.1, 0.2, taper_win=0.02)
        itmin, itmax, length = 50, 100, 10
        np.testing.assert_array_equal(mask[itmin:itmax], 1.0)
        np.testing.assert_array_equal(mask[: itmin - length], 0.0)
        np.testing.assert_array_equal(mask[itmax + length :], 0.0)
        assert mask.min() >= 0.0 and mask.max() <= 1.0

    def test_ramps_monotone_and_continuous(self):
        mask = design_taper(self.t, 0.1, 0.2, taper_win=0.02)
        length = 10
        left = mask[50 - length : 50 + 1]
        right = mask[100 : 100 + length]
        assert np.all(np.diff(left) >= 0)
        assert np.all(np.diff(right) <= 0)
        # taper continuity: steps bounded by the cosine ramp maximum slope
        assert np.abs(np.diff(mask)).max() <= 2.0 / (length - 1)

    def test_per_trace_windows_match_scalar_calls(self):
        t_min = np.array([0.05, 0.10])
        t_max = np.array([0.15, 0.30])
        stacked = design_taper(self.t, t_min, t_max, taper_win=0.02)
        assert stacked.shape == (2, NT)
        for i in range(2):
            single = design_taper(self.t, t_min[i], t_max[i], taper_win=0.02)
            np.testing.assert_array_equal(stacked[i], single)

    def test_window_clamped_to_time_axis(self):
        mask = design_taper(self.t, -0.5, 0.1, taper_win=0.02)
        np.testing.assert_array_equal(mask[:50], 1.0)  # flat from t=0

    def test_inverted_window_raises(self):
        with pytest.raises(ValueError):
            design_taper(self.t, 0.2, 0.1)


class TestMuteAboveBelow:
    picks = np.array([[0.1, 0.2, 0.3], [0.15, 0.25, 0.35]])

    def test_mute_above_geometry(self):
        mask = mute_above(self.picks, DT, NT, taper_win=0.02)
        assert mask.shape == (2, 3, NT)
        length = 10
        for isrc in range(2):
            for irec in range(3):
                ipick = round(self.picks[isrc, irec] / DT)
                trace = mask[isrc, irec]
                assert trace[ipick] == 1.0  # pick sample kept
                np.testing.assert_array_equal(trace[ipick:], 1.0)
                np.testing.assert_array_equal(trace[: ipick - length], 0.0)

    def test_mute_below_geometry(self):
        mask = mute_below(self.picks, DT, NT, taper_win=0.02)
        length = 10
        for isrc in range(2):
            for irec in range(3):
                ipick = round(self.picks[isrc, irec] / DT)
                trace = mask[isrc, irec]
                np.testing.assert_array_equal(trace[: ipick + 1], 1.0)
                np.testing.assert_array_equal(trace[ipick + length + 1 :], 0.0)

    def test_taper_continuity(self):
        mask = mute_above(self.picks, DT, NT, taper_win=0.02)
        assert np.abs(np.diff(mask, axis=-1)).max() <= 2.0 / 9

    def test_pick_at_zero_keeps_everything(self):
        mask = mute_above(np.array([[0.0]]), DT, NT, taper_win=0.02)
        np.testing.assert_array_equal(mask, 1.0)


class TestMuteOffset:
    offsets = np.array([[-300.0, -150.0, -50.0, 50.0, 150.0, 300.0]])

    def test_hard_band(self):
        w = mute_offset(self.offsets, min_offset=100.0, max_offset=200.0)
        np.testing.assert_array_equal(w, [[0, 1, 0, 0, 1, 0]])

    def test_tapered_band_geometry(self):
        offs = np.array([50.0, 75.0, 100.0, 200.0, 225.0, 250.0])
        w = mute_offset(offs, min_offset=100.0, max_offset=200.0, taper=50.0)
        np.testing.assert_allclose(w[[2, 3]], 1.0)
        np.testing.assert_allclose(w[[0, 5]], 0.0)
        assert 0.0 < w[1] < 1.0 and 0.0 < w[4] < 1.0
        np.testing.assert_allclose(w[1], 0.5)  # cosine midpoint
        np.testing.assert_allclose(w[4], 0.5)

    def test_one_sided_bounds(self):
        w_near = mute_offset(self.offsets, min_offset=100.0)
        np.testing.assert_array_equal(w_near, [[1, 1, 0, 0, 1, 1]])
        w_far = mute_offset(self.offsets, max_offset=200.0)
        np.testing.assert_array_equal(w_far, [[0, 1, 1, 1, 1, 0]])


class TestMuteTimeWindow:
    def test_complement_of_design_taper(self):
        t = np.arange(NT) * DT
        keep = design_taper(t, 0.1, 0.2, taper_win=0.02)
        mute = mute_time_window(0.1, 0.2, DT, NT, taper_win=0.02)
        np.testing.assert_allclose(mute, 1.0 - keep, atol=1e-15)

    def test_zero_inside_one_outside(self):
        mask = mute_time_window(0.1, 0.2, DT, NT, taper_win=0.02)
        np.testing.assert_array_equal(mask[50:100], 0.0)
        np.testing.assert_array_equal(mask[:40], 1.0)
        np.testing.assert_array_equal(mask[110:], 1.0)


class TestBuildTraceWeights:
    rec_mask = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    offsets = np.array([[50.0, 150.0, 300.0], [50.0, 150.0, 300.0]])
    picks = np.full((2, 3), 0.1)

    def test_per_trace_only_shape_and_values(self):
        w = build_trace_weights(rec_mask=self.rec_mask)
        assert w.shape == (2, 3)
        np.testing.assert_array_equal(w, self.rec_mask)

    def test_components_multiply(self):
        w = build_trace_weights(
            rec_mask=self.rec_mask,
            offsets=self.offsets,
            min_offset=100.0,
            max_offset=200.0,
        )
        np.testing.assert_array_equal(w, [[0, 1, 0], [0, 1, 0]])

    def test_time_dependent_shape_and_dead_trace(self):
        w = build_trace_weights(
            rec_mask=self.rec_mask,
            picks=self.picks,
            nt=NT,
            dt=DT,
            taper_win=0.02,
        )
        assert w.shape == (2, 3, NT)
        np.testing.assert_array_equal(w[0, 2], 0.0)  # dead trace stays dead
        np.testing.assert_array_equal(w[0, 0], mute_above(0.1, DT, NT, 0.02))

    def test_pick_mute_below(self):
        w = build_trace_weights(
            picks=self.picks, pick_mute="below", nt=NT, dt=DT, taper_win=0.02
        )
        np.testing.assert_array_equal(w[0, 0], mute_below(0.1, DT, NT, 0.02))

    def test_time_window_keep_and_mute(self):
        kept = build_trace_weights(
            rec_mask=self.rec_mask,
            time_window=(0.1, 0.2),
            nt=NT,
            dt=DT,
            taper_win=0.02,
        )
        assert kept.shape == (2, 3, NT)
        np.testing.assert_array_equal(kept[1, 0, 50:100], 1.0)
        np.testing.assert_array_equal(kept[1, 0, :40], 0.0)
        muted = build_trace_weights(
            rec_mask=self.rec_mask,
            time_window=(0.1, 0.2),
            time_window_mute=True,
            nt=NT,
            dt=DT,
            taper_win=0.02,
        )
        np.testing.assert_array_equal(muted[1, 0, 50:100], 0.0)

    def test_weight_range_and_taper_continuity(self):
        w = build_trace_weights(
            rec_mask=self.rec_mask,
            picks=self.picks,
            nt=NT,
            dt=DT,
            taper_win=0.02,
        )
        assert w.min() >= 0.0 and w.max() <= 1.0
        assert np.abs(np.diff(w, axis=-1)).max() <= 2.0 / 9

    def test_validation_errors(self):
        with pytest.raises(ValueError):
            build_trace_weights()  # no components
        with pytest.raises(ValueError):
            build_trace_weights(picks=self.picks)  # missing nt/dt
        with pytest.raises(ValueError):
            build_trace_weights(
                rec_mask=self.rec_mask, offsets=np.zeros((3, 2))
            )  # shape mismatch
        with pytest.raises(ValueError):
            build_trace_weights(rec_mask=np.ones(3))  # not 2-D
        with pytest.raises(ValueError):
            build_trace_weights(picks=self.picks, pick_mute="sideways", nt=NT, dt=DT)
        with pytest.raises(ValueError):
            build_trace_weights(time_window=(0.1, 0.2), nt=NT, dt=DT)


def test_design_taper_window_beyond_the_record_is_all_zero():
    """A per-trace window past the last sample must not overflow the ramp."""
    from swit.signals.masks import design_taper

    t = np.arange(200) * 0.001
    m = design_taper(t, np.array([0.05, 0.5]), np.array([0.08, 0.6]), 0.075)
    assert m.shape == (2, 200)
    assert m[0].max() == 1.0
    assert np.all(m[1] == 0.0)  # window starts after t[-1] = 0.199 s
