"""Tests for the subplot/scene synchronization recipes.

These functions mutate a figure in place and never import plotly, so the
tests build tiny ``make_subplots`` figures and assert on axis ``matches``
links, aspect locking, crosshair shapes and shared 3-D cameras.
"""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from swit.viewer import sync


def _two_panel():
    return make_subplots(rows=1, cols=2)


def test_link_2d_matches_axes_and_no_aspect_lock():
    fig = _two_panel()
    sync.link_2d(fig)
    xaxes = list(fig.select_xaxes())
    yaxes = list(fig.select_yaxes())
    # first axis is the anchor; subsequent ones match it
    assert xaxes[1].matches == "x"
    assert yaxes[1].matches == "y"
    # no aspect -> no scaleanchor
    assert all(ax.scaleanchor is None for ax in yaxes)


def test_link_2d_aspect_locks_scaleanchor():
    fig = _two_panel()
    sync.link_2d(fig, aspect=1.0)
    for ax in fig.select_yaxes():
        assert ax.scaleanchor == "x"
        assert ax.scaleratio == 1.0


def test_link_time_matches_all_but_first():
    fig = _two_panel()
    sync.link_time(fig)
    xaxes = list(fig.select_xaxes())
    yaxes = list(fig.select_yaxes())
    assert xaxes[0].matches is None
    assert xaxes[1].matches == "x"
    assert yaxes[1].matches == "y"


def test_link_3d_shares_camera_and_pins_uirevision():
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
    )
    sync.link_3d(fig)
    assert fig.layout.uirevision == "constant"
    assert fig.layout.scene.camera.eye.x == 1.7
    assert fig.layout.scene2.camera.eye.x == 1.7


def test_link_3d_custom_camera():
    fig = make_subplots(rows=1, cols=1, specs=[[{"type": "scene"}]])
    sync.link_3d(fig, camera={"eye": {"x": 2.0, "y": 2.0, "z": 2.0}})
    assert fig.layout.scene.camera.eye.x == 2.0


def test_link_slices_roles_link_shared_axes():
    fig = make_subplots(rows=2, cols=2)
    roles = {
        (1, 1): ("x", "y"),
        (2, 1): ("x", "z"),
        (2, 2): ("y", "z"),
    }
    sync.link_slices(fig, roles)
    # panel (2,1) x-role == panel (1,1) x-role -> matches the map view's x
    assert fig.layout.xaxis3.matches == "x"


def test_link_slices_draws_crosshairs():
    fig = make_subplots(rows=2, cols=2)
    roles = {
        (1, 1): ("x", "y"),
        (2, 1): ("x", "z"),
        (2, 2): ("y", "z"),
    }
    sync.link_slices(
        fig,
        roles,
        positions={"x": 1.0, "y": 2.0, "z": 3.0},
        extents={"x": (0.0, 5.0), "y": (0.0, 5.0), "z": (0.0, 5.0)},
    )
    assert len(fig.layout.shapes) > 0


def test_link_slices_empty_roles_is_noop():
    fig = go.Figure()
    assert sync.link_slices(fig, {}) is fig
