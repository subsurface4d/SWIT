"""Posterior save/load contract: arviz-optional persistence.

``save`` always writes the raw samples to ``samples.h5`` (plain HDF5)
and adds the ArviZ NetCDF only when arviz is importable; ``load``
prefers ``samples.h5`` and falls back to ``posterior.nc`` for netcdf-only
directories. ``metadata.json`` carries no ``format_version`` (aligned
with the io layer's versioning policy).
"""

from __future__ import annotations

import json

import pytest
import torch

import swit.solver.bayes.posterior as posterior_mod
from swit.core.spaces import ModelSpace
from swit.solver.bayes.posterior import Posterior


@pytest.fixture()
def post():
    space = ModelSpace(n=(3, 4), d=(10.0, 10.0), fields=["vp"])
    samples = torch.randn(2, 5, 1, 3, 4, dtype=torch.float64)
    return Posterior(
        samples=samples, kind="mcmc", model_space=space, metadata={"seed": 7}
    )


@pytest.fixture()
def no_arviz(monkeypatch):
    """Simulate an environment without arviz."""

    def raise_import():
        raise ImportError("arviz disabled for this test")

    monkeypatch.setattr(posterior_mod, "_arviz", raise_import)


def test_roundtrip_with_arviz(post, tmp_path):
    out = post.save(tmp_path / "posterior")
    names = {f.name for f in out.iterdir()}
    assert {"samples.h5", "posterior.nc", "metadata.json", "mean.h5"} <= names
    back = Posterior.load(out)
    assert torch.equal(back.samples, post.samples)
    assert back.samples.dtype == post.samples.dtype
    assert back.kind == "mcmc"
    assert back.metadata["seed"] == 7
    assert tuple(back.model_space.shape) == tuple(post.model_space.shape)


def test_roundtrip_without_arviz(post, tmp_path, no_arviz):
    out = post.save(tmp_path / "posterior")
    names = {f.name for f in out.iterdir()}
    assert "samples.h5" in names
    assert "posterior.nc" not in names
    back = Posterior.load(out)
    assert torch.equal(back.samples, post.samples)


def test_metadata_has_no_format_version(post, tmp_path):
    out = post.save(tmp_path / "posterior")
    payload = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert "format_version" not in payload
    assert payload["format"] == "swit-posterior"
    assert payload["metadata"]["seed"] == 7


def test_netcdf_only_directory_loads(post, tmp_path):
    """Directories written before samples.h5 existed keep loading."""
    out = post.save(tmp_path / "posterior")
    (out / "samples.h5").unlink()
    payload = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    payload["files"]["samples"] = "posterior.nc"  # old on-disk contract
    del payload["files"]["arviz"]
    (out / "metadata.json").write_text(json.dumps(payload), encoding="utf-8")
    back = Posterior.load(out)
    assert torch.equal(back.samples, post.samples)


def test_svgd_layout_roundtrip(tmp_path):
    space = ModelSpace(n=(3, 4), d=(10.0, 10.0), fields=["vp"])
    samples = torch.randn(6, 1, 3, 4)
    post = Posterior(samples=samples, kind="svgd", model_space=space)
    back = Posterior.load(post.save(tmp_path / "posterior"))
    assert torch.equal(back.samples, samples)
    assert back.kind == "svgd"
