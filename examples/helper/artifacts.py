"""SWIT I/O for example artifacts; call save_inversion on every rank."""

from pathlib import Path

import json

import numpy as np
import torch

from swit import io
from swit.core import distributed
from swit.core.spaces import VectorSpace


def write_array(path, data, space=None):
    """Save an array with its space, or explicit anonymous axes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(data, torch.Tensor):
        data = torch.as_tensor(np.asarray(data).copy())
    data = data.detach().cpu()
    if not (data.is_floating_point() or data.is_complex()):
        data = data.to(torch.float64)
    space = space or VectorSpace(
        data.shape, label=path.stem, kind="complex" if data.is_complex() else "real"
    )
    io.write(path, space, data)


def read_array(path):
    """Read a numeric input through SWIT I/O on CPU."""
    return io.read(path, device="cpu")[1].numpy()


def write_bundle(path, **arrays):
    """Persist a stage as one HDF5 file per named array."""
    if distributed.is_main():
        root = Path(path).with_suffix("")
        metadata = {}
        for name, data in arrays.items():
            if isinstance(data, (str, bool)) or data is None:
                metadata[name] = data
            else:
                write_array(root / f"{name}.h5", data)
        if metadata:
            root.mkdir(parents=True, exist_ok=True)
            (root / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def read_bundle(path):
    """Load a stage previously written with write_bundle."""
    root = Path(path).with_suffix("")
    files = sorted(root.glob("*.h5"))
    if not files:
        raise FileNotFoundError(
            f"No saved stage at {root}; run the preceding stage first"
        )
    arrays = {p.stem: read_array(p) for p in files}
    metadata = root / "metadata.json"
    if metadata.exists():
        arrays.update(json.loads(metadata.read_text()))
    return arrays


@torch.no_grad()
def save_inversion(
    folder,
    problem,
    result,
    m_obs,
    d_obs,
    *,
    m_int=None,
    bounds=None,
    m_mask=None,
    d_mask=None,
    obs_space=None,
):
    """Save physical models/data and parameter-space masks/bounds for one case.

    Missing masks mean all entries are active; missing bounds mean unbounded.
    Predictions stay in physical data units. The misfit map uses the problem's
    preprocessing and loss. Every rank predicts; rank zero alone writes.
    """
    root = Path(folder)
    x_int = problem.m0 if m_int is None else m_int
    if x_int is None:
        raise ValueError("Supply the initial parameter tensor as m_int")
    x_fwi = result.m
    M = problem.map
    m_int_phy = M(x_int) if M is not None else x_int
    m_fwi = M(x_fwi) if M is not None else x_fwi
    d_int = problem.simulate(x_int, preprocessed=False)
    d_fwi = problem.simulate(x_fwi, preprocessed=False)
    if not distributed.is_main():
        return
    space_phy, data_space = problem.F.domain, problem.F.range
    for name, data in [("m_obs", m_obs), ("m_int", m_int_phy), ("m_fwi", m_fwi)]:
        write_array(
            root / f"{name}.h5",
            data,
            (obs_space or space_phy) if name == "m_obs" else space_phy,
        )
    for name, data in [("d_obs", d_obs), ("d_int", d_int), ("d_fwi", d_fwi)]:
        write_array(root / f"{name}.h5", data, data_space)
    space_opt = problem.parameter_space
    lower, upper = (-float("inf"), float("inf")) if bounds is None else bounds
    for name, value in [
        ("m_lb", lower),
        ("m_up", upper),
        ("m_mask", 1.0 if m_mask is None else m_mask),
    ]:
        value = torch.as_tensor(value, device=x_int.device, dtype=x_int.dtype)
        write_array(
            root / f"{name}.h5", torch.broadcast_to(value, space_opt.shape), space_opt
        )
    indices = list(range(problem.nsrc)) if problem.store is not None else None
    loss_mask = problem._mask_batch(indices)
    if d_mask is None and loss_mask is not None:
        d_mask = loss_mask
    if d_mask is None:
        shape = (
            (data_space.nsrc, data_space.nrec)
            if hasattr(data_space, "nsrc")
            else d_obs.shape[:-1]
        )
        d_mask = torch.ones(shape, device=d_obs.device, dtype=d_obs.dtype)
    write_array(root / "d_mask.h5", d_mask)
    W = problem.preprocessor
    syn_loss = W(d_fwi) if W is not None else d_fwi
    obs_loss = W(d_obs) if W is not None else d_obs
    # Preprocessing weights are already applied; use only the loss mask here.
    misfit_map = problem.misfit_fn.trace_map(syn_loss, obs_loss, mask=loss_mask)
    write_array(root / "misfit_map.h5", misfit_map)
    write_array(root / "loss_history.h5", result.J_history)
    if M is not None:
        write_array(root / "parameters_int.h5", x_int, space_opt)
        write_array(root / "parameters_fwi.h5", x_fwi, space_opt)


@torch.no_grad()
def save_forward(folder, space_phy, m_obs, data_space, d_syn):
    """Save a forward-only case without inventing inversion results."""
    if distributed.is_main():
        write_array(Path(folder) / "m_obs.h5", m_obs, space_phy)
        write_array(Path(folder) / "d_syn.h5", d_syn, data_space)
