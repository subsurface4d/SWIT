"""Plot saved example artifacts without importing or running a simulation."""

from pathlib import Path

import numpy as np
import torch

from swit import io, viewer
from swit.core.spaces import DataSpace, ModelSpace


def plot_results(folder):
    """Read saved HDF5 tensors on CPU and write interactive HTML figures."""
    root = Path(folder)
    files = sorted(root.rglob("*.h5"))
    if not files:
        raise FileNotFoundError(f"No results in {root}; run the numbered compute script(s) first")
    figures = root.parent / "figures"
    qc = viewer.Viewer(path=figures, html_path=figures / "html")
    for path in files:
        if path.stem in ("survey", "survey_updated"):
            continue
        space, data = io.read(path, device="cpu")
        name = "_".join(path.relative_to(root).with_suffix("").parts)
        if not data.numel() or not bool(torch.isfinite(data).all()):
            continue  # unbounded m_lb/m_up are deliberately +/- infinity
        if isinstance(space, ModelSpace):
            for field in space.fields:
                fig = viewer.plot_model(data, space, field=field, titles=path.stem)
                qc.save(fig, f"{name}_{field}", png=False)
        elif isinstance(space, DataSpace):
            fig = viewer.plot_data(data, space, isrc=space.nsrc // 2, titles=path.stem)
            qc.save(fig, name, png=False)
        else:
            array = data.numpy().squeeze()
            if array.ndim == 0:
                continue
            if path.stem == "samples" and array.ndim >= 2:
                samples = array.reshape(-1, array.shape[-1])
                if samples.shape[1] >= 2:
                    fig = viewer.scatter(
                        samples[:5000, 0],
                        samples[:5000, 1],
                        xlabel="parameter 0",
                        ylabel="parameter 1",
                        titles="posterior draws",
                    )
                else:
                    fig = viewer.hist(samples[:, 0], titles="posterior draws")
            elif array.ndim == 1:
                fig = viewer.line(array, titles=path.stem)
            elif array.ndim == 2:
                fig = viewer.image(array, titles=path.stem)
            else:
                # Ensemble tensors: show uncertainty per flattened parameter.
                samples = array.reshape(-1, array.shape[-1])
                fig = viewer.line(np.std(samples, axis=0), titles=f"{path.stem}: std")
            qc.save(fig, name, png=False)
    histories, labels = [], []
    for path in sorted(root.rglob("loss_history.h5")):
        histories.append(io.read(path, device="cpu")[1].numpy())
        labels.append(str(path.parent.relative_to(root)))
    if histories:
        qc.save(
            viewer.plot_loss_curve(histories, labels=labels), "convergence", png=False
        )
    for path in sorted(root.rglob("m_fwi.h5")):
        case = path.parent
        paths = [case / f"{name}.h5" for name in ("m_obs", "m_int", "m_fwi")]
        if not all(p.exists() for p in paths):
            continue
        loaded = [io.read(p, device="cpu") for p in paths]
        space = loaded[-1][0]
        prefix = "_".join(case.relative_to(root).parts) or "fwi"
        if (
            isinstance(space, ModelSpace)
            and len(space.n) == 2
            and all(s == space for s, _ in loaded)
        ):
            for field in space.fields:
                fig = viewer.plot_model(
                    [d for _, d in loaded],
                    space,
                    field=field,
                    titles=["observed model", "initial model", "FWI model"],
                )
                qc.save(fig, f"{prefix}_models_{field}", png=False)
        obs_path, fit_path = case / "d_obs.h5", case / "d_fwi.h5"
        if obs_path.exists() and fit_path.exists():
            ds, observed = io.read(obs_path, device="cpu")
            _, fitted = io.read(fit_path, device="cpu")
            if isinstance(ds, DataSpace):
                fig = viewer.plot_data_comparison(
                    observed, fitted, ds, mode="RES", isrc=ds.nsrc // 2
                )
                qc.save(fig, f"{prefix}_data_fit", png=False)
    print(f"Figures written to {figures}")
