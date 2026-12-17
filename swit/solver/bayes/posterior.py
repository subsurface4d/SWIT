"""The ``Posterior`` output written by every inference strategy.

One standardized result object for MCMC, VI, and SVGD: the raw samples,
reduction methods that return model-space tensors (mean/std/quantile), an
ArviZ bridge, and the on-disk ``posterior/`` directory contract —
``samples.h5`` (plain HDF5, the source of truth) + summary-map HDF5
files (``swit-h5``, renderable by the viewer like any model)
+ ``metadata.json``, plus an ArviZ NetCDF ``posterior.nc`` written
additionally when arviz is importable.

ArviZ loads lazily (like Pyro); constructing, reducing, and persisting a
``Posterior`` needs neither — arviz is only required to *load* a
directory that holds ``posterior.nc`` alone.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch

from swit.core.spaces import VectorSpace
from swit.io import hdf5

__all__ = ["Posterior"]

_ARVIZ_HINT = (
    "posterior serialization/diagnostics require the optional dependency "
    "'arviz'. Install it with: pip install pyro-ppl arviz"
)

_KINDS = ("mcmc", "vi", "svgd", "laplace")
_NETCDF = "posterior.nc"
_SAMPLES_H5 = "samples.h5"
_METADATA = "metadata.json"
_QUANTILES = (0.05, 0.5, 0.95)


def _arviz() -> Any:
    """Import and return ``arviz`` lazily (same [bayes] extra as Pyro).

    Raises
    ------
    ImportError
        If arviz is not installed (``pip install pyro-ppl arviz``).
    """
    try:
        import arviz
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise ImportError(_ARVIZ_HINT) from exc
    return arviz


def _jsonable(value: Any) -> Any:
    """Best-effort conversion of metadata values to JSON-safe types."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, torch.Tensor):
        if value.numel() <= 10_000:
            return value.detach().cpu().tolist()
        return f"<tensor shape={tuple(value.shape)}>"
    if isinstance(value, np.ndarray):
        if value.size <= 10_000:
            return value.tolist()
        return f"<array shape={value.shape}>"
    if isinstance(value, np.integer | np.floating | np.bool_):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _quantile_name(q: float) -> str:
    """File/key stem for a quantile, e.g. ``0.05 -> 'q05'``."""
    return f"q{round(float(q) * 100):02d}"


@dataclass
class Posterior:
    """Posterior samples plus metadata — the standardized output.

    Parameters
    ----------
    samples : torch.Tensor
        ``(chains, draws, *model_shape)`` for ``kind="mcmc"``,
        ``(1, n_samples, *model_shape)`` for ``kind="vi"`` and
        ``kind="laplace"``, or ``(particles, *model_shape)`` for
        ``kind="svgd"``. Stored on CPU by the strategies.
    kind : str
        One of ``"mcmc" | "vi" | "svgd" | "laplace"``.
    model_space : VectorSpace
        Space of a single draw (typically a
        :class:`~swit.core.spaces.ModelSpace`); shapes the summary maps.
    metadata : dict
        Seeds, options, ELBO history, acceptance statistics, runtime state
        (``swit.core.runtime.get_state()``), ... — JSON-sanitized on save.

    Examples
    --------
    >>> post = swit.solver.bayes.sample(problem, chains=4)  # doctest: +SKIP
    >>> m_mean = post.mean()                                # doctest: +SKIP
    >>> post.save("results/run-0/posterior")                # doctest: +SKIP
    """

    samples: torch.Tensor
    kind: str
    model_space: VectorSpace
    metadata: dict[str, Any] = field(default_factory=dict)

    #: Pyro latent-site name shared by every strategy.
    site: ClassVar[str] = "m"

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}, got {self.kind!r}")
        shape = tuple(self.model_space.shape)
        ndim = len(shape)
        got = tuple(self.samples.shape)
        lead = 1 if self.kind == "svgd" else 2
        if self.samples.dim() != ndim + lead or got[lead:] != shape:
            raise ValueError(
                f"samples shape {got} does not match kind={self.kind!r} "
                f"layout: expected {lead} leading sample dim(s) + model "
                f"shape {shape}"
            )

    # ------------------------------------------------------------------
    # Reductions -> model-space tensors
    # ------------------------------------------------------------------
    @property
    def n_draws(self) -> int:
        """Total number of draws pooled over chains/particles."""
        return int(self.draws.shape[0])

    @property
    def draws(self) -> torch.Tensor:
        """All draws pooled to ``(n, *model_shape)`` (zero-copy view)."""
        return self.samples.reshape(-1, *tuple(self.model_space.shape))

    def mean(self) -> torch.Tensor:
        """Posterior mean as a model-space tensor."""
        return self.draws.mean(dim=0)

    def std(self) -> torch.Tensor:
        """Posterior standard deviation (unbiased) as a model-space tensor."""
        return self.draws.std(dim=0)

    def quantile(self, q: float | Sequence[float]) -> torch.Tensor:
        """Posterior quantile map(s) over the pooled draws.

        Linear interpolation between order statistics (the
        ``torch.quantile`` default), implemented via a sort so it has no
        element-count ceiling on large models.

        Parameters
        ----------
        q : float or sequence of float
            Quantile(s) in ``[0, 1]``.

        Returns
        -------
        torch.Tensor
            ``model_shape`` for a scalar ``q``; ``(len(q), *model_shape)``
            for a sequence.
        """
        qs = torch.as_tensor(q, dtype=torch.float64)
        scalar = qs.dim() == 0
        qs = qs.reshape(-1)
        if bool(((qs < 0) | (qs > 1)).any()):
            raise ValueError(f"quantiles must lie in [0, 1], got {q!r}")
        draws = self.draws
        n = draws.shape[0]
        sorted_ = draws.sort(dim=0).values
        pos = qs.to(torch.float64) * (n - 1)
        lo = pos.floor().long().clamp_(0, n - 1)
        hi = pos.ceil().long().clamp_(0, n - 1)
        frac = (pos - lo).to(draws.dtype)
        frac = frac.reshape(-1, *([1] * (draws.dim() - 1)))
        out = sorted_[lo] * (1.0 - frac) + sorted_[hi] * frac
        return out[0] if scalar else out

    # ------------------------------------------------------------------
    # ArviZ bridge
    # ------------------------------------------------------------------
    def to_arviz(self) -> Any:
        """Convert to an ``arviz.InferenceData`` (posterior group only).

        SVGD particles are exposed as one chain of ``n_particles`` draws.

        Raises
        ------
        ImportError
            If arviz is not installed (``pip install pyro-ppl arviz``).
        """
        az = _arviz()
        array = self.samples.detach().cpu().numpy()
        if self.kind == "svgd":
            array = array[None]
        return az.from_dict(posterior={self.site: array})

    # ------------------------------------------------------------------
    # posterior/ directory contract
    # ------------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        """Write the on-disk ``posterior/`` directory.

        Layout::

            <directory>/
            ├── samples.h5       # raw samples (plain HDF5, source of truth)
            ├── posterior.nc     # ArviZ NetCDF — written when arviz imports
            ├── mean.h5, std.h5  # summary model maps (swit-h5)
            ├── q05.h5, q50.h5, q95.h5
            └── metadata.json    # kind, shapes, sanitized metadata

        ``samples.h5`` holds the dataset ``"samples"`` in the output's
        native layout (``(chains, draws, *model_shape)`` for MCMC/VI,
        ``(particles, *model_shape)`` for SVGD) with its dtype preserved,
        so persistence never requires arviz; the NetCDF mirror is added
        for the ArviZ ecosystem whenever arviz is importable. The swit-h5
        maps carry the full space metadata, so the viewer renders them
        like any model.

        Parameters
        ----------
        directory : path-like
            Target directory (created if missing).

        Returns
        -------
        pathlib.Path
            The directory written.

        Raises
        ------
        NotImplementedError
            If ``model_space`` is a ``ProductSpace`` (save parts
            separately; ``swit-h5`` stores single spaces).
        """
        import h5py

        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)

        with h5py.File(out / _SAMPLES_H5, "w") as f:
            dset = f.create_dataset("samples", data=self.samples.detach().cpu().numpy())
            dset.attrs["kind"] = self.kind
            dset.attrs["site"] = self.site

        files: dict[str, Any] = {"samples": _SAMPLES_H5}
        try:
            az = _arviz()
        except ImportError:
            az = None
        if az is not None:
            az.to_netcdf(self.to_arviz(), out / _NETCDF)
            files["arviz"] = _NETCDF

        summary_files: dict[str, str] = {}
        maps: dict[str, torch.Tensor] = {"mean": self.mean(), "std": self.std()}
        for q in _QUANTILES:
            maps[_quantile_name(q)] = self.quantile(q)
        for name, tensor in maps.items():
            filename = f"{name}.h5"
            hdf5.write(out / filename, self.model_space, tensor.contiguous())
            summary_files[name] = filename
        files["summary"] = summary_files

        payload = {
            "format": "swit-posterior",
            "kind": self.kind,
            "site": self.site,
            "sample_shape": list(self.samples.shape),
            "dtype": str(self.samples.dtype).removeprefix("torch."),
            "files": files,
            "metadata": _jsonable(self.metadata),
        }
        with open(out / _METADATA, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return out

    @classmethod
    def load(cls, directory: str | Path) -> Posterior:
        """Rebuild a :class:`Posterior` from a :meth:`save` directory.

        Samples come from ``samples.h5`` when present (the source of
        truth), else from ``posterior.nc`` via arviz — directories
        written before ``samples.h5`` existed keep loading. The model
        space comes from the ``mean.h5`` summary map's swit-h5 metadata
        and kind/metadata from ``metadata.json``.

        Raises
        ------
        ImportError
            If the directory holds only ``posterior.nc`` and arviz is
            not installed (``pip install pyro-ppl arviz``).
        FileNotFoundError
            If the directory lacks one of the contract files.
        """
        src = Path(directory)
        meta_path = src / _METADATA
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"{src} is not a posterior directory (missing {_METADATA})"
            )
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        files = payload.get("files", {})

        h5_name = files.get("samples")
        if not (isinstance(h5_name, str) and h5_name.endswith(".h5")):
            h5_name = _SAMPLES_H5
        h5_path = src / h5_name
        if h5_path.is_file():
            import h5py

            with h5py.File(h5_path, "r") as f:
                array = np.asarray(f["samples"])
        else:
            az = _arviz()
            nc_name = files.get("arviz") or files.get("samples") or _NETCDF
            idata = az.from_netcdf(src / nc_name)
            array = np.asarray(idata.posterior[payload["site"]].values)
        samples = torch.as_tensor(array.copy())
        samples = samples.reshape(payload["sample_shape"])
        dtype = getattr(torch, payload.get("dtype", "float32"), None)
        if dtype is not None:
            samples = samples.to(dtype)

        mean_file = payload["files"]["summary"]["mean"]
        model_space = hdf5.read_space(src / mean_file)
        return cls(
            samples=samples,
            kind=payload["kind"],
            model_space=model_space,
            metadata=payload.get("metadata", {}),
        )
