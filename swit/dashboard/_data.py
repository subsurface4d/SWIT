"""Filesystem-only run/output access for the dashboard.

The dashboard holds no state outside the filesystem: runs are discovered
through :class:`swit.workflow.manifest.Manifest` and outputs
load on demand behind small LRU caches. Everything is **read-only**, and
every loader tolerates missing or unreadable outputs by returning
``None`` (or an empty container) instead of raising — the pages turn
that into informative empty states.

HDF5 outputs (models, gathers, posterior summary maps) are read via
:func:`swit.io.base.read`; ``io`` is the sanctioned dashboard dependency
exception recorded in ``tools/check_architecture.py`` (the
run-directory outputs are swit-h5 files).
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from swit.io.base import read
from swit.workflow.manifest import Manifest

__all__ = [
    "DERIVED_OBS",
    "catalog",
    "dataset_label",
    "dataset_ref",
    "list_outputs",
    "load_d_syn",
    "load_dataset",
    "load_gather",
    "load_loss",
    "load_manifest",
    "load_model",
    "load_acquisition",
    "load_output",
    "load_posterior_maps",
    "load_residual",
    "parse_optimizer_log",
    "load_survey",
    "load_wavelets",
    "parse_ref",
    "path_ref",
    "run_options",
    "scan_runs",
    "survey_options",
]

#: Files that can carry survey geometry: the npz a forward run writes,
#: and any swit-h5 file with an ``/acquisition`` group — input data
#: usually has one even though no task writes it back.
_SURVEY_SUFFIXES = (".npz", ".h5", ".hdf5")

#: cache sizes: big arrays (models/gathers) vs. small parsed metadata
_ARRAY_CACHE = 8
_SMALL_CACHE = 64

_H5 = (".h5", ".hdf5")

#: The one derived dataset. Observed data is an *input*, so no run
#: writes it; every run that writes both a synthetic and a residual
#: implies it, because the tasks define residual = d_syn - d_obs.
DERIVED_OBS = "d_obs"

#: Field separator inside a dataset reference. References carry three
#: fields and parse right-to-left, so a run path containing the
#: separator still round-trips.
_SEP = "::"

#: Flat-layout classification. The Runner writes outputs directly into
#: ``cfg.output`` (``m_fwi_<tag>.h5``, ``d_fwi_<tag>.h5``,
#: ``J_history_<tag>.json`` ...), so a flat file's category comes from
#: its name where a subdirectory used to provide it.
_FLAT_PREFIXES: dict[str, tuple[str, ...]] = {
    "model": ("m_", "dm", "posterior_mean", "posterior_std", "wavelet"),
    "data": ("d_", "residual", "acquisition", "misfit_map", "loss_"),
}


def _flat_category(name: str) -> str | None:
    """Category of a flat output file, or ``None`` for foreign files."""
    lower = name.lower()
    if lower.endswith((".json", ".log")):
        return "logs"
    for category, prefixes in _FLAT_PREFIXES.items():
        if lower.startswith(prefixes):
            return category
    return None


def _rel(run_dir: str | Path, category: str, name: str) -> str:
    """Run-relative path of a category entry (subdir or flat layout)."""
    if (Path(run_dir) / category / name).is_file():
        return f"{category}/{name}"
    return name


def _resolve_output(run_dir: str | Path, category: str, name: str) -> Path:
    """On-disk path of a category entry: the subdir first, then flat."""
    root = Path(run_dir)
    sub = root / category / name
    return sub if sub.is_file() else root / name


def _to_numpy(data: Any) -> np.ndarray:
    """Tensor/array to a NumPy array (duck-typed; no torch import)."""
    if hasattr(data, "detach"):
        data = data.detach().cpu().numpy()
    return np.asarray(data)


def _read_file(path: Path) -> tuple[Any, np.ndarray] | None:
    """``swit.io.read`` with missing/corrupt files mapped to ``None``."""
    if not path.is_file():
        return None
    try:
        space, data = read(path)
    except Exception:  # unreadable output -> empty state, not a crash
        return None
    return space, _to_numpy(data)


# ---------------------------------------------------------------------------
# run discovery (filesystem only, no databases)
# ---------------------------------------------------------------------------
def scan_runs(results_root: str | Path) -> list[dict[str, Any]]:
    """Summarize every run directory under ``results_root``.

    Parameters
    ----------
    results_root : path-like
        Root scanned recursively for ``manifest.json`` files
        (:meth:`Manifest.discover`).

    Returns
    -------
    list of dict
        One row per run: ``project``, ``task``, ``tag``, ``date``
        (finish else start time), ``status``, ``niter`` (total
        iterations), ``misfit`` (final misfit) and ``path``. Rows with
        unreadable manifests survive with ``status="unreadable"``.
    """
    rows: list[dict[str, Any]] = []
    for run_path in Manifest.discover(results_root):
        row: dict[str, Any] = {
            "project": run_path.parent.name,
            "task": run_path.name,
            "tag": "",
            "date": "",
            "status": "unreadable",
            "niter": None,
            "misfit": None,
            "path": str(run_path),
        }
        manifest = load_manifest(str(run_path))
        if manifest is not None:
            stamp = manifest.finished or manifest.started
            misfit = manifest.extra.get("final_misfit")
            row.update(
                project=manifest.project,
                task=manifest.task,
                tag=manifest.tag,
                date=(
                    time.strftime("%Y-%m-%d %H:%M", time.localtime(stamp))
                    if stamp
                    else ""
                ),
                status=manifest.status,
                niter=manifest.extra.get("total_iterations"),
                misfit=float(misfit) if misfit is not None else None,
            )
        rows.append(row)
    # flat output directories that predate manifest writing still count
    # as runs when they hold a loss history
    seen = {Path(row["path"]) for row in rows}
    root = Path(results_root)
    extras: list[Path] = []
    if root.is_dir():
        for history in root.glob("**/J_history*.json"):
            run = history.parent
            if run in seen or run.parent in seen:
                continue
            seen.add(run)
            extras.append(run)
    for run in sorted(extras):
        rows.append(
            {
                "project": run.parent.name,
                "task": run.name,
                "tag": "",
                "date": "",
                "status": "no manifest",
                "niter": None,
                "misfit": None,
                "path": str(run),
            }
        )
    return rows


def load_manifest(run_dir: str) -> Manifest | None:
    """The run's :class:`Manifest`, or ``None`` when unreadable.

    Deliberately uncached so run status (``running`` -> ``completed``)
    stays fresh on every Runs-page render.
    """
    try:
        return Manifest.load(run_dir)
    except Exception:
        return None


def list_outputs(run_dir: str) -> dict[str, list[str]]:
    """Output files of ``run_dir``, bucketed by category.

    A category subdirectory (``model/``, ``data/``, ...) provides its
    bucket when present (legacy run-directory layout); a missing one is
    filled from the flat layout the Runner writes, classifying top-level
    files by name (:func:`_flat_category`). Entries from a subdirectory
    are bare names; flat entries are run-relative paths — either way
    :func:`_rel` / :func:`_resolve_output` turn them into loadable
    paths.

    Returns
    -------
    dict
        ``{"model": [...], "data": [...], "logs": [...],
        "posterior": [...], "figures": [...]}`` — sorted names; empty
        lists when neither layout has entries (cheap; not cached so
        fresh outputs appear on the next page render).
    """
    root = Path(run_dir)
    out: dict[str, list[str]] = {}
    flat: dict[str, list[str]] | None = None
    for sub in ("model", "data", "logs", "posterior", "figures"):
        directory = root / sub
        if directory.is_dir():
            out[sub] = sorted(
                p.name for p in directory.iterdir() if p.is_file()
            )
            continue
        if flat is None and root.is_dir():  # classify the flat layout once
            flat = {}
            for p in root.iterdir():
                if p.is_dir() and p.name.startswith("posterior"):
                    flat.setdefault("posterior", []).extend(
                        f"{p.name}/{f.name}"
                        for f in p.iterdir()
                        if f.is_file()
                    )
                    continue
                if not p.is_file() or p.name == "manifest.json":
                    continue
                category = _flat_category(p.name)
                if category is not None:
                    flat.setdefault(category, []).append(p.name)
        out[sub] = sorted((flat or {}).get(sub, []))
    return out


# ---------------------------------------------------------------------------
# dataset references: one string naming any output of any run
# ---------------------------------------------------------------------------
def dataset_ref(run_dir: str, kind: str, name: str) -> str:
    """Encode one dataset as a dropdown-safe string.

    ``kind`` is ``"file"`` for something on disk (``name`` is the
    run-relative path, e.g. ``model/m_final.h5``) or ``"derived"`` for
    a dataset computed on the fly (``name`` is :data:`DERIVED_OBS`).
    """
    return f"{run_dir}{_SEP}{kind}{_SEP}{name}"


def parse_ref(ref: Any) -> tuple[str, str, str] | None:
    """Decode a dataset reference, or ``None`` when it is malformed.

    Malformed rather than raising: a stale reference in a bookmarked URL
    should degrade to an empty state, not a traceback.
    """
    if not isinstance(ref, str) or _SEP not in ref:
        return None
    parts = ref.rsplit(_SEP, 2)
    if len(parts) != 3 or not all(parts):
        return None
    run_dir, kind, name = parts
    return (run_dir, kind, name) if kind in ("file", "derived") else None


def dataset_label(ref: Any, *, short: bool = False) -> str:
    """Human label for a reference: ``proj/task-tag · model/m_final.h5``."""
    parsed = parse_ref(ref)
    if parsed is None:
        return ""
    run_dir, kind, name = parsed
    stem = Path(name).name if short else name
    if kind == "derived":
        stem = f"{stem} (derived)"
    if short:
        return stem
    run = Path(run_dir)
    return f"{run.parent.name}/{run.name} · {stem}"


def _run_datasets(
    run_dir: str, categories: Sequence[str], derived: bool, label: str = ""
) -> list[dict[str, str]]:
    """Dropdown options for one run's outputs in ``categories``.

    ``label`` prefixes every entry with the run it came from, so a
    selected value still says where it is from once the grouped list is
    closed — the thing that matters when two panels hold datasets from
    different runs.
    """
    outputs = list_outputs(run_dir)
    options: list[dict[str, str]] = []
    for category in categories:
        for name in outputs.get(category, []):
            if not name.endswith(_H5):
                continue
            rel = _rel(run_dir, category, name)
            options.append(
                {
                    "label": f"{label}{rel}",
                    "value": dataset_ref(run_dir, "file", rel),
                }
            )
    if derived and _first_data(run_dir, "d_syn") and _first_data(
        run_dir, "residual"
    ):
        options.insert(
            0,
            {
                "label": f"{label}{DERIVED_OBS} (d_syn − residual)",
                "value": dataset_ref(run_dir, "derived", DERIVED_OBS),
            },
        )
    return options


def catalog(
    results_root: str | Path,
    categories: Sequence[str] = ("model",),
    *,
    derived: bool = False,
    extra: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Every selectable dataset under ``results_root``, grouped by run.

    The backbone of per-panel comparison: one flat, searchable option
    list spanning every run, so a panel can hold "initial" from one run
    beside "inverted" from another without either being privileged.
    Runs appear as disabled separator entries, exactly like the colormap
    groups, so the list reads as sections without needing a tree.

    Parameters
    ----------
    results_root : path-like
        Root scanned for runs.
    categories : sequence of str, optional
        Run subdirectories to offer (``"model"``, ``"data"``,
        ``"posterior"``).
    derived : bool, optional
        Offer the reconstructed observed data where a run supports it.
    extra : sequence of str, optional
        References to files outside the results root, loaded by path and
        listed in their own group.

    Returns
    -------
    list of dict
        ``dcc.Dropdown`` options; separators carry ``disabled: True``.
    """
    options: list[dict[str, Any]] = []
    for row in scan_runs(results_root):
        title = f'{row["project"]}/{row["task"]}-{row["tag"]}'.strip("/-")
        title = title or row["path"]
        entries = _run_datasets(
            row["path"], categories, derived, f"{title} · "
        )
        if not entries:
            continue
        options.append(
            {
                "label": f"— {title} —",
                "value": f"__run{_SEP}{row['path']}",
                "disabled": True,
            }
        )
        options.extend(entries)
    external = [ref for ref in (extra or ()) if parse_ref(ref)]
    if external:
        options.append(
            {
                "label": "— loaded by path —",
                "value": f"__external{_SEP}",
                "disabled": True,
            }
        )
        options.extend(
            {"label": dataset_label(ref), "value": ref} for ref in external
        )
    return options


@lru_cache(maxsize=_SMALL_CACHE)
def load_survey(ref: str) -> dict[str, Any] | None:
    """Survey geometry from any file that carries it — and *only* that.

    Two sources, one shape of answer: the ``data/acquisition.npz`` a
    forward run writes, and the optional ``/acquisition`` group inside a
    swit-h5 file. The h5 path goes through
    :func:`swit.io.hdf5.read_acquisition`, which reads the group alone
    and never touches ``/data`` — so pointing this at a 40 GB shot file
    costs a few kilobytes, not the cube.

    Returns
    -------
    dict or None
        ``src_coord``, ``rec_coord``, ``nt``, ``dt`` and (when stored)
        ``wavelet``; ``None`` when the file holds no geometry.
    """
    parsed = parse_ref(ref)
    if parsed is None:
        return None
    run_dir, _kind, name = parsed
    path = Path(run_dir) / name
    if not path.is_file():
        return None
    if path.suffix == ".npz":
        return _survey_from_npz(path)
    if path.suffix in _H5:
        return _survey_from_h5(path)
    return None


def _survey_from_npz(path: Path) -> dict[str, Any] | None:
    """Geometry from the forward task's ``acquisition.npz``."""
    try:
        with np.load(path, allow_pickle=False) as npz:
            out = {key: npz[key] for key in npz.files}
    except Exception:  # unreadable output -> empty state, not a crash
        return None
    return _normalize_survey(out)


def _survey_from_h5(path: Path) -> dict[str, Any] | None:
    """Geometry from a swit-h5 file's ``/acquisition`` group, if any."""
    try:
        from swit.io.hdf5 import read_acquisition

        acq = read_acquisition(path)
    except Exception:  # no group, or unreadable -> simply not a survey
        return None
    out: dict[str, Any] = {
        "src_coord": _to_numpy(acq.src_coord),
        "rec_coord": _to_numpy(acq.rec_coord),
        "nt": getattr(acq, "nt", 0),
        "dt": getattr(acq, "dt", 0.0),
    }
    wavelet = getattr(acq, "wavelet", None)
    if wavelet is not None:
        out["wavelet"] = _to_numpy(wavelet)
    return _normalize_survey(out)


def _normalize_survey(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Coerce a survey payload to plain 2-D float coordinate arrays."""
    src, rec = payload.get("src_coord"), payload.get("rec_coord")
    if src is None or rec is None:
        return None
    payload["src_coord"] = np.atleast_2d(np.asarray(src, dtype=float))
    payload["rec_coord"] = np.atleast_2d(np.asarray(rec, dtype=float))
    if payload["src_coord"].size == 0 or payload["rec_coord"].size == 0:
        return None
    return payload


@lru_cache(maxsize=512)
def _is_survey(ref: str) -> bool:
    """Whether a file actually carries geometry (probed once, then cached)."""
    return load_survey(ref) is not None


def survey_options(
    results_root: str | Path, extra: Sequence[str] = ()
) -> list[dict[str, Any]]:
    """Every file under ``results_root`` that carries survey geometry.

    Candidates are probed, not assumed: a run's ``acquisition.npz`` and
    every swit-h5 output are opened for their geometry group and kept
    only if they have one, so the list names real choices.
    """
    options: list[dict[str, Any]] = []
    for row in scan_runs(results_root):
        run_dir = row["path"]
        title = f'{row["project"]}/{row["task"]}-{row["tag"]}'.strip("/-")
        title = title or run_dir
        outputs = list_outputs(run_dir)
        entries: list[dict[str, Any]] = []
        for category in ("data", "model"):
            for name in outputs.get(category, []):
                if not name.endswith(_SURVEY_SUFFIXES):
                    continue
                rel = _rel(run_dir, category, name)
                ref = dataset_ref(run_dir, "file", rel)
                if _is_survey(ref):
                    entries.append({"label": f"{title} · {rel}", "value": ref})
        if entries:
            options.append(
                {
                    "label": f"— {title} —",
                    "value": f"__run{_SEP}{run_dir}",
                    "disabled": True,
                }
            )
            options.extend(entries)
    external = [ref for ref in (extra or ()) if _is_survey(ref)]
    if external:
        options.append(
            {
                "label": "— loaded by path —",
                "value": f"__external{_SEP}survey",
                "disabled": True,
            }
        )
        options.extend(
            {"label": dataset_label(ref), "value": ref} for ref in external
        )
    return options


def run_options(results_root: str | Path) -> list[dict[str, str]]:
    """Runs as dropdown options — for panels compared run-by-run."""
    return [
        {
            "label": f'{row["project"]}/{row["task"]}-{row["tag"]}'.strip("/-")
            or row["path"],
            "value": row["path"],
        }
        for row in scan_runs(results_root)
    ]


# ---------------------------------------------------------------------------
# output loaders (cached; read-only)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=_ARRAY_CACHE)
def load_output(run_dir: str, rel: str) -> tuple[Any, np.ndarray] | None:
    """Read any run-relative output as ``(space, ndarray)``."""
    return _read_file(Path(run_dir) / rel)


@lru_cache(maxsize=2)
def _load_derived(run_dir: str, name: str) -> tuple[Any, np.ndarray] | None:
    """Compute a derived dataset; only ``d_obs`` exists so far."""
    if name != DERIVED_OBS:
        return None
    syn = load_d_syn(run_dir)
    res = load_residual(run_dir)
    if syn is None or res is None or syn[1].shape != res[1].shape:
        return None
    return syn[0], syn[1] - res[1]  # the tasks write residual = d_syn - d_obs


def load_dataset(ref: Any) -> tuple[Any, np.ndarray] | None:
    """Resolve a dataset reference to ``(space, ndarray)``, or ``None``.

    The single entry point every comparing panel uses, so a panel never
    needs to know whether a dataset is a file or is derived.
    """
    parsed = parse_ref(ref)
    if parsed is None:
        return None
    run_dir, kind, name = parsed
    if kind == "derived":
        return _load_derived(run_dir, name)
    return load_output(run_dir, name)


def path_ref(path: str | Path) -> str | None:
    """A reference to any readable file, inside the results root or not.

    Lets a panel hold a model that no run produced — a true model kept
    beside the project, say — without special-casing it anywhere else:
    the file's directory stands in for a run directory, so the reference
    loads through the same path as everything else.
    """
    if not path:
        return None
    candidate = Path(str(path)).expanduser()
    if not candidate.is_file():
        return None
    resolved = candidate.resolve()
    return dataset_ref(str(resolved.parent), "file", resolved.name)


def load_acquisition(run_dir: str) -> dict[str, Any] | None:
    """The survey a run wrote, if it wrote one.

    A convenience over :func:`load_survey` for callers that have a run
    rather than a file: it looks for the forward task's
    ``data/acquisition.npz`` first, then any swit-h5 output carrying an
    ``/acquisition`` group.
    """
    if not run_dir:
        return None
    for rel in ("data/acquisition.npz", "acquisition.npz"):
        survey = load_survey(dataset_ref(run_dir, "file", rel))
        if survey is not None:
            return survey
    outputs = list_outputs(run_dir)
    for category in ("data", "model"):
        for name in outputs.get(category, []):
            if not name.endswith(_H5):
                continue
            survey = load_survey(
                dataset_ref(run_dir, "file", _rel(run_dir, category, name))
            )
            if survey is not None:
                return survey
    return None


@lru_cache(maxsize=_SMALL_CACHE)
def load_wavelets(run_dir: str) -> tuple[tuple[str, np.ndarray], ...]:
    """Every ``model/wavelet*.npy`` a run wrote, in name order.

    The forward task writes one; an inversion that updates the source
    writes one per stage, so the pair is a record of how the estimate
    moved.
    """
    out: list[tuple[str, np.ndarray]] = []
    for name in list_outputs(run_dir)["model"]:
        if not (name.startswith("wavelet") and name.endswith(".npy")):
            continue
        try:
            out.append(
                (
                    name,
                    np.asarray(
                        np.load(_resolve_output(run_dir, "model", name))
                    ),
                )
            )
        except Exception:
            continue
    return tuple(out)


@lru_cache(maxsize=_ARRAY_CACHE)
def load_model(run_dir: str, name: str) -> tuple[Any, np.ndarray] | None:
    """Read a model output (``model/<name>``, else flat ``<name>``)."""
    return _read_file(_resolve_output(run_dir, "model", name))


@lru_cache(maxsize=_ARRAY_CACHE)
def load_gather(run_dir: str, name: str) -> tuple[Any, np.ndarray] | None:
    """Read a data output (``data/<name>``, else flat ``<name>``)."""
    return _read_file(_resolve_output(run_dir, "data", name))


def _first_data(run_dir: str, prefix: str) -> str | None:
    """First ``data/`` HDF5 output whose name starts with ``prefix``."""
    for name in list_outputs(run_dir)["data"]:
        if name.startswith(prefix) and name.endswith(_H5):
            return name
    return None


def load_d_syn(run_dir: str) -> tuple[Any, np.ndarray] | None:
    """First synthetic-data output (``data/d_syn*.h5``), or ``None``."""
    name = _first_data(run_dir, "d_syn")
    return load_gather(run_dir, name) if name else None


def load_residual(run_dir: str) -> tuple[Any, np.ndarray] | None:
    """First residual output (``data/residual*.h5``), or ``None``."""
    name = _first_data(run_dir, "residual")
    return load_gather(run_dir, name) if name else None


@lru_cache(maxsize=_SMALL_CACHE)
def load_loss(run_dir: str) -> tuple[dict[str, Any], ...]:
    """Stage records from the run's loss histories.

    Two sources, one shape of answer: the legacy staged
    ``logs/J_history.json`` (its ``"stages"`` records pass through),
    and the flat ``J_history_<tag>.json`` files the Runner writes — each
    of those becomes one record carrying its ``J_history``/``niter``
    plus a ``label`` naming the file it came from.

    Returns
    -------
    tuple of dict
        Records (``stage``, ``J_history``, ``niter``, ...) with
        non-empty histories; empty when nothing is present or
        parseable.
    """
    path = Path(run_dir) / "logs" / "J_history.json"
    if path.is_file():
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            return ()
        stages = (
            payload.get("stages", []) if isinstance(payload, dict) else []
        )
        return tuple(
            s for s in stages if isinstance(s, dict) and s.get("J_history")
        )
    records: list[dict[str, Any]] = []
    for index, flat in enumerate(sorted(Path(run_dir).glob("J_history*.json"))):
        try:
            payload = json.loads(flat.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("stages"):  # staged schema written flat
            records.extend(
                s
                for s in payload["stages"]
                if isinstance(s, dict) and s.get("J_history")
            )
        elif payload.get("J_history"):
            records.append({"stage": index, "label": flat.stem, **payload})
    return tuple(records)


@lru_cache(maxsize=_SMALL_CACHE)
def load_posterior_maps(run_dir: str) -> dict[str, Any] | None:
    """Posterior summary maps + metadata from ``posterior/``.

    Falls back to the ``model/posterior_{mean,std}.h5`` copies written
    by the uncertainty task when the ``posterior/`` maps are absent.

    Returns
    -------
    dict or None
        ``{"mean": (space, ndarray), "std": (space, ndarray),
        "metadata": dict, "netcdf": str | None}``; ``None`` when no
        posterior summary maps exist.
    """
    post = Path(run_dir) / "posterior"
    if not post.is_dir():  # flat layout: tagged posterior_<tag>/ dirs
        tagged = sorted(
            p
            for p in Path(run_dir).glob("posterior*")
            if p.is_dir()
        )
        if tagged:
            post = tagged[0]
    mean = _read_file(post / "mean.h5")
    std = _read_file(post / "std.h5")
    if mean is None or std is None:  # fallback: model/ or flat copies
        mean = mean or _read_file(
            _resolve_output(run_dir, "model", "posterior_mean.h5")
        )
        std = std or _read_file(
            _resolve_output(run_dir, "model", "posterior_std.h5")
        )
    if mean is None or std is None:  # flat copies with a tag suffix
        root = Path(run_dir)
        means = sorted(root.glob("posterior_mean*.h5"))
        stds = sorted(root.glob("posterior_std*.h5"))
        mean = mean or (_read_file(means[0]) if means else None)
        std = std or (_read_file(stds[0]) if stds else None)
    if mean is None or std is None:
        return None

    metadata: dict[str, Any] = {}
    meta_path = post / "metadata.json"
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text())
            if isinstance(loaded, dict):
                metadata = loaded
        except (OSError, ValueError):
            metadata = {}
    netcdf = post / "posterior.nc"
    return {
        "mean": mean,
        "std": std,
        "metadata": metadata,
        "netcdf": str(netcdf) if netcdf.is_file() else None,
    }


# ---------------------------------------------------------------------------
# optimizer log parsing (the run directory's "parseable optimizer log")
# ---------------------------------------------------------------------------
#: header token -> canonical column name (swit.minimize log conventions)
_CANONICAL_COLUMNS = {
    "niter": "niter",
    "fk": "fcost",
    "||gk||": "gnorm",
    "fk/f0": "f_rel",
    "alpha": "alpha",
    "nls": "nls",
    "ngrad": "ngrad",
    "nit_cg": "ncg",
    "niter_cg": "ncg",
    "nhess": "nhess",
    "eta": "eta",
}

#: positional fallback — the LBFGS-family row layout written by
#: ``Optimizer.print_info`` (7 columns)
_LBFGS_COLUMNS = ("niter", "fcost", "gnorm", "f_rel", "alpha", "nls", "ngrad")

_INT_COLUMNS = {"niter", "nls", "ngrad", "ncg", "nhess"}


def _try_float(token: str) -> float | None:
    """Parse a numeric token (tolerating Fortran ``D`` exponents)."""
    try:
        return float(token.replace("D", "E").replace("d", "e"))
    except ValueError:
        return None


def _parse_optimizer_text(text: str) -> list[dict[str, float | int]]:
    """Iteration rows from one swit.minimize convergence log.

    Column names come from the header row when present (``Niter fk
    ||gk|| fk/f0 alpha nls ngrad`` for the LBFGS family; TRN-family
    variants add inner-CG columns). Rows whose width matches neither
    the header nor the LBFGS layout keep positional ``col<i>`` names.
    Banners, ``STOP:`` footers and prose lines are skipped.

    Parameters
    ----------
    text : str
        Full log-file contents.

    Returns
    -------
    list of dict
        One mapping per iteration row (canonical keys: ``niter``,
        ``fcost``, ``gnorm``, ``f_rel``, ``alpha``, ``nls``, ``ngrad``,
        plus ``ncg``/``nhess``/``eta`` for TRN-family logs).
    """
    columns: tuple[str, ...] | None = None
    rows: list[dict[str, float | int]] = []
    for raw in text.splitlines():
        tokens = raw.split()
        if not tokens:
            continue
        lowered = [t.lower() for t in tokens]
        if lowered[0] == "niter":  # header row -> learn the columns
            columns = tuple(
                _CANONICAL_COLUMNS.get(t, t.replace("/", "_"))
                for t in lowered
            )
            continue
        values: list[float] = []
        for token in tokens:
            parsed = _try_float(token)
            if parsed is None:  # banner / footer / prose line
                values = []
                break
            values.append(parsed)
        if not values:
            continue
        if columns is not None and len(values) == len(columns):
            names: tuple[str, ...] = columns
        elif len(values) == len(_LBFGS_COLUMNS):
            names = _LBFGS_COLUMNS
        else:
            names = tuple(f"col{i}" for i in range(len(values)))
        row: dict[str, float | int] = {}
        for name, value in zip(names, values, strict=True):
            row[name] = int(value) if name in _INT_COLUMNS else value
        rows.append(row)
    return rows


@lru_cache(maxsize=_SMALL_CACHE)
def parse_optimizer_log(
    run_dir: str,
) -> dict[str, list[dict[str, float | int]]]:
    """Iteration tables from every optimizer log under ``logs/``.

    Matches the names the tasks write (``optimizer_stage_<i>.log``,
    ``optimizer_<tag>.log``) plus the optimizer's own default
    (``iterate_<METHOD>.log``).

    Parameters
    ----------
    run_dir : str
        Run directory.

    Returns
    -------
    dict
        ``log-file name -> iteration rows`` (see
        :func:`_parse_optimizer_text`); logs without parseable rows are
        omitted.
    """
    logs = Path(run_dir) / "logs"
    candidates = [
        path
        for path in (sorted(logs.glob("*.log")) if logs.is_dir() else [])
        if path.name.startswith(("optimizer", "iterate"))
    ]
    # flat layout: any top-level .log that parses as an iteration table
    candidates += sorted(Path(run_dir).glob("*.log"))
    out: dict[str, list[dict[str, float | int]]] = {}
    for path in candidates:
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        rows = _parse_optimizer_text(text)
        if rows:
            out[path.name] = rows
    return out
