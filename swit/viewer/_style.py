"""Private styling/conversion helpers shared by all viewer families.

Single home for the theme registry, the per-family
default colormaps, the one default ``pclip``, lazy plotly import
helpers, tensor→numpy conversion, percentile clipping, and axis-label
extraction from :class:`swit.core.spaces.Axis` metadata.

Plotly is imported lazily via :func:`_go` / :func:`_subplots` so that
``import swit.viewer`` stays light (heavy-dep policy). Torch is
never imported: tensors are handled by duck-typing (``detach``/``cpu``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: Font family used across all viewer figures.
FONT_FAMILY = "Arial"

#: Default theme name when ``theme=None``.
DEFAULT_THEME = "light"

#: Theme registry: viewer theme name -> plotly template. Any other
#: string passes through as a raw plotly template name.
THEMES: dict[str, str] = {
    "light": "plotly_white",
    "dark": "plotly_dark",
}

#: Per-family default colormaps, defined once.
FAMILY_CMAPS: dict[str, str] = {
    "model": "Viridis",
    "gather": "Greys",
    "residual": "RdBu",
}

#: The one default percentile clip.
DEFAULT_PCLIP = 99.0

_PLOTLY_CACHE: dict[str, Any] = {}

_MISSING_PLOTLY = (
    "swit.viewer requires the optional dependency plotly: pip install plotly"
)


def _go() -> Any:
    """Return ``plotly.graph_objects`` (cached lazy import)."""
    go = _PLOTLY_CACHE.get("go")
    if go is None:
        try:
            import plotly.graph_objects as go
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError(_MISSING_PLOTLY) from exc
        _PLOTLY_CACHE["go"] = go
    return go


def _subplots(**kwargs: Any) -> Any:
    """``plotly.subplots.make_subplots(**kwargs)`` (cached lazy import)."""
    ms = _PLOTLY_CACHE.get("make_subplots")
    if ms is None:
        try:
            from plotly.subplots import make_subplots as ms
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError(_MISSING_PLOTLY) from exc
        _PLOTLY_CACHE["make_subplots"] = ms
    return ms(**kwargs)


def _to_numpy(x: Any) -> np.ndarray:
    """Convert array-like/torch tensor to a numpy array (duck-typed).

    Torch is intentionally not imported: ``detach``/``cpu`` are looked
    up dynamically so the viewer stays importable without torch.
    """
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x)


def _clim(
    data: np.ndarray,
    clim: tuple[float, float] | None = None,
    pclip: float | None = None,
    symmetric: bool | None = None,
) -> tuple[float, float]:
    """Color limits: explicit ``clim`` wins, else percentile clipping.

    Signed data (straddling zero — gathers, residuals, gradients) gets a
    symmetric clip at the ``pclip`` percentile of ``|data|``; one-signed
    data (velocities, densities) gets a two-tail clip. ``symmetric``
    overrides that test: ``True`` forces limits centred on zero — the
    right default for a difference map, whose sign carries meaning even
    when the values happen to land on one side — ``False`` forces the
    two-tail clip, and ``None`` keeps the automatic choice.

    The automatic "signed" test is made on the *clipped* range (the two
    ``pclip`` percentiles), not the raw min/max, so a lone negative outlier
    in an otherwise one-signed field does not flip it onto a symmetric
    scale. A degenerate result (constant / all-equal / all-zero data, where
    both limits coincide) is widened to a small nonzero span so the heatmap
    still renders a colour and the colorbar has extent — mirroring the
    empty-data fallback.
    """
    if clim is not None:
        return float(clim[0]), float(clim[1])
    pclip = DEFAULT_PCLIP if pclip is None else float(pclip)
    arr = np.asarray(data, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 1.0
    tail = (100.0 - pclip) / 2.0
    plo = float(np.percentile(arr, tail))
    phi = float(np.percentile(arr, 100.0 - tail))
    centered = (plo < 0.0 < phi) if symmetric is None else bool(symmetric)
    if centered:
        vmax = float(np.percentile(np.abs(arr), pclip))
        lo, hi = -vmax, vmax
    else:
        lo, hi = plo, phi
    return _nondegenerate(lo, hi)


def _nondegenerate(lo: float, hi: float) -> tuple[float, float]:
    """Widen a zero-width color range to a small nonzero span."""
    if hi > lo:
        return lo, hi
    pad = abs(lo) * 1e-3 if lo != 0.0 else 1.0
    return lo - pad, hi + pad


def _resolve_cmap(cmap: str | None, default: str) -> tuple[str, bool]:
    """Colorscale name + reversescale flag; ``"Name_r"`` reverses.

    The ``"_r"`` suffix rule
    works for every plotly colorscale. Family aliases
    (``"model"``, ``"gather"``, ``"residual"``) resolve through
    :data:`FAMILY_CMAPS`.
    """
    name = default if cmap is None else str(cmap)
    reverse = name.endswith("_r")
    if reverse:
        name = name[:-2]
    return FAMILY_CMAPS.get(name, name), reverse


def _axis_label(axis: Any, fallback: str = "") -> str:
    """Plot label from :class:`Axis` metadata (``label`` property)."""
    if axis is None:
        return fallback
    label = getattr(axis, "label", None)
    return str(label) if label else fallback


def _axis_coords(axis: Any, n: int) -> np.ndarray:
    """Coordinate vector of ``axis`` (index positions when absent)."""
    if axis is not None:
        coords = getattr(axis, "coords", None)
        if coords is not None and len(coords) == n:
            return np.asarray(coords, dtype=np.float64)
    return np.arange(n, dtype=np.float64)


def _find_axis(space: Any, name: str) -> Any:
    """Axis ``name`` from ``space.axes`` or None (never raises)."""
    for ax in getattr(space, "axes", ()) or ():
        if getattr(ax, "name", None) == name:
            return ax
    return None


def _is_model_space(space: Any) -> bool:
    """ModelSpace duck-check: fields + spatial axes."""
    return hasattr(space, "fields") and hasattr(space, "spatial_axes")


def _is_data_space(space: Any) -> bool:
    """DataSpace duck-check: components + a time axis."""
    return hasattr(space, "components") and _find_axis(space, "time") is not None


def _field_unit(space: Any, field: str) -> str:
    """Unit of a model field ('' when unknown)."""
    fields = list(getattr(space, "fields", ()) or ())
    units = list(getattr(space, "units", ()) or ())
    if field in fields and len(units) == len(fields):
        return str(units[fields.index(field)])
    return ""


def _select_volume(data: Any, space: Any, field: str | None) -> tuple[np.ndarray, str]:
    """Reduce model/volume input to one ``(nz, ny, nx)`` array + field name.

    Accepts a bare 3-D volume or a 4-D model tensor with a leading field
    axis (selected by ``field`` for multi-field spaces, or squeezed when
    it is a singleton). Shared by :mod:`~swit.viewer.slices` and
    :mod:`~swit.viewer.volume` so both apply the same selection rules and
    error messages.
    """
    arr = _to_numpy(data).astype(float)
    fields = list(getattr(space, "fields", ()) or ())
    name = field or (fields[0] if len(fields) == 1 else "")
    if arr.ndim == 4:
        if fields and arr.shape[0] == len(fields):
            if field is None and len(fields) > 1:
                raise ValueError(
                    f"model has fields {fields}; pass field=... to select one volume"
                )
            return arr[fields.index(field) if field else 0], name
        if arr.shape[0] == 1:
            return arr[0], name
        raise ValueError(
            f"cannot map leading axis of shape {arr.shape} to fields; "
            "pass a single (nz, ny, nx) volume"
        )
    if arr.ndim != 3:
        raise ValueError(f"expected a 3-D volume (nz, ny, nx), got shape {arr.shape}")
    return arr, name


def _resolve_titles(titles: Any, n: int, default: str = "panel") -> list[str]:
    """Normalize the one ``titles`` argument to ``n`` panel titles."""
    if titles is None:
        return [f"{default} {i}" for i in range(n)] if n > 1 else [""]
    if isinstance(titles, str):
        return [titles] * n if n > 1 else [titles]
    titles = [str(t) for t in titles]
    if len(titles) != n:
        raise ValueError(
            f"titles has {len(titles)} entries for {n} panel(s); pass one "
            "title per panel (or a single string)"
        )
    return titles


def apply_theme(fig: Any, theme: str | None = None) -> Any:
    """Apply a viewer theme (or raw plotly template name) to ``fig``."""
    name = DEFAULT_THEME if theme is None else str(theme)
    # viewer theme names are matched case-insensitively ("Dark" → dark); an
    # unrecognized name is passed through as a raw plotly template.
    template = THEMES.get(name.lower(), name)
    fig.update_layout(template=template, font={"family": FONT_FAMILY})
    return fig
