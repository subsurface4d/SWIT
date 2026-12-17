"""Apple-like shell for the dashboard — layout only.

Builds the static application chrome: sidebar navigation, rounded
cards, generous whitespace, subtle shadows, a light/dark toggle, and
nothing more. Styling lives in one embedded stylesheet (CSS variables;
no external assets) with the system font stack, so the shell looks
native on macOS and degrades gracefully elsewhere.

``dash-mantine-components`` (shipped with the ``[dashboard]`` extra) is
used when importable and falls back to plain ``dash.html`` containers
otherwise — both paths emit the same ids and class names, so callbacks
and CSS never care which one is active. All dash imports happen inside
functions (lazy-dependency policy).
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "PAGES",
    "card",
    "control",
    "controls",
    "details",
    "empty_state",
    "grid",
    "index_string",
    "nav_links",
    "no_run_state",
    "note",
    "page_header",
    "records_table",
    "shell",
]

#: sidebar pages: (pathname, label) — the dashboard page set.
#:
#: There is deliberately no Compare page: comparison lives inside every
#: figure card as an optional second dataset, so any panel can hold two
#: datasets from any runs rather than one page comparing whole runs.
PAGES: tuple[tuple[str, str], ...] = (
    ("/", "Runs"),
    ("/acquisition", "Acquisition"),
    ("/model", "Model"),
    ("/data", "Data & QC"),
    ("/convergence", "Convergence"),
    ("/uncertainty", "Uncertainty"),
)

_STYLESHEET = """
* { box-sizing: border-box; }
body { margin: 0; }
.swit-app {
  display: flex; min-height: 100vh;
  background: var(--swit-bg); color: var(--swit-text);
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text",
    "SF Pro Display", "Segoe UI", Roboto, "Helvetica Neue", Arial,
    sans-serif;
  -webkit-font-smoothing: antialiased;
  transition: background 0.25s ease, color 0.25s ease;
}
.swit-light {
  --swit-bg: #f5f5f7; --swit-card: #ffffff; --swit-text: #1d1d1f;
  --swit-muted: #6e6e73; --swit-border: rgba(0, 0, 0, 0.08);
  --swit-accent: #0071e3; --swit-accent-soft: rgba(0, 113, 227, 0.10);
  --swit-shadow: 0 1px 2px rgba(0, 0, 0, 0.04),
    0 8px 24px rgba(0, 0, 0, 0.06);
}
.swit-dark {
  --swit-bg: #161617; --swit-card: #1d1d1f; --swit-text: #f5f5f7;
  --swit-muted: #a1a1a6; --swit-border: rgba(255, 255, 255, 0.12);
  --swit-accent: #2997ff; --swit-accent-soft: rgba(41, 151, 255, 0.16);
  --swit-shadow: 0 1px 2px rgba(0, 0, 0, 0.5),
    0 8px 24px rgba(0, 0, 0, 0.35);
}
.swit-sidebar {
  width: 232px; flex: 0 0 auto; padding: 28px 16px;
  display: flex; flex-direction: column; gap: 24px;
  position: sticky; top: 0; height: 100vh;
  border-right: 1px solid var(--swit-border);
}
.swit-brand-row { display: flex; align-items: baseline; gap: 8px;
  padding: 0 12px; }
.swit-brand { font-size: 20px; font-weight: 700;
  letter-spacing: -0.02em; }
.swit-brand-sub { font-size: 13px; color: var(--swit-muted); }
.swit-nav { display: flex; flex-direction: column; gap: 2px; flex: 1; }
.swit-nav-link {
  display: block; padding: 9px 12px; border-radius: 10px;
  color: var(--swit-muted); text-decoration: none; font-size: 14px;
  font-weight: 500; transition: background 0.15s ease, color 0.15s ease;
}
.swit-nav-link:hover { background: var(--swit-accent-soft);
  color: var(--swit-text); }
.swit-nav-link.active { background: var(--swit-accent-soft);
  color: var(--swit-accent); }
.swit-side-footer { display: flex; flex-direction: column; gap: 10px; }
.swit-toggle {
  border: 1px solid var(--swit-border); background: var(--swit-card);
  color: var(--swit-text); border-radius: 999px; padding: 7px 14px;
  font-size: 13px; font-weight: 500; cursor: pointer;
  font-family: inherit; box-shadow: var(--swit-shadow);
}
.swit-chip {
  font-size: 12px; color: var(--swit-muted); padding: 0 12px;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.swit-main { flex: 1; min-width: 0; }
.swit-page { max-width: 1280px; margin: 0 auto; padding: 36px 44px 64px; }
.swit-header { margin-bottom: 24px; }
.swit-h1 { font-size: 28px; font-weight: 700; letter-spacing: -0.02em;
  margin: 0 0 4px; }
.swit-sub { font-size: 14px; color: var(--swit-muted); }
.swit-card {
  background: var(--swit-card) !important; border-radius: 16px;
  box-shadow: var(--swit-shadow); padding: 22px 24px !important;
  margin-bottom: 22px; border: 1px solid var(--swit-border);
}
.swit-card-title { font-size: 15px; font-weight: 600;
  margin-bottom: 14px; }
.swit-grid { display: grid; gap: 22px;
  grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); }
.swit-grid .swit-card { margin-bottom: 0; }
.swit-controls { display: flex; gap: 20px; flex-wrap: wrap;
  align-items: flex-end; margin-bottom: 14px; }
.swit-control { min-width: 220px; flex: 1; }
.swit-control-narrow { min-width: 92px; flex: 0 0 92px; }
.swit-control > .swit-control { min-width: 0; }
.swit-label { display: block; font-size: 12px; font-weight: 600;
  color: var(--swit-muted); margin-bottom: 6px;
  text-transform: uppercase; letter-spacing: 0.04em; }
/* per-figure display row: lighter than the primary control row */
.swit-controls-display { gap: 16px; padding-top: 12px; margin-bottom: 10px;
  border-top: 1px solid var(--swit-border); }
.swit-controls-display .swit-label { font-size: 11px; font-weight: 500;
  letter-spacing: 0.05em; }
.swit-check label { margin-right: 14px; font-size: 13px;
  cursor: pointer; white-space: nowrap; }
.swit-check input { margin-right: 6px; accent-color: var(--swit-accent); }
.swit-input {
  width: 100%; padding: 6px 9px; border-radius: 8px;
  border: 1px solid var(--swit-border); background: var(--swit-card);
  color: var(--swit-text); font-family: inherit; font-size: 13px;
}
.swit-input:focus { outline: none; border-color: var(--swit-accent); }
/* collapsible secondary controls */
.swit-details { margin: 2px 0 12px; }
.swit-summary {
  cursor: pointer; list-style: none; display: inline-flex;
  align-items: center; gap: 6px; font-size: 12px; font-weight: 600;
  color: var(--swit-muted); text-transform: uppercase;
  letter-spacing: 0.04em; padding: 5px 10px; border-radius: 8px;
  user-select: none;
}
.swit-summary::-webkit-details-marker { display: none; }
.swit-summary::before { content: "▸"; font-size: 10px; }
.swit-details[open] > .swit-summary::before { content: "▾"; }
.swit-summary:hover { background: var(--swit-accent-soft);
  color: var(--swit-text); }
.swit-details > .swit-controls { margin-top: 2px; }
/* a compact primary row: dataset pickers side by side */
.swit-controls-data { gap: 14px; margin-bottom: 10px; }
.swit-control-wide { min-width: 300px; flex: 2; }
/* content-width slot: keeps a short checklist on one line */
.swit-control-inline { min-width: 0; flex: 0 0 auto; white-space: nowrap; }
.swit-control-inline .swit-check { display: inline-flex; gap: 14px; }
.swit-note { font-size: 12.5px; color: var(--swit-muted);
  padding: 8px 12px; margin-top: 6px; border-radius: 8px;
  background: var(--swit-accent-soft); }
.swit-note-empty { display: none; }
.swit-readout { font-size: 12.5px; color: var(--swit-muted);
  margin-top: 4px; font-variant-numeric: tabular-nums; }
.swit-empty { text-align: center; padding: 44px 20px;
  color: var(--swit-muted); }
.swit-empty-glyph { font-size: 30px; margin-bottom: 10px; }
.swit-empty-title { font-size: 16px; font-weight: 600;
  color: var(--swit-text); margin-bottom: 6px; }
.swit-empty-hint { font-size: 13px; }
.swit-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.swit-table th { text-align: left; font-weight: 600;
  color: var(--swit-muted); padding: 8px 10px;
  border-bottom: 1px solid var(--swit-border); }
.swit-table td { padding: 8px 10px;
  border-bottom: 1px solid var(--swit-border); }
.swit-radio label { margin-right: 18px; font-size: 14px;
  cursor: pointer; }
.swit-radio input { margin-right: 6px; accent-color: var(--swit-accent); }
/* dcc.Dropdown (react-select) theming */
.swit-app .Select-control, .swit-app .Select-menu-outer {
  background: var(--swit-card); color: var(--swit-text);
  border: 1px solid var(--swit-border); border-radius: 10px;
}
.swit-app .Select-value-label, .swit-app .Select-placeholder,
.swit-app .Select-input > input { color: var(--swit-text) !important; }
.swit-app .Select-arrow { border-top-color: var(--swit-muted); }
.swit-app .VirtualizedSelectOption { background: var(--swit-card);
  color: var(--swit-text); font-size: 14px; }
.swit-app .VirtualizedSelectFocusedOption {
  background: var(--swit-accent-soft); }
/* dcc.Slider (rc-slider) theming */
.swit-app .rc-slider-rail { background: var(--swit-border); }
.swit-app .rc-slider-track { background: var(--swit-accent); }
.swit-app .rc-slider-handle { border-color: var(--swit-accent);
  background: var(--swit-card); }
/* DataTable inputs inherit theme text color */
.swit-app .dash-table-container input { color: var(--swit-text); }
.swit-app .dash-spreadsheet-container .dash-spreadsheet-inner td,
.swit-app .dash-spreadsheet-container .dash-spreadsheet-inner th {
  background: transparent;
}
"""


def _dmc() -> Any:
    """``dash_mantine_components`` when importable, else ``None``."""
    try:
        import dash_mantine_components as dmc
    except ImportError:
        return None
    return dmc


def index_string() -> str:
    """Dash index template with the stylesheet embedded (no assets)."""
    return f"""<!DOCTYPE html>
<html>
  <head>
    {{%metas%}}
    <title>{{%title%}}</title>
    {{%favicon%}}
    {{%css%}}
    <style>{_STYLESHEET}</style>
  </head>
  <body>
    {{%app_entry%}}
    <footer>
      {{%config%}}
      {{%scripts%}}
      {{%renderer%}}
    </footer>
  </body>
</html>"""


# ---------------------------------------------------------------------------
# shell (static skeleton; pages render into #swit-page)
# ---------------------------------------------------------------------------
def shell() -> Any:
    """The application skeleton: sidebar, stores, router target.

    Returns
    -------
    dash component
        Root layout; wrapped in ``dmc.MantineProvider`` when
        dash-mantine-components is available (plain ``html.Div``
        otherwise — same ids/classes on both paths).
    """
    from dash import dcc, html

    sidebar = html.Aside(
        [
            html.Div(
                [
                    html.Span("SWIT", className="swit-brand"),
                    html.Span("results", className="swit-brand-sub"),
                ],
                className="swit-brand-row",
            ),
            html.Nav(id="swit-nav", className="swit-nav"),
            html.Div(
                [
                    html.Button(
                        "Dark mode",
                        id="swit-theme-toggle",
                        className="swit-toggle",
                        n_clicks=0,
                    ),
                    html.Div(id="swit-active-chip", className="swit-chip"),
                ],
                className="swit-side-footer",
            ),
        ],
        className="swit-sidebar",
    )
    main = html.Main(
        html.Div(id="swit-page", className="swit-page"),
        className="swit-main",
    )
    root = html.Div(
        [
            dcc.Location(id="swit-url"),
            dcc.Store(id="swit-theme", data="light"),
            dcc.Store(id="swit-active-run"),
            sidebar,
            main,
        ],
        id="swit-root",
        className="swit-app swit-light",
    )
    dmc = _dmc()
    if dmc is not None:
        return dmc.MantineProvider(root)
    return root


def nav_links(pathname: str) -> list[Any]:
    """Sidebar links with the active page highlighted."""
    from dash import dcc

    links: list[Any] = []
    for path, label in PAGES:
        active = " active" if path == (pathname or "/") else ""
        links.append(
            dcc.Link(label, href=path, className=f"swit-nav-link{active}")
        )
    return links


# ---------------------------------------------------------------------------
# building blocks used by every page
# ---------------------------------------------------------------------------
def page_header(title: str, subtitle: str | None = None) -> Any:
    """Page title block (H1 + muted subtitle)."""
    from dash import html

    children: list[Any] = [html.H1(title, className="swit-h1")]
    if subtitle:
        children.append(html.Div(subtitle, className="swit-sub"))
    return html.Div(children, className="swit-header")


def card(children: Any, title: str | None = None) -> Any:
    """A rounded, softly shadowed content card (dmc.Paper when present)."""
    from dash import html

    body = list(children) if isinstance(children, list | tuple) else [
        children
    ]
    kids: list[Any] = []
    if title:
        kids.append(html.Div(title, className="swit-card-title"))
    kids.extend(body)
    dmc = _dmc()
    if dmc is not None:
        return dmc.Paper(kids, className="swit-card", radius="lg")
    return html.Div(kids, className="swit-card")


def grid(children: list[Any]) -> Any:
    """Responsive card grid (two columns on wide screens)."""
    from dash import html

    return html.Div(children, className="swit-grid")


def control(
    label: str,
    component: Any,
    *,
    narrow: bool = False,
    hidden: bool = False,
) -> Any:
    """A labeled control (dropdown/slider/radio) for control rows.

    ``narrow`` shrinks the slot to numeric-box width, so a display row
    of a colormap, a clip slider and a min/max pair still fits on one
    line. ``hidden`` keeps the component in the tree but out of view —
    see :func:`controls` for why that matters.
    """
    from dash import html

    width = " swit-control-narrow" if narrow else ""
    return html.Div(
        [html.Label(label, className="swit-label"), component],
        className=f"swit-control{width}",
        style={"display": "none"} if hidden else None,
    )


def controls(*items: Any, extra: str = "", hidden: bool = False) -> Any:
    """A horizontal, wrapping row of labeled controls.

    ``extra`` appends a modifier class (``swit-controls-display`` for
    the lighter per-figure display rows). ``hidden`` renders the row but
    keeps it out of view: the components still exist, so callbacks that
    take them as inputs keep firing on the pages where the row does not
    apply (a 2-D grid and its 3-D slice sliders, say).
    """
    from dash import html

    return html.Div(
        list(items),
        className=f"swit-controls {extra}".strip(),
        style={"display": "none"} if hidden else None,
    )


def details(summary: str, *items: Any, open_: bool = False) -> Any:
    """A collapsible group of controls.

    Native ``<details>``: no callback, no state to synchronize, and the
    children stay in the DOM while collapsed, so callbacks that take
    them as inputs keep firing. This is what keeps a card's secondary
    controls from competing with its figure.
    """
    from dash import html

    return html.Details(
        [html.Summary(summary, className="swit-summary"), *items],
        open=open_,
        className="swit-details",
    )


def note(text: str | None, id_: str | None = None, kind: str = "info") -> Any:
    """A small explanatory line under a figure.

    Rendered empty (and invisible) when there is nothing to say, so a
    callback can fill it later without the card reflowing.
    """
    from dash import html

    className = "swit-note" if text else "swit-note-empty"
    kwargs: dict[str, Any] = {"className": f"{className} swit-note-{kind}"}
    if id_:
        kwargs["id"] = id_
    return html.Div(text or "", **kwargs)


def empty_state(title: str, hint: str | None = None) -> Any:
    """An informative empty-state card (missing outputs, no runs)."""
    from dash import html

    kids: list[Any] = [
        html.Div("◌", className="swit-empty-glyph"),
        html.Div(title, className="swit-empty-title"),
    ]
    if hint:
        kids.append(html.Div(hint, className="swit-empty-hint"))
    return card(html.Div(kids, className="swit-empty"))


def no_run_state() -> Any:
    """The shared 'select a run first' empty state."""
    return empty_state(
        "No run selected",
        "Pick a run on the Runs page — the selection follows you "
        "across pages.",
    )


def records_table(columns: list[str], rows: list[list[Any]]) -> Any:
    """A small static table (diagnostics, metadata key/values)."""
    from dash import html

    head = html.Thead(html.Tr([html.Th(c) for c in columns]))
    body = html.Tbody(
        [html.Tr([html.Td(str(v)) for v in row]) for row in rows]
    )
    return html.Table([head, body], className="swit-table")
