"""Sphinx configuration for the SWIT documentation.

Wires up the autosummary API reference, ``$...$`` docstring math, and
the config reference.
"""

project = "SWIT"
author = "Haipeng Li and SWIT contributors"
copyright = "2026, Haipeng Li and SWIT contributors"  # noqa: A001
release = "1.0.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    # Parse ``$...$`` / ``$$...$$`` inline math in RST docstrings (the
    # convention used throughout the package) into math nodes before
    # docutils treats their contents as markup.
    "sphinx_math_dollar",
]

autosummary_generate = True
# Class pages that share a name with a module (swit.Problem vs swit.problem)
# collide on case-insensitive filesystems (macOS); give the classes their own
# file names.
autosummary_filename_map = {
    "swit.Problem": "swit.Problem-class",
    "swit.Viewer": "swit.Viewer-class",
}
napoleon_google_docstring = False
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "torch": ("https://pytorch.org/docs/stable/", None),
}

exclude_patterns: list[str] = []

html_theme = "pydata_sphinx_theme"
html_title = "SWIT"
html_static_path = ["_static"]
html_favicon = "_static/favicon.svg"
html_theme_options = {
    "logo": {
        "image_light": "logo.svg",
        "image_dark": "logo-dark.svg",
        "alt_text": "SWIT",
    },
    "github_url": "https://github.com/subsurface4d/SWIT",
}
