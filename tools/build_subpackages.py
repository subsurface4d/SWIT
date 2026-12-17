"""Build the standalone ``swit-optim`` and ``swit-bayes`` distributions.

Both are generated from the ``swit`` sources in this repository, so the two
small packages never drift from ``swit-suite``:

* ``swit-optim`` -> ``import swit_optim``  (``swit.solver.optim``)
* ``swit-bayes`` -> ``import swit_bayes``  (``swit.solver.bayes``)

Each one vendors only the few ``swit`` modules its solver imports (for
example ``swit.core.runtime``) under a private ``_swit`` subpackage, with
every ``swit.`` import rewritten, so it installs and imports without
``swit-suite``.

Usage::

    python tools/build_subpackages.py            # writes build/subpackages/
    cd build/subpackages/swit-optim && python -m build
"""

from __future__ import annotations

import ast
import re
import shutil
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "subpackages"

PACKAGES = {
    "swit-optim": {
        "import_name": "swit_optim",
        "source": "swit.solver.optim",
        "summary": "SWIT's optimizers (SD, NLCG, l-BFGS, truncated Newton) as a standalone PyTorch package.",
        "dependencies": ["numpy>=1.26", "torch>=2.4"],
        "usage": (
            "import torch\n"
            "import swit_optim\n\n\n"
            "class Problem:\n"
            "    \"\"\"Anything with value_and_grad(m) -> (J, g) and a reg_weight.\"\"\"\n\n"
            "    reg_weight = 0.0\n\n"
            "    def value_and_grad(self, m, **kw):\n"
            "        m = m.detach().requires_grad_(True)\n"
            "        J = 0.5 * ((m - 3.0) ** 2).sum()\n"
            "        return J.detach(), torch.autograd.grad(J, m)[0]\n\n\n"
            "m0 = torch.zeros(5, dtype=torch.float64)\n"
            "result = swit_optim.minimize(Problem(), m0, method=\"lbfgs\", calibrate=False)\n"
            "print(result.success, result.m)"
        ),
        "covers": "the deterministic optimizers behind `swit.minimize`",
    },
    "swit-bayes": {
        "import_name": "swit_bayes",
        "source": "swit.solver.bayes",
        "summary": "SWIT's Bayesian inference tools (MCMC, VI, SVGD, Laplace) as a standalone Pyro/PyTorch package.",
        "dependencies": [
            "numpy>=1.26",
            "torch>=2.4,<2.16",  # torch 2.16 removed torch.jit.script; pyro-ppl 1.9.2 needs it
            "pyro-ppl>=1.9",
            "arviz>=0.17,<1.0",
            "h5py>=3.10",
            "pandas>=2.1",
        ],
        "usage": (
            "import types\n"
            "import torch\n"
            "import swit_bayes\n\n\n"
            "class Problem:\n"
            "    \"\"\"Anything with log_prob(m), a starting model m0 and a model_space.\"\"\"\n\n"
            "    m0 = torch.zeros(5, dtype=torch.float64)\n"
            "    model_space = types.SimpleNamespace(shape=(5,))\n"
            "    priors, prior = [], None\n\n"
            "    def log_prob(self, m):\n"
            "        return -0.5 * ((m - 3.0) ** 2).sum()\n\n\n"
            "post = swit_bayes.sample(Problem(), \"nuts\", chains=1, warmup=200, draws=500)\n"
            "print(post.mean(), post.std())"
        ),
        "covers": "the Bayesian stack behind `swit.solver.bayes`",
    },
}


def _module_file(module: str) -> Path:
    path = ROOT / Path(*module.split("."))
    if path.with_suffix(".py").is_file():
        return path.with_suffix(".py")
    if (path / "__init__.py").is_file():
        return path / "__init__.py"
    raise FileNotFoundError(module)


def _swit_imports(source: str, module: str, is_pkg: bool) -> set[str]:
    """Absolute ``swit.*`` modules imported by ``source`` (any nesting level)."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "swit":
                    found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                pkg = module.split(".") if is_pkg else module.split(".")[:-1]
                base = ".".join(pkg[: len(pkg) - node.level + 1])
                mod = f"{base}.{node.module}" if node.module else base
            else:
                mod = node.module or ""
            if mod.split(".")[0] != "swit":
                continue
            found.add(mod)
            for alias in node.names:  # ``from swit.core import runtime``
                try:
                    _module_file(f"{mod}.{alias.name}")
                    found.add(f"{mod}.{alias.name}")
                except FileNotFoundError:
                    pass
    return found


def _closure(source_pkg: str) -> set[str]:
    """Every ``swit`` module reachable from ``source_pkg`` by imports."""
    pkg_dir = _module_file(source_pkg).parent
    todo = [source_pkg] + [
        f"{source_pkg}.{p.stem}" for p in sorted(pkg_dir.glob("*.py")) if p.stem != "__init__"
    ]
    seen: set[str] = set()
    while todo:
        mod = todo.pop()
        if mod in seen or mod == "swit":
            continue
        seen.add(mod)
        path = _module_file(mod)
        todo += _swit_imports(path.read_text(), mod, path.name == "__init__.py")
    return seen


def _rewrite(text: str, import_name: str, source_pkg: str) -> str:
    text = re.sub(rf"\b{re.escape(source_pkg)}\b", import_name, text)
    return re.sub(r"(?<![\w.])swit\.(?=[a-z_])", f"{import_name}._swit.", text)


def build(dist: str, spec: dict) -> Path:
    import_name, source_pkg = spec["import_name"], spec["source"]
    target = OUT / dist
    if target.exists():
        shutil.rmtree(target)
    pkg_root = target / "src" / import_name

    for mod in sorted(_closure(source_pkg)):
        src = _module_file(mod)
        if mod == source_pkg or mod.startswith(source_pkg + "."):
            rel = Path(*mod[len(source_pkg) :].lstrip(".").split(".")) if mod != source_pkg else Path()
            dest = pkg_root / rel
        else:
            dest = pkg_root / "_swit" / Path(*mod.split(".")[1:])
        dest = dest / "__init__.py" if src.name == "__init__.py" else dest.with_suffix(".py")
        if src.name != "__init__.py" and (mod == source_pkg or not mod.startswith(source_pkg)):
            pass
        dest.parent.mkdir(parents=True, exist_ok=True)
        # vendored helper packages keep an empty __init__ so importing one
        # module never drags in the rest of swit
        if src.name == "__init__.py" and not (mod == source_pkg or mod.startswith(source_pkg + ".")):
            dest.write_text("")
            continue
        dest.write_text(_rewrite(src.read_text(), import_name, source_pkg))

    for init in (pkg_root / "_swit").rglob("*"):
        if init.is_dir() and not (init / "__init__.py").exists():
            (init / "__init__.py").write_text("")
    if (pkg_root / "_swit").exists() and not (pkg_root / "_swit" / "__init__.py").exists():
        (pkg_root / "_swit" / "__init__.py").write_text("")
    (pkg_root / "py.typed").write_text("")

    suite = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    version = suite["version"]
    deps = ",\n".join(f'    "{d}"' for d in spec["dependencies"])
    (target / "pyproject.toml").write_text(
        f"""[build-system]
requires = ["hatchling>=1.24"]
build-backend = "hatchling.build"

[project]
name = "{dist}"
version = "{version}"
description = "{spec["summary"]}"
readme = "README.md"
license = "Apache-2.0"
license-files = ["LICENSE", "NOTICE"]
requires-python = ">=3.11"
authors = [{{ name = "Haipeng Li" }}]
keywords = ["seismology", "inversion", "optimization", "bayesian inference", "pytorch"]
classifiers = [
    "Programming Language :: Python :: 3",
    "Intended Audience :: Science/Research",
    "Topic :: Scientific/Engineering :: Physics",
]
dependencies = [
{deps}
]

[project.urls]
Homepage = "https://subsurface4d.github.io/SWIT/"
Documentation = "https://swit.readthedocs.io"
Repository = "https://github.com/subsurface4d/SWIT"
Issues = "https://github.com/subsurface4d/SWIT/issues"

[tool.hatch.build.targets.wheel]
packages = ["src/{import_name}"]
"""
    )
    (target / "README.md").write_text(
        f"""# {dist}

{spec["summary"]}

`{dist}` is {spec["covers"]}, packaged on its own from
[SWIT](https://github.com/subsurface4d/SWIT), the Seismic Waveform Inference
Toolbox. It installs without the rest of SWIT:

```bash
pip install {dist}
```

```python
{spec["usage"]}
```

For the full toolbox (physics, operators, workflows) install
[`swit-suite`](https://pypi.org/project/swit-suite/), which provides the same
code as `swit.solver.{source_pkg.rsplit(".", 1)[1]}`.

Documentation: <https://swit.readthedocs.io> · License: Apache-2.0
"""
    )
    for name in ("LICENSE", "NOTICE"):
        shutil.copy(ROOT / name, target / name)
    return target


def main() -> int:
    for dist, spec in PACKAGES.items():
        print("built", build(dist, spec).relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
