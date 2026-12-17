# Contributing to SWIT

Thank you for considering a contribution. SWIT aims to be a world-class
open-source computational-geophysics package; the conventions below keep it
that way.

## Development setup

```bash
git clone https://github.com/subsurface4d/SWIT.git
cd swit
python -m venv .venv && source .venv/bin/activate   # conda: see environment.yml
pip install -e ".[dev]"
pre-commit install
```

Torch is CPU-agnostic for development; install a CUDA build separately if you
work on GPU paths.

## Ground rules

- **Layering is strict**: dependencies point only downward
  (`workflow → solver/problem → physics/models → operators → core`);
  `signals` and `viewer` are side-cars depending only on `core`. Nothing
  imports from a layer above itself.
- **Everything is an operator**: new maps between spaces subclass
  `swit.operators.Operator` with explicit `domain`/`range` and must pass the
  law tests (see below). Never re-implement math a catalog operator provides.
- **Frozen numerics**: `swit/physics` kernels and `swit/solver/optim`
  are numerically frozen. Refactor-only changes (naming,
  typing, docstrings, logging) are welcome; numerical edits require a
  maintainer discussion first and re-baselined regression locks.
- **Public API discipline**: public names live in `__all__` of curated
  `__init__.py` files; anything else is private. `_`-prefixed modules carry no
  compatibility guarantees. Changing a public surface changes the snapshot
  test — that diff is part of your PR review.
- **signals is numpy/scipy only** — no torch imports. In-loop
  differentiable transforms belong in `swit/problem/preprocessors.py`.

## Testing requirements

- Every **linear operator** ships a dot-product (adjoint) test; every
  **nonlinear operator/map** a Jacobian test. The parametrized sweep in
  `tests/operators/` picks up registered operators automatically — add yours
  to the sweep fixtures.
- Optional backends guard with `pytest.importorskip`; CUDA-only tests use
  `@pytest.mark.gpu`.
- Run the suite: `pytest` (fast tier), `pytest -m "not slow"` in CI;
  `ruff check . && ruff format --check .` must be clean.

## Pull requests

1. Fork, branch from `main`, keep PRs focused.
2. `pre-commit run --all-files` and `pytest` pass locally.
3. Public-API changes: update `__all__`, the surface snapshot, and docs.
4. New misfits/regularizers/priors: add them to the module's `get()` map
   and to the allowed names in `swit/workflow/schema.py` so YAML configs
   can reach them.

## Code of conduct

All interactions are governed by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
