#!/usr/bin/env python3
"""Static architecture checks for SWIT (stdlib-only; no third-party deps).

Enforces the architecture rules:

- **Layering** — strictly downward dependencies between subpackages
  (a package may import only from its allowed lower layers).
- **Signals purity** — ``swit/signals`` imports only numpy/scipy/stdlib;
  torch (or any other third-party package) is an error.
- **Real-module imports** — inside ``swit``, internal imports must
  target real modules, never a package's ``__init__`` re-exports
  (exception: ``__init__.py`` files, which curate re-exports).
- **Curated surfaces** — every public module defines ``__all__``.

Usage
-----
    python3 tools/check_architecture.py [--root PATH]

Exit code 0 when clean; 1 with a violation report otherwise. Requires only
Python >= 3.10, so it runs in constrained environments and as a cheap
CI step before the full test suite.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Layering — allowed swit-internal dependencies per subpackage
# (importer -> deps).
# A package may always import from itself.
# --------------------------------------------------------------------------
ALLOWED_DEPS: dict[str, set[str]] = {
    "core": set(),
    "io": {"core"},
    "operators": {"core"},
    "models": {"core", "operators"},
    "physics": {"core", "operators"},
    "signals": set(),  # side-car: pure numpy/scipy — no swit imports at all
    "viewer": {"core"},
    "problem": {"core", "io", "operators", "models"},
    "solver": {"core", "io", "operators", "models", "problem"},
    "workflow": {
        "core",
        "io",
        "operators",
        "models",
        "physics",
        "problem",
        "solver",
        "signals",
        "viewer",
    },
    # read-only results browser: figures come from viewer, run discovery
    # from workflow.manifest; io is the sanctioned exception for reading
    # the run directories' swit-h5 outputs (see swit/dashboard/_data.py)
    "dashboard": {"core", "io", "viewer", "workflow"},
}

# Third-party packages signals may import (plus stdlib).
SIGNALS_THIRD_PARTY_OK = {"numpy", "scipy"}

STDLIB = set(getattr(sys, "stdlib_module_names", ()))


def _module_parts(path: Path, root: Path) -> tuple[list[str], bool]:
    """Dotted module parts of ``path`` and whether it is an ``__init__.py``."""
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        return parts[:-1], True
    return parts, False


def _resolve_from(module: str, level: int, pkg_parts: list[str]) -> str:
    """Absolute dotted path for a (possibly relative) ``from … import``."""
    if level == 0:
        return module
    base = pkg_parts[: len(pkg_parts) - (level - 1)]
    return ".".join([*base, module] if module else base)


class _Target:
    """A resolved import target inside or outside swit."""

    __slots__ = ("binds_package", "dotted", "is_package")

    def __init__(self, dotted: str, is_package: bool, binds_package: bool):
        self.dotted = dotted
        self.is_package = is_package
        self.binds_package = binds_package


def _classify(dotted: str, swit_dir: Path) -> tuple[bool, bool]:
    """Return (exists_as_module, exists_as_package) for a swit-internal path."""
    rel_parts = dotted.split(".")[1:]  # drop leading "swit"
    if not rel_parts:
        return False, True  # "swit" itself
    base = swit_dir.joinpath(*rel_parts)
    return base.with_suffix(".py").is_file(), (base / "__init__.py").is_file()


def _iter_targets(tree: ast.AST, pkg_parts: list[str], swit_dir: Path):
    """Yield (lineno, _Target) for every import in ``tree``.

    For ``from P import a`` where ``P.a`` is a real module/subpackage, the
    target is ``P.a``; otherwise the target is ``P`` and the import binds a
    name from ``P``'s namespace (an ``__init__`` re-export when ``P`` is a
    package).
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                dotted = alias.name
                if dotted.split(".")[0] != "swit":
                    yield node.lineno, _Target(dotted, False, False)
                    continue
                is_mod, is_pkg = _classify(dotted, swit_dir)
                yield node.lineno, _Target(dotted, is_pkg, is_pkg and not is_mod)
        elif isinstance(node, ast.ImportFrom):
            absmod = _resolve_from(node.module or "", node.level, pkg_parts)
            if absmod.split(".")[0] != "swit":
                yield node.lineno, _Target(absmod, False, False)
                continue
            _, absmod_is_pkg = _classify(absmod, swit_dir)
            for alias in node.names:
                candidate = f"{absmod}.{alias.name}"
                cand_mod, cand_pkg = _classify(candidate, swit_dir)
                if cand_mod:
                    yield node.lineno, _Target(candidate, False, False)
                elif cand_pkg:
                    # binds a subpackage object -> usage goes through its
                    # __init__ namespace
                    yield node.lineno, _Target(candidate, True, True)
                else:
                    # plain name looked up in absmod's namespace
                    yield node.lineno, _Target(absmod, absmod_is_pkg, absmod_is_pkg)


def _has_dunder_all(tree: ast.Module) -> bool:
    for node in tree.body:
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign | ast.AugAssign):
            targets = [node.target]
        for t in targets:
            if isinstance(t, ast.Name) and t.id == "__all__":
                return True
    return False


def check(root: Path) -> list[str]:
    swit_dir = root / "swit"
    errors: list[str] = []
    parsed: list[tuple[Path, ast.Module]] = []

    for path in sorted(swit_dir.rglob("*.py")):
        rel = path.relative_to(root)
        # developer sidecars inside backend trees (build scripts, embedded
        # test helpers) are not part of the public package surface
        if any(p in ("scripts", "tests") for p in rel.parts):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            errors.append(f"{rel}:{exc.lineno}: syntax error: {exc.msg}")
            continue
        parsed.append((path, tree))

    for path, tree in parsed:
        rel = path.relative_to(root)
        mod_parts, is_init = _module_parts(path, root)
        subpkg = mod_parts[1] if len(mod_parts) > 1 else None
        pkg_parts = mod_parts if is_init else mod_parts[:-1]

        for lineno, tgt in _iter_targets(tree, pkg_parts, swit_dir):
            top = tgt.dotted.split(".")[0]

            # ---- signals purity -----------------------------------------
            if subpkg == "signals":
                if top == "swit" and tgt.dotted.split(".")[1:2] != ["signals"]:
                    errors.append(
                        f"{rel}:{lineno}: signals must not import swit "
                        f"internals (got {tgt.dotted!r}; numpy/scipy only)"
                    )
                elif (
                    top != "swit"
                    and top not in STDLIB
                    and top not in SIGNALS_THIRD_PARTY_OK
                ):
                    errors.append(
                        f"{rel}:{lineno}: signals may import only "
                        f"numpy/scipy/stdlib (got {top!r})"
                    )

            if top != "swit":
                continue

            parts = tgt.dotted.split(".")
            tgt_subpkg = parts[1] if len(parts) > 1 else None

            # ---- layering -----------------------------------------------
            if subpkg and tgt_subpkg and tgt_subpkg != subpkg:
                allowed = ALLOWED_DEPS.get(subpkg, set())
                if tgt_subpkg not in allowed:
                    errors.append(
                        f"{rel}:{lineno}: layering violation — {subpkg!r} may "
                        f"not import {tgt_subpkg!r} (allowed: "
                        f"{sorted(allowed) or 'none'})"
                    )

            # ---- real-module imports ------------------------------------
            if not is_init and tgt.binds_package:
                errors.append(
                    f"{rel}:{lineno}: import binds package {tgt.dotted!r} "
                    f"(resolves through __init__ re-exports); import the "
                    f"real module instead"
                )

    # ---- __all__ in public modules ---------------------------------------
    for path, tree in parsed:
        rel = path.relative_to(root)
        rel_parts = path.relative_to(swit_dir).parts
        if any(p.startswith("_") and p != "__init__.py" for p in rel_parts):
            continue  # private module/package — no surface contract
        has_public_def = any(
            isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            and not n.name.startswith("_")
            for n in tree.body
        )
        if not _has_dunder_all(tree) and (has_public_def or path.name == "__init__.py"):
            errors.append(f"{rel}:1: public module lacks __all__")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()

    if not (args.root / "swit").is_dir():
        print(f"no swit/ package under {args.root}", file=sys.stderr)
        return 1

    errors = check(args.root)
    if errors:
        print(f"architecture check: {len(errors)} violation(s)\n")
        for err in errors:
            print(f"  {err}")
        return 1
    print("architecture check: clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
