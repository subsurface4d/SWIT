"""Public API surface snapshots.

Changing any ``__all__`` is a reviewed, deliberate diff — update the golden
sets here together with docs when the public surface moves.
"""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

GOLDEN: dict[str, set[str]] = {
    "swit": {
        "core",
        "io",
        "operators",
        "models",
        "physics",
        "signals",
        "Axis",
        "VectorSpace",
        "ModelSpace",
        "DataSpace",
        "ProductSpace",
        "Acquisition",
        "runtime",
        "Operator",
        "problem",
        "solver",
        "Problem",
        "JointProblem",
        "misfits",
        "regularizers",
        "preconditioners",
        "preprocessors",
        "priors",
        "minimize",
        "InversionResult",
        "bayes",
        "viewer",
        "Viewer",
        "workflow",
    },
    "swit.physics": {
        "AcousticPropagator",
        "AnalyticalPropagator",
        "BasePropagator",
        "DispersionPropagator",
        "EikonalPropagator",
        "ElasticPropagator",
        "FiberCable",
        "FiberCableGeometry",
        "GravityPropagator",
        "SEMAcousticPropagator2D",
        "SEMAcousticPropagator3D",
        "SEMAnisotropicElasticPropagator2D",
        "SEMAnisotropicElasticPropagator3D",
        "SEMElasticPropagator2D",
        "SEMElasticPropagator3D",
        "SEMViscoAnisotropicElasticPropagator2D",
        "SEMViscoAnisotropicElasticPropagator3D",
        "SEMViscoElasticPropagator2D",
        "SEMViscoElasticPropagator3D",
        "ScalarBornPropagator",
        "ScalarPropagator",
        "SpectralMesh2D",
        "SpectralMesh3D",
    },
    "swit.signals": {
        "align",
        "dispersion",
        "filtering",
        "fk",
        "gain",
        "masks",
        "matching",
        "metrics",
        "resample",
        "signature",
        "spectral",
        "wavelets",
    },
    "swit.core": {
        "Acquisition",
        "Axis",
        "DataSpace",
        "ModelSpace",
        "ProductSpace",
        "Timer",
        "VectorSpace",
        "distributed",
        "runtime",
    },
    "swit.io": {
        "H5ShotStore",
        "InMemoryShotStore",
        "ShotStore",
        "as_shot_store",
        "read",
        "read_segy",
        "register_backend",
        "segy_to_h5",
        "write",
        "write_segy",
    },
    "swit.operators": {
        "AdditiveOperator",
        "AdjointOperator",
        "BiasOperator",
        "CompositeOperator",
        "LinearizedOperator",
        "Operator",
        "ScaledOperator",
        "Bias",
        "Diagonal",
        "Identity",
        "Matrix",
        "Zero",
        "Divergence",
        "FirstDerivative",
        "Gradient",
        "Integration",
        "Laplacian",
        "SecondDerivative",
        "Convolution",
        "Fourier",
        "GaussianSmoother",
        "WavenumberFilter",
        "Crop",
        "GridResample",
        "Injection",
        "Pad",
        "Restriction",
        "Block",
        "BlockDiagonal",
        "Difference",
        "HStack",
        "VStack",
        "Affine",
        "Log",
        "Sigmoid",
        "SymLog",
    },
}


@pytest.mark.parametrize("module", sorted(GOLDEN))
def test_all_snapshot(module: str) -> None:
    mod = importlib.import_module(module)
    assert set(mod.__all__) == GOLDEN[module], (
        f"{module}.__all__ changed — if intentional, update the golden set "
        "and the API docs"
    )


@pytest.mark.parametrize("module", sorted(GOLDEN))
def test_all_resolvable(module: str) -> None:
    mod = importlib.import_module(module)
    for name in mod.__all__:
        assert getattr(mod, name) is not None


def test_import_swit_io_pulls_no_format_libs() -> None:
    """Format libraries load on first use, not at import."""
    code = (
        "import sys; import swit.io; "
        "bad = {'h5py', 'segyio'} & set(m.split('.')[0] for m in sys.modules); "
        "assert not bad, f'swit.io eagerly imported: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
