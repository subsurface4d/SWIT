"""Scalar single-field parameterization harness for the SWIT benchmarks.

This is the shared machinery of the scalar parameterization sweeps — the
``Scheme`` record, the ``run_scheme`` driver and the ``report`` figure/print
helper — lifted out of NB23 (CODE cell 6) so notebooks 21 and 22 use one copy
instead of two.

The one design change from the notebook original: NB23's ``run_scheme`` /
``report`` closed over notebook globals (``F``, ``d_obs``, ``space``,
``m_true``, ``m0``, ``clim``, ``RUNS``). Here those are passed in explicitly,
so the harness is import-safe and reusable across notebooks with different
propagators/surveys.

The geologic harness (NB23 CODE 47) and the multiparameter harness
(NB24) are deliberately NOT here — each is used by a single notebook, so they
stay inline there. Those inline harnesses still import ``Scheme``, ``METHOD``,
``MOPT`` and ``rmse`` from this module.

This module imports ``swit`` / ``torch``; keep it out of ``helper/__init__``
so ``helper.plotting`` stays importable without a torch runtime.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import swit
from swit import viewer
from swit.operators import Operator
from swit.problem.misfits import L2

# --- Shared solver settings — identical for every scalar scheme ------------
METHOD = "lbfgs"
MOPT = dict(niter_max=100, grad_scale=10.0)
VP_BOX = (2000.0, 3200.0)          # physical box, transformed per scheme


def rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    """Root-mean-square difference of two tensors, as a Python float."""
    return float(((a - b) ** 2).mean().sqrt())


@dataclass
class Scheme:
    """One parameterization: the map, the start, and where the bounds live."""

    name: str
    map: Operator | None                    # parameter space -> physical model
    p0: torch.Tensor                        # start, IN THE PARAMETER SPACE
    bounds: tuple | None = None             # box bounds, IN THE PARAMETER SPACE
    family: str = ""
    note: str = ""

    @property
    def ndof(self) -> int:
        return int(self.p0.numel())

    def physical(self, p: torch.Tensor) -> torch.Tensor:
        """Map a parameter vector to the physical vp grid."""
        with torch.no_grad():
            return (p if self.map is None else self.map(p)).detach()


def run_scheme(scheme, F, d_obs, *, runs=None, method=METHOD, mopt=None,
               **override):
    """Run FWI for one scheme with the shared solver settings.

    ``F`` / ``d_obs`` are the propagator and observed data (passed explicitly
    rather than read from notebook globals). If ``runs`` is a dict it is
    populated with ``runs[scheme.name] = dict(scheme, result, m_hat)`` for the
    summary section. ``mopt`` overrides the shared ``MOPT``; any further keyword
    ``override`` (e.g. ``niter_max=20``) wins over both.
    """
    prob = swit.Problem(F, d_obs, scheme.p0, misfit_fn=L2, map=scheme.map)
    result = swit.minimize(prob, method=method, bounds=scheme.bounds,
                           **{**(mopt or MOPT), **override})
    m_hat = scheme.physical(result.m)
    if runs is not None:
        runs[scheme.name] = dict(scheme=scheme, result=result, m_hat=m_hat)
    return result, m_hat


def report(scheme, result, m_hat, *, space, m_true, m0, clim, figures=True):
    """One-line summary plus the per-scheme figures.

    ``space`` / ``m_true`` / ``m0`` / ``clim`` are the shared model context
    (passed explicitly rather than read from notebook globals).
    """
    m_start = scheme.physical(scheme.p0)
    print(f"{scheme.name}")
    print(f"  dof {scheme.ndof:>6d} ({scheme.ndof / m_true.numel():.3%} of the grid)"
          f" | niter {result.niter:>3d} | ngrad {result.n_grad_evals:>3d}"
          f" | stop {result.stop_reason}")
    print(f"  J/J0 {result.J_history[-1] / result.J_history[0]:.3e}"
          f" | RMSE {rmse(m_start, m_true):7.1f} -> {rmse(m_hat, m_true):7.1f} m/s"
          f" | vp {float(m_hat.min()):.0f}..{float(m_hat.max()):.0f} m/s")
    if scheme.note:
        print(f"  {scheme.note}")
    if not figures:
        return
    amp = float((m_true - m0).abs().max())
    viewer.image([m_true, m_start, m_hat], space,
                 titles=["true", "start", f"recovered — {scheme.name}"],
                 clim=clim).show()
    viewer.image([m_true - m0, m_hat - m_start], space,
                 titles=["true perturbation", f"recovered — {scheme.name}"],
                 cmap="residual", clim=(-amp, amp)).show()
    viewer.plot_loss_curve(result.J_history, log_y=True,
                           titles=f"convergence — {scheme.name}").show()
