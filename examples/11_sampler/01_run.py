"""11_sampler: compute and save results; use 02_plot.py for figures."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)


from examples.helper.artifacts import (
    write_array,
)
import numpy as np
import torch
import swit
from swit.core import runtime
from swit.core.spaces import VectorSpace
from swit.solver import bayes

runtime.set_dtype("float64")
runtime.set_device("cpu")
runtime.set_seed(0)
device, dtype = (runtime.get_device(), runtime.get_dtype())
print(
    f"""swit {swit.__version__} | torch {torch.__version__} | dtype {dtype} | device {device}"""
)
out = Path("outputs")
out.mkdir(exist_ok=True)


class GaussianMixture:
    """2-D Gaussian-mixture posterior exposing the swit Problem contract."""

    def __init__(self, weights, means, covs, plot_lims, m_int, prior_std=3.0):
        self.weights = torch.as_tensor(weights)
        self.means = torch.as_tensor(means)
        self.covs = torch.as_tensor(covs)
        self.m_int = torch.as_tensor(m_int)
        self.model_space = VectorSpace(shape=(2,))
        self.prior = torch.distributions.Independent(
            torch.distributions.Normal(torch.zeros(2), prior_std * torch.ones(2)), 1
        )
        self._logw = torch.log(self.weights)
        self._prec = torch.linalg.inv(self.covs)
        self._lognorm = -0.5 * (2 * np.log(2 * np.pi) + torch.logdet(self.covs))

    def log_prob(self, m):
        d = m.unsqueeze(-2) - self.means
        quad = torch.einsum("...ki,kij,...kj->...k", d, self._prec, d)
        return torch.logsumexp(self._logw + self._lognorm - 0.5 * quad, dim=-1)

    def log_prior(self, m):
        return self.prior.log_prob(m)

    def analytic_moments(self):
        w, mu, S = (self.weights, self.means, self.covs)
        mean = (w[:, None] * mu).sum(0)
        second = (w[:, None, None] * (S + mu.unsqueeze(-1) * mu.unsqueeze(-2))).sum(0)
        return (mean, second - mean.unsqueeze(-1) * mean.unsqueeze(-2))


GAUSSIAN = GaussianMixture(
    weights=[1.0],
    means=[[1.0, -2.0]],
    covs=[[[1.0, 0.6], [0.6, 0.5]]],
    plot_lims=((-2.5, 4.5), (-4.5, 0.5)),
    m_int=[0.0, 0.0],
)
MIXTURE = GaussianMixture(
    weights=[0.5, 0.5],
    means=[[-1.5, 0.0], [1.5, 0.0]],
    covs=[[[0.3, 0.15], [0.15, 0.25]], [[0.25, -0.1], [-0.1, 0.35]]],
    plot_lims=((-3.5, 3.5), (-2.0, 2.5)),
    m_int=[0.0, 0.5],
)
TARGETS = {"gaussian": GAUSSIAN, "mixture": MIXTURE}
results = {}


def draws(post):
    return post.draws.reshape(-1, 2).cpu().numpy()


def report(target, samples, name):
    s = torch.as_tensor(samples)
    mean_an, cov_an = target.analytic_moments()
    print(
        f"""[{name:16s}] mean {np.round(s.mean(0).numpy(), 3)} vs {np.round(mean_an.numpy(), 3)}  |  std {np.round(s.std(0).numpy(), 3)} vs {np.round(torch.sqrt(torch.diag(cov_an)).numpy(), 3)}"""
    )


for name, target in TARGETS.items():
    post = bayes.sample(
        target,
        "hmc",
        chains=4,
        warmup=500,
        draws=1000,
        seed=0,
        num_steps=10,
        target_accept_prob=0.8,
        progress=False,
    )
    s = draws(post)
    results["HMC", name] = s
    report(target, s, f"""HMC/{name}""")
for name, target in TARGETS.items():
    post = bayes.fit(target, "mvn", steps=2000, lr=0.01, n_samples=2000, seed=0)
    s = draws(post)
    results["VI", name] = s
    report(target, s, f"""VI/{name}""")
for name, target in TARGETS.items():
    post = bayes.svgd(
        target,
        "rbf",
        n_particles=80,
        steps=1000,
        lr=0.05,
        seed=0,
        particle_init="prior",
    )
    s = draws(post)
    results["SVGD", name] = s
    report(target, s, f"""SVGD/{name}""")


def find_map(target, steps=300, lr=0.1):
    """MAP model by Adam ascent on log_prob from m_int."""
    m = target.m_int.clone().requires_grad_(True)
    opt = torch.optim.Adam([m], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        (-target.log_prob(m)).backward()
        opt.step()
    return m.detach()


for name, target in TARGETS.items():
    m_map = find_map(target)
    post = bayes.laplace(target, m_map, n_samples=4000, seed=0, progress=False)
    s = draws(post)
    results["Laplace", name] = s
    print(
        f"""[Laplace/{name}] m_map {np.round(m_map.numpy(), 3)}  |  map_grad_norm {post.metadata["map_grad_norm"]:.2e}"""
    )
    report(target, s, f"""Laplace/{name}""")
methods = ["HMC", "VI", "SVGD", "Laplace"]
print(f"""\n{"target":>10} | {"method":>8} | {"std m1":>8} {"std m2":>8} | analytic""")
for name in TARGETS:
    _, cov_an = TARGETS[name].analytic_moments()
    std_an = torch.sqrt(torch.diag(cov_an)).numpy()
    ys = [results[m, name].std(0) for m in methods]
    for m, y in zip(methods, ys):
        print(
            f"""{name:>10} | {m:>8} | {y[0]:8.3f} {y[1]:8.3f} | {std_an[0]:.3f} {std_an[1]:.3f}"""
        )
    lim = 1.1 * float(max(std_an.max(), max((y.max() for y in ys))))
for (method, name), samples in results.items():
    write_array(out / name / method.lower() / "samples.h5", samples)
    mean, covariance = TARGETS[name].analytic_moments()
    write_array(out / name / method.lower() / "mean_obs.h5", mean)
    write_array(out / name / method.lower() / "covariance_obs.h5", covariance)
