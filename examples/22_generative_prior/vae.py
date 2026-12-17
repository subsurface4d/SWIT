"""The generative prior — defined here, in the example, not in ``swit``.

Everything in this module is *the new model* that example 22 adds on top
of the package: a flow-surrogate ensemble of CO2 plumes, a small
convolutional VAE trained on it, and the thin
:class:`~swit.models.base.Map` that turns the trained decoder into a
first-class swit operator. Nothing here is generic enough to belong in
``swit`` — the package already ships the pieces that *are*
(:class:`~swit.models.rock.CO2RockPhysicsMap`, ``Pad``/``Restriction``/
``Bias``, ``Problem.log_prob``, ``swit.solver.bayes``), and this file is
what a user writes when their prior is a trained network.

The three pieces, in the order ``01_run.py`` uses them:

1. :func:`plume_ensemble` — prior CO2 saturation realizations. A cheap
   stand-in for the reservoir flow simulations of Li et al. (2026):
   buoyancy-driven tongues ponded under a stack of baffles, fed by a
   chimney at the injection column, with the volume split, the front
   extents, the dip drift and the wedge taper all randomized. Swap this
   one function for real flow output and the rest of the example is
   unchanged.
2. :class:`PlumeVAE` — the generative model. Convolutional encoder /
   decoder with a Gaussian likelihood; ``GroupNorm`` (not ``BatchNorm``)
   so a single decode is deterministic and batch-independent, which is
   what a differentiable operator inside an MCMC chain needs.
3. :class:`VAEDecoderMap` — ``Map`` from the latent vector to the CO2
   saturation field. Composed with the rock physics and the embedding it
   gives the full parameter->model chain, so the latent code is what
   ``swit.minimize`` optimizes and ``swit.solver.bayes`` samples.

Reference: Li, Wang, Durlofsky & Biondi, *Bayesian Full-Waveform
Monitoring of CO2 Storage With Fluid-Flow Priors via Generative
Modeling*, JGR: Machine Learning and Computation 3, e2025JH001190 (2026)
— https://github.com/subsurface4d/bayesian-fwi-flow-prior
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.special import expit
from torch import nn

from swit.core import runtime
from swit.core.spaces import Axis, ModelSpace, VectorSpace
from swit.models.base import Map

__all__ = [
    "PlumeVAE",
    "VAEDecoderMap",
    "load_vae",
    "plume_ensemble",
    "save_vae",
    "train_vae",
]


# ---------------------------------------------------------------------------
# 1. Prior ensemble — the flow-simulation surrogate
# ---------------------------------------------------------------------------
def plume_ensemble(
    n_real: int,
    *,
    nz: int = 32,
    nx: int = 192,
    dz: float = 5.0,
    dx: float = 5.0,
    seed: int = 0,
) -> np.ndarray:
    """Draw ``n_real`` prior CO2 saturation fields on the plume window.

    Each realization stacks 3-6 buoyant tongues: a unit ponds under its
    baffle, thins to a feather edge at the front, drifts down-dip, and is
    fed by a narrow chimney at the injection column. The randomized
    controls are the injection column, the number of units and their
    depths, the volume split between them (biased upward — buoyancy), the
    front half-length and its left/right asymmetry, the wedge exponent,
    the peak saturation, and a smooth lateral roughness on the thickness.

    Parameters
    ----------
    n_real : int
        Number of realizations.
    nz, nx : int, optional
        Plume-window grid (default 32 x 192 cells).
    dz, dx : float, optional
        Grid spacing in metres (default 5 m).
    seed : int, optional
        RNG seed.

    Returns
    -------
    numpy.ndarray
        ``(n_real, nz, nx)`` saturations in ``[0, 1]``, float32.
    """
    rng = np.random.default_rng(seed)
    x = np.arange(nx) * dx
    zi = np.arange(nz)[:, None].astype(np.float64)  # (nz, 1) cell index
    x_mid = 0.5 * (nx - 1) * dx

    out = np.zeros((n_real, nz, nx), np.float32)
    for r in range(n_real):
        x_inj = x_mid + rng.normal(0.0, 0.05 * nx * dx)  # injection column
        n_unit = int(rng.integers(3, 7))
        # baffle depths: top of each unit, 3-6 cells apart, clear of the edges
        gaps = rng.integers(3, 7, size=n_unit - 1)
        top0 = int(rng.integers(1, max(2, nz - 4 - int(gaps.sum()))))
        tops = np.concatenate([[top0], top0 + np.cumsum(gaps)])
        tops = tops[tops <= nz - 4]
        n_unit = len(tops)

        # volume split, biased toward the shallow units (buoyancy)
        depth_rank = np.linspace(1.0, 0.25, n_unit)  # shallowest first
        w = rng.dirichlet(2.0 * depth_rank)
        L0 = rng.uniform(150.0, 300.0)  # reference front half-length [m]
        L_max = 0.36 * nx * dx  # fronts stay inside the window
        dip = rng.normal(0.0, 0.25)  # lateral drift per unit of depth
        h0 = rng.uniform(2.5, 5.0)  # reference ponded thickness [cells]
        p = rng.uniform(1.5, 3.0)  # wedge exponent (feather edge)
        s_max = rng.uniform(0.45, 0.80)  # peak CO2 saturation
        asym = rng.uniform(-0.3, 0.3)  # updip / downdip front asymmetry

        s = np.zeros((nz, nx))
        for k, top in enumerate(tops):
            vol = w[k] * n_unit  # ~1 on average
            half = min(L0 * np.sqrt(max(vol, 1e-3)), L_max)
            x_c = x_inj + dip * (tops[-1] - top) * dz  # down-dip drift
            # smooth lateral roughness on the thickness (+-20 %)
            rough = 1.0 + 0.2 * gaussian_filter1d(rng.standard_normal(nx), 6.0) * 3.0
            side = np.where(x >= x_c, 1.0 + asym, 1.0 - asym)
            u = np.abs(x - x_c) / (half * side)
            thick = h0 * np.sqrt(max(vol, 1e-3))
            t = thick * np.clip(1.0 - u**p, 0.0, None) * np.clip(rough, 0.3, 1.7)

            # soft box between the baffle and the (x-dependent) base
            sharp = 1.5
            mask = expit(sharp * (zi - top + 0.5)) * expit(
                sharp * (top + t[None, :] - zi)
            )
            s = np.maximum(s, s_max * mask * (t[None, :] > 0.15))

        # feeder chimney: narrow, partially saturated, deepest unit to top
        w_ch = rng.uniform(8.0, 20.0)
        chim = np.exp(-0.5 * ((x - x_inj) / w_ch) ** 2)[None, :]
        span = (zi >= tops[0]) & (zi <= tops[-1])
        s = np.maximum(s, 0.35 * s_max * chim * span)

        out[r] = np.clip(gaussian_filter(s, 0.7), 0.0, 1.0)

    return out


# ---------------------------------------------------------------------------
# 2. The VAE
# ---------------------------------------------------------------------------
@dataclass
class VAEConfig:
    """Architecture of :class:`PlumeVAE` (round-tripped by the checkpoint)."""

    shape: tuple[int, int] = (32, 192)
    latent_dim: int = 16
    channels: tuple[int, ...] = (16, 32, 64, 128)
    groups: int = 4

    @property
    def bottleneck(self) -> tuple[int, int, int]:
        """``(C, nz, nx)`` of the encoder output."""
        f = 2 ** len(self.channels)
        nz, nx = self.shape
        if nz % f or nx % f:
            raise ValueError(
                f"shape {self.shape} must be divisible by {f} "
                f"({len(self.channels)} stride-2 stages)"
            )
        return (self.channels[-1], nz // f, nx // f)


class PlumeVAE(nn.Module):
    """Convolutional VAE over CO2 saturation fields.

    A standard encoder/decoder pair with a Gaussian latent and a sigmoid
    output (saturation lives in ``[0, 1]`` by construction). Two choices
    matter downstream:

    - **GroupNorm, not BatchNorm.** The decoder is evaluated one sample at
      a time inside the misfit chain; batch statistics would make that
      evaluation depend on the batch and break the gradient HMC needs.
    - **Decoder kept separate.** :meth:`decode` is the only piece the
      inversion touches — it is what :class:`VAEDecoderMap` wraps.

    Parameters
    ----------
    shape : tuple of int, optional
        Saturation-window grid ``(nz, nx)``; each dimension must be
        divisible by ``2 ** len(channels)``.
    latent_dim : int, optional
        Latent dimension — the number of parameters the FWI inverts for.
    channels : tuple of int, optional
        Encoder channel widths, one per stride-2 stage.
    groups : int, optional
        ``GroupNorm`` group count.

    Examples
    --------
    >>> vae = PlumeVAE(shape=(32, 192), latent_dim=16)
    >>> s = vae.decode(torch.zeros(1, 16))       # (1, 1, 32, 192)
    """

    def __init__(
        self,
        shape: tuple[int, int] = (32, 192),
        latent_dim: int = 16,
        channels: tuple[int, ...] = (16, 32, 64, 128),
        groups: int = 4,
    ):
        super().__init__()
        self.cfg = VAEConfig(
            tuple(shape), int(latent_dim), tuple(channels), int(groups)
        )
        self.latent_dim = self.cfg.latent_dim
        c_b, nz_b, nx_b = self.cfg.bottleneck

        enc: list[nn.Module] = []
        c_in = 1
        for c in self.cfg.channels:
            enc += [
                nn.Conv2d(c_in, c, 3, stride=2, padding=1),
                nn.GroupNorm(min(groups, c), c),
                nn.SiLU(),
            ]
            c_in = c
        self.encoder = nn.Sequential(*enc)
        self.fc_mu = nn.Linear(c_b * nz_b * nx_b, latent_dim)
        self.fc_logvar = nn.Linear(c_b * nz_b * nx_b, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, c_b * nz_b * nx_b)
        dec: list[nn.Module] = []
        rev = list(self.cfg.channels[::-1])
        for c_out in [*rev[1:], rev[-1]]:
            dec += [
                nn.ConvTranspose2d(
                    c_in, c_out, 3, stride=2, padding=1, output_padding=1
                ),
                nn.GroupNorm(min(groups, c_out), c_out),
                nn.SiLU(),
            ]
            c_in = c_out
        self.decoder = nn.Sequential(*dec)
        self.head = nn.Sequential(nn.Conv2d(c_in, 1, 3, padding=1), nn.Sigmoid())

    # -- the three maps -------------------------------------------------
    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior parameters ``(mu, logvar)`` for a batch ``(B, 1, nz, nx)``."""
        h = self.encoder(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Saturation field(s) for latent codes ``(B, latent_dim)``."""
        h = self.fc_dec(z).view(z.shape[0], *self.cfg.bottleneck)
        return self.head(self.decoder(h))

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reconstruction and posterior parameters (training only)."""
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


def train_vae(
    vae: PlumeVAE,
    data: np.ndarray,
    *,
    epochs: int = 200,
    batch_size: int = 64,
    lr: float = 2e-3,
    beta: float = 1.0,
    sigma_rec: float = 0.05,
    val_frac: float = 0.1,
    device: Any = None,
    seed: int = 0,
    verbose: bool = True,
) -> list[dict[str, float]]:
    """Train ``vae`` on an ensemble of saturation fields.

    Maximizes the usual ELBO with an explicit Gaussian likelihood: the
    reconstruction term is ``|s - s_hat|^2 / (2 sigma_rec^2)`` summed over
    cells, so ``sigma_rec`` (not a bare weight) sets the balance against
    the KL term and ``beta`` stays at its ELBO value of 1.

    Parameters
    ----------
    vae : PlumeVAE
        Model to train (updated in place).
    data : numpy.ndarray
        ``(n_real, nz, nx)`` ensemble from :func:`plume_ensemble`.
    epochs, batch_size, lr : int, int, float, optional
        Optimization controls (Adam).
    beta : float, optional
        KL weight (1 = plain ELBO; >1 = beta-VAE).
    sigma_rec : float, optional
        Saturation reconstruction noise level.
    val_frac : float, optional
        Fraction of the ensemble held out for the validation curve.
    device : torch.device, optional
        Defaults to the swit runtime device.
    seed : int, optional
        RNG seed for the split and the minibatch order.
    verbose : bool, optional
        Print a progress line every 10 % of the run.

    Returns
    -------
    list of dict
        Per-epoch ``{"epoch", "loss", "rec", "kl", "val"}`` (train losses
        per sample; ``val`` is the held-out reconstruction RMSE).
    """
    device = runtime.get_device() if device is None else device
    vae.to(device=device, dtype=torch.float32)

    g = torch.Generator().manual_seed(seed)
    x = torch.as_tensor(data, dtype=torch.float32).unsqueeze(1)  # (N, 1, nz, nx)
    n_val = max(1, int(val_frac * len(x)))
    perm = torch.randperm(len(x), generator=g)
    x_val = x[perm[:n_val]].to(device)
    x_tr = x[perm[n_val:]].to(device)

    opt = torch.optim.Adam(vae.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    w_rec = 1.0 / (2.0 * sigma_rec**2)
    history: list[dict[str, float]] = []

    for ep in range(epochs):
        vae.train()
        order = torch.randperm(len(x_tr), generator=g).to(device)
        tot = {"loss": 0.0, "rec": 0.0, "kl": 0.0}
        for i in range(0, len(order), batch_size):
            xb = x_tr[order[i : i + batch_size]]
            recon, mu, logvar = vae(xb)
            rec = w_rec * ((recon - xb) ** 2).flatten(1).sum(1).mean()
            kl = (-0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(1)).mean()
            loss = rec + beta * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            nb = len(xb)
            tot["loss"] += float(loss) * nb
            tot["rec"] += float(rec) * nb
            tot["kl"] += float(kl) * nb
        sched.step()

        vae.eval()
        with torch.no_grad():
            mu, _ = vae.encode(x_val)
            val = float(((vae.decode(mu) - x_val) ** 2).mean().sqrt())
        mean = {k: v / len(x_tr) for k, v in tot.items()}
        row = {"epoch": ep + 1, "val": val, **mean}
        history.append(row)
        if verbose and ((ep + 1) % max(1, epochs // 10) == 0 or ep == 0):
            print(
                f"  epoch {ep + 1:4d}/{epochs}  loss {row['loss']:9.2f}  "
                f"rec {row['rec']:9.2f}  kl {row['kl']:7.2f}  "
                f"val RMSE {val:.4f}"
            )
    vae.eval()
    return history


def save_vae(vae: PlumeVAE, path: str | Path, **extra: Any) -> Path:
    """Write a checkpoint (weights + architecture + anything in ``extra``)."""
    path = Path(path)
    torch.save({"config": vars(vae.cfg), "state_dict": vae.state_dict(), **extra}, path)
    return path


def load_vae(path: str | Path, device: Any = None) -> tuple[PlumeVAE, dict[str, Any]]:
    """Rebuild a :class:`PlumeVAE` from a :func:`save_vae` checkpoint."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])
    cfg.pop("bottleneck", None)
    vae = PlumeVAE(**cfg)
    vae.load_state_dict(ckpt["state_dict"])
    vae.to(device=runtime.get_device() if device is None else device)
    vae.eval()
    return vae, ckpt


# ---------------------------------------------------------------------------
# 3. The decoder as a swit Map
# ---------------------------------------------------------------------------
class VAEDecoderMap(Map):
    """Latent code -> CO2 saturation field, as a swit operator.

    Wrapping the trained decoder in a :class:`~swit.models.base.Map` is
    all it takes to make the generative prior a first-class part of the
    inversion: the map composes with the rock physics and the propagator
    (``F @ embed @ rock @ vae_map``), so ``swit.minimize`` optimizes the
    latent code and ``swit.solver.bayes`` samples it, with the N(0, I)
    latent prior of the VAE supplied to ``Problem(prior=...)``.

    The decoder weights are frozen and the module is kept in ``eval``
    mode — the network is a fixed nonlinear reparameterization here, not
    something the inversion trains.

    Parameters
    ----------
    vae : PlumeVAE
        Trained generative model.
    space : ModelSpace
        Plume-window grid; the range is this grid with the single field
        ``("sco2",)``, i.e. exactly the domain of
        :class:`~swit.models.rock.CO2RockPhysicsMap`.
    label : str, optional
        Descriptive name (defaults to the class name).

    Raises
    ------
    ValueError
        If the decoder output grid does not match ``space``.

    Examples
    --------
    >>> vae_map = VAEDecoderMap(vae, plume_space)      # doctest: +SKIP
    >>> sco2 = vae_map(torch.zeros(vae.latent_dim))    # (1, nz, nx)
    """

    linearity = "nonlinear"

    def __init__(self, vae: PlumeVAE, space: ModelSpace, label: str | None = None):
        if tuple(vae.cfg.shape) != tuple(space.n):
            raise ValueError(
                f"decoder grid {tuple(vae.cfg.shape)} != plume window {tuple(space.n)}"
            )
        latent = VectorSpace(
            axes=[Axis("latent", vae.latent_dim)], label="latent", kind="real"
        )
        super().__init__(latent, space.with_fields(("sco2",)), label=label)
        self.vae = vae.eval().to(dtype=runtime.get_dtype())
        for p in self.vae.parameters():
            p.requires_grad_(False)

    def forward(self, m: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Decode ``m`` into a saturation field.

        Parameters
        ----------
        m : torch.Tensor
            Latent code ``(latent_dim,)``, or a batch ``(..., latent_dim)``
            — a leading draw axis is carried through, which is what makes
            pushing a whole posterior through the map a single call.
        **kwargs
            Ignored.

        Returns
        -------
        torch.Tensor
            ``(1, nz, nx)`` saturation field (``(..., 1, nz, nx)`` batched).
        """
        lead = m.shape[:-1]
        z = m.reshape(-1, self.domain.shape[-1])
        s = self.vae.decode(z)  # (B, 1, nz, nx)
        return s.reshape(*lead, *self.range.shape)


@dataclass
class PlumeWindow:
    """Index bookkeeping for the plume window inside the inversion grid.

    Attributes
    ----------
    iz0, ix0 : int
        Top-left corner of the plume window in the inversion grid.
    nz, nx : int
        Plume-window size in cells.
    pad : dict
        ``{"z": (before, after), "x": (before, after)}`` — the widths that
        take the plume window back to the inversion grid, ready for
        :class:`swit.operators.sampling.Pad`.
    """

    iz0: int
    ix0: int
    nz: int
    nx: int
    pad: dict[str, tuple[int, int]] = field(default_factory=dict)

    @classmethod
    def inside(
        cls, space: ModelSpace, iz0: int, ix0: int, nz: int, nx: int
    ) -> PlumeWindow:
        """Build the window and its pad widths inside ``space``."""
        nz_full, nx_full = space.n
        return cls(
            iz0=iz0,
            ix0=ix0,
            nz=nz,
            nx=nx,
            pad={
                "z": (iz0, nz_full - iz0 - nz),
                "x": (ix0, nx_full - ix0 - nx),
            },
        )

    def space(self, space: ModelSpace, fields: tuple[str, ...] = ("vp",)) -> ModelSpace:
        """The plume-window :class:`~swit.core.spaces.ModelSpace`.

        Coordinate-honest: the origin is shifted so the window keeps the
        depth/offset of the parent grid, which is what makes
        ``Pad(window).range`` reproduce the parent space exactly.
        """
        dz, dx = space.d
        oz, ox = space.o
        return ModelSpace(
            n=(self.nz, self.nx),
            d=(dz, dx),
            o=(oz + self.iz0 * dz, ox + self.ix0 * dx),
            fields=fields,
        )

    def cut(self, array: np.ndarray) -> np.ndarray:
        """Extract the window from a ``(nz, nx)`` array on the parent grid."""
        return array[self.iz0 : self.iz0 + self.nz, self.ix0 : self.ix0 + self.nx]


# ---------------------------------------------------------------------------
# Retraining the shipped prior:  python vae.py [n_real] [epochs]
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    n_real = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    ckpt = Path(__file__).resolve().parent / "../models/Decatur-CO2/vae_co2_prior.pt"

    runtime.set_device()
    runtime.set_seed(22)
    print(f"drawing {n_real} flow-surrogate realizations ...")
    ensemble = plume_ensemble(n_real, seed=1)
    print(f"training a 16-D prior for {epochs} epochs on {runtime.get_device()} ...")
    model = PlumeVAE(latent_dim=16)
    hist = train_vae(model, ensemble, epochs=epochs, seed=0)
    save_vae(model, ckpt, history=hist, n_real=n_real)
    print(f"wrote {ckpt.resolve()}  (val RMSE {hist[-1]['val']:.4f})")
