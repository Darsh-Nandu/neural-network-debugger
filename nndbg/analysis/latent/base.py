"""LatentAnalyzer — where do activations sit in a compressed latent space?

Trains a small VAE on a layer's pooled activations, giving you a
low-dimensional, visualizable coordinate for every example plus a
reconstruction-error signal for flagging out-of-distribution activations.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from nndbg.analysis.latent.results import LatentResult
from nndbg.core.collect import Pooling
from nndbg.training.model import ActivationModel
from nndbg.training.trainer import fit

if TYPE_CHECKING:
    from nndbg.inspector import Inspector


class ActivationVAE(ActivationModel):
    """A small variational autoencoder over activation vectors:
    ``input_dim -> hidden_dim -> latent_dim`` (encoder, with a
    reparameterized Gaussian bottleneck) and the mirrored decoder.
    """

    def __init__(self, input_dim: int, latent_dim: int = 2, hidden_dim: int = 64, kl_weight: float = 1e-3) -> None:
        super().__init__(input_dim=input_dim, latent_dim=latent_dim, hidden_dim=hidden_dim, kl_weight=kl_weight)
        self.kl_weight = kl_weight
        self.encoder_hidden = nn.Linear(input_dim, hidden_dim)
        self.encoder_mu = nn.Linear(hidden_dim, latent_dim)
        self.encoder_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder_hidden = nn.Linear(latent_dim, hidden_dim)
        self.decoder_out = nn.Linear(hidden_dim, input_dim)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.encoder_hidden(x))
        return self.encoder_mu(h), self.encoder_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.decoder_hidden(z))
        return self.decoder_out(h)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)
        return reconstruction, mu, logvar

    def loss(self, x, reconstruction, mu, logvar, kl_weight: float = 1e-3) -> torch.Tensor:
        recon_loss = F.mse_loss(reconstruction, x, reduction="mean")
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + kl_weight * kl

    def features_of(self, x):
        mean = self.encode(x)[0].clone()
        mean[:, : self._skipped(x)] = 0
        return mean

    def training_loss(self, x, y):
        return self.loss(x, *self(x), self.kl_weight), {}


class LatentAnalyzer:
    """Example::

        vae = inspector.latent.train(dataset, layer="transformer.h.4", latent_dim=2)
        result = inspector.latent.encode(dataset, layer="transformer.h.4")
        result.plot()
        result.anomalies()  # indices of outlier examples
    """

    def __init__(self, inspector: Inspector) -> None:
        self._inspector = inspector
        self._trained: dict[str, ActivationVAE] = {}

    def train(
        self,
        dataset: Sequence[torch.Tensor],
        *,
        layer: str,
        latent_dim: int = 2,
        hidden_dim: int = 64,
        pooling: Pooling = "last",
        epochs: int = 50,
        lr: float = 1e-3,
        kl_weight: float = 1e-3,
        batch_size: int = 32,
        **options,
    ) -> ActivationVAE:
        """Train a VAE on ``layer``'s activations, collected across every
        example in ``dataset``. Registers the trained VAE so a later
        ``encode(..., layer=layer)`` call can reuse it. Keep it for later with
        ``vae.save(path)`` and ``ActivationVAE.load(path)``. ``options`` are
        fields of :class:`~nndbg.TrainConfig`."""
        def build(input_dim: int, _: int) -> ActivationVAE:
            return ActivationVAE(input_dim, latent_dim=latent_dim, hidden_dim=hidden_dim, kl_weight=kl_weight)

        if "steps" not in options:
            options["epochs"] = epochs
        vae = fit(
            self._inspector, build, dataset, layer=layer, pooling=pooling, lr=lr, batch_size=batch_size, **options
        )
        self._trained[layer] = vae
        return vae

    def encode(
        self,
        dataset: Sequence[torch.Tensor],
        *,
        layer: str,
        vae: ActivationVAE | None = None,
        pooling: Pooling = "last",
        labels: list | None = None,
    ) -> LatentResult:
        """Encode ``dataset`` through a (trained) VAE: the deterministic
        latent mean per example, plus a reconstruction error usable as an
        anomaly score."""
        if vae is None:
            if layer not in self._trained:
                raise RuntimeError(
                    f"No trained VAE for layer {layer!r}. Call "
                    f"inspector.latent.train(dataset, layer={layer!r}) first, or pass vae=..."
                )
            vae = self._trained[layer]

        inspector = self._inspector
        activations = inspector.collect(dataset, [layer], pooling=pooling)
        X = activations[layer].float().to(inspector.device)

        vae.eval()
        with torch.no_grad():
            mu, _ = vae.encode(X)
            reconstruction = vae.decode(mu)
            errors = F.mse_loss(reconstruction, X, reduction="none").mean(dim=-1)

        return LatentResult(
            latent=mu.cpu(),
            reconstruction_error=errors.cpu(),
            layer=layer,
            loss_history=list(getattr(vae, "loss_history", [])),
            labels=labels,
        )
