"""Sparse dictionary models: sparse autoencoders and transcoders."""
from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from nndbg.training.model import ActivationModel


class SparseAutoencoder(ActivationModel):
    """``x -> sparse features -> reconstruction of the target``.

    With the default target (``x`` itself) this is a sparse autoencoder. With
    another layer's activations as the target it is a :class:`Transcoder`.

    Inputs and outputs are in the network's own units: activations are scaled
    to a standard size inside, so the same hyperparameters suit every layer.
    Decoder directions have unit length.

    Args:
        input_dim: width of the activations read.
        n_features: number of features to learn.
        activation: ``"topk:<k>"``: exactly ``k`` active features per token
            (Gao et al. 2024). ``"batchtopk:<k>"``: ``k`` on average, more for
            tokens that need more (Bussmann et al. 2024). ``"relu"``: sparsity
            from an L1 penalty (Bricken et al. 2023).
        l1_coeff: strength of the L1 penalty (``"relu"`` only).
        target_dim: width of the activations predicted, if different.
        dead_after: a feature silent for this many steps counts as dead, and
            is trained on what the others fail to reconstruct until it revives.
        aux_coeff: weight of that revival loss; 0 turns it off.
    """

    def __init__(
        self,
        input_dim: int,
        n_features: int,
        *,
        activation: str = "topk:32",
        l1_coeff: float = 0.15,
        target_dim: int | None = None,
        dead_after: int = 200,
        aux_coeff: float = 1 / 32,
    ) -> None:
        target_dim = target_dim or input_dim
        super().__init__(
            input_dim=input_dim, n_features=n_features, activation=activation, l1_coeff=l1_coeff,
            target_dim=target_dim, dead_after=dead_after, aux_coeff=aux_coeff,
        )
        self.kind, self.k = _parse_activation(activation)
        if self.k is not None and self.k > n_features:
            raise ValueError(f"activation={activation!r} needs at least {self.k} features, got {n_features}.")
        self.activation_name = activation
        self.l1_coeff, self.dead_after, self.aux_coeff = l1_coeff, dead_after, aux_coeff
        self.encoder = nn.Linear(input_dim, n_features)
        self.decoder = nn.Linear(n_features, target_dim)
        with torch.no_grad():
            self.decoder.weight.copy_(F.normalize(torch.randn_like(self.decoder.weight), dim=0))
            if target_dim == input_dim:
                self.encoder.weight.copy_(self.decoder.weight.T)  # start out nearly invertible
            self.encoder.bias.zero_()
            self.decoder.bias.zero_()
        self.register_buffer("input_scale", torch.ones(()))
        self.register_buffer("target_scale", torch.ones(()))
        self.register_buffer("target_norm", torch.ones(()))  # typical norm, for steering
        self.register_buffer("input_mean", torch.zeros(input_dim))
        self.register_buffer("threshold", torch.zeros(()))  # batchtopk, outside training
        self.register_buffer("silent_steps", torch.zeros(n_features, dtype=torch.long))

    @property
    def n_features(self) -> int:
        return self.encoder.out_features

    # ------------------------------------------------------------------
    # Using it
    # ------------------------------------------------------------------
    def _pre(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.encoder.weight.dtype) * self.input_scale
        return F.relu(self.encoder(x - self.input_mean))

    def _sparsify(self, pre: torch.Tensor) -> torch.Tensor:
        if self.kind == "topk":
            values, index = pre.topk(self.k, dim=-1)
            return torch.zeros_like(pre).scatter_(-1, index, values)
        if self.kind == "batchtopk":
            if not self.training:
                return pre * (pre > self.threshold)
            n = min(self.k * pre[..., 0].numel(), pre.numel())
            smallest = pre.flatten().topk(n).values[-1]
            with torch.no_grad():  # running estimate, so single tokens can be encoded later
                fresh = self.threshold == 0
                self.threshold.copy_(smallest if fresh else 0.99 * self.threshold + 0.01 * smallest)
            return pre * (pre >= smallest)
        return pre

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Feature activations ``(..., n_features)`` of activations ``(..., input_dim)``."""
        return self._sparsify(self._pre(x))

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        """Activations rebuilt from features."""
        return self.decoder(features) / self.target_scale

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encode(x)
        return features, self.decode(features)

    def direction(self, feature: int) -> torch.Tensor:
        """What one unit of a feature adds to the activation, ``(target_dim,)``."""
        return (self.decoder.weight[:, feature] / self.target_scale).detach()

    @property
    def dead_features(self) -> torch.Tensor:
        """Mask of features that had stopped firing when training ended."""
        return self.silent_steps >= self.dead_after

    def steering_vector(self, feature: int, name: str | None = None):
        """A feature as a steering vector, for ``inspector.steering``."""
        from nndbg.analysis.steering.results import SteeringVector

        self._need_layer()
        self._check([feature])
        return SteeringVector(
            name=name or f"feature {feature}",
            layer=self.write,
            vector=self.direction(feature).float().cpu(),
            method="feature",
            activation_norm=float(self.target_norm),
        )

    # ------------------------------------------------------------------
    # Inside the network
    # ------------------------------------------------------------------
    def edits(
        self,
        set: Mapping[int, float] | None = None,  # noqa: A002
        scale: Mapping[int, float] | None = None,
        add: Mapping[int, float] | None = None,
    ) -> dict[str, list]:
        """Edits for ``inspector.intervene`` that change chosen features::

            with inspector.intervene(sae.edits(set={42: 0})):       # switch off
            with inspector.intervene(sae.edits(scale={42: 3.0})):   # amplify
            with inspector.intervene(sae.edits(add={42: 10.0})):    # force on
        """
        self._check([*(set or {}), *(scale or {}), *(add or {})])

        def change(features: torch.Tensor) -> torch.Tensor:
            out = features.clone()
            for index, factor in (scale or {}).items():
                out[..., index] *= factor
            for index, amount in (add or {}).items():
                out[..., index] += amount
            for index, value in (set or {}).items():
                out[..., index] = value
            return out

        return self.feature_edits(change)

    def _check(self, features) -> None:
        for index in features:
            if not 0 <= index < self.n_features:
                raise IndexError(f"Feature {index} is out of range: there are {self.n_features}.")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    @torch.no_grad()
    def setup(self, x: torch.Tensor, y: torch.Tensor) -> None:
        # Scale so that the typical centered norm is sqrt(dim), i.e. unit variance.
        def scale(a: torch.Tensor) -> torch.Tensor:
            spread = (a - a.mean(0)).norm(dim=-1).median()
            return a.shape[-1] ** 0.5 / spread if spread > 0 else torch.ones_like(spread)

        self.input_scale.copy_(scale(x))
        self.target_scale.copy_(scale(y))
        self.target_norm.copy_(y.norm(dim=-1).median())
        self.input_mean.copy_(x.mean(0) * self.input_scale)
        self.decoder.bias.copy_(y.mean(0) * self.target_scale)

    def training_loss(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, dict]:
        pre = self._pre(x)
        features = self._sparsify(pre)
        target = y.to(pre.dtype) * self.target_scale
        error = target - self.decoder(features)
        recon = error.pow(2).sum(-1).mean()
        loss = recon

        if self.kind == "relu":
            ramp = min(1.0, self.progress / 0.1)  # let features form before pruning them
            # Error grows with width and activations with its square root, so this
            # factor lets one coefficient suit layers of any width.
            penalty = self.l1_coeff * target.shape[-1] ** 0.5
            loss = loss + ramp * penalty * features.sum(-1).mean()

        fired = (features > 0).any(dim=0)
        self.silent_steps.copy_(torch.where(fired, 0, self.silent_steps + 1))
        dead = self.dead_features
        n_dead = int(dead.sum())
        if self.aux_coeff and n_dead:
            k = min(max(1, target.shape[-1] // 2), n_dead)
            # Dead features may sit below the ReLU, where they get no gradient.
            raw = self.encoder(x.to(pre.dtype) * self.input_scale - self.input_mean)
            values, index = raw.masked_fill(~dead, float("-inf")).topk(k, dim=-1)
            revived = torch.zeros_like(raw).scatter(-1, index, F.softplus(values))
            aux = (error.detach() - revived @ self.decoder.weight.T).pow(2).sum(-1).mean()
            loss = loss + self.aux_coeff * aux

        variance = (target - target.mean(0)).pow(2).sum(-1).mean().clamp_min(1e-12)
        return loss, {
            "explained_variance": 1 - recon.detach() / variance,
            "l0": (features > 0).float().sum(-1).mean(),
            "dead": n_dead / self.n_features,
        }

    @torch.no_grad()
    def after_backward(self) -> None:
        # Drop the part of the gradient that only changes the directions' length.
        weight = self.decoder.weight
        if weight.grad is not None:
            weight.grad -= (weight.grad * weight).sum(0, keepdim=True) * weight

    @torch.no_grad()
    def after_step(self) -> None:
        self.decoder.weight.copy_(F.normalize(self.decoder.weight, dim=0))

    def __repr__(self) -> str:
        where = self.read if self.read == self.write else f"{self.read} -> {self.write}"
        text = f"{type(self).__name__}({where}, {self.n_features} features, {self.activation_name}"
        if self.history:
            last = self.history[-1]
            text += (
                f", explained variance {last['explained_variance']:.1%}, "
                f"L0 {last['l0']:.1f}, dead {last['dead']:.1%}"
            )
        return text + ")"


class Transcoder(SparseAutoencoder):
    """Predicts a module's *output* from its *input* through sparse features,
    so it stands in for the computation itself, usually an MLP (Dunefsky et
    al. 2024). Same options as :class:`SparseAutoencoder`."""


def _parse_activation(activation: str) -> tuple[str, int | None]:
    if activation == "relu":
        return "relu", None
    kind, _, k = str(activation).partition(":")
    if kind in ("topk", "batchtopk") and k.isdigit() and int(k) > 0:
        return kind, int(k)
    raise ValueError(
        f"activation must be 'relu', 'topk:<k>' or 'batchtopk:<k>' (e.g. 'topk:32'); got {activation!r}"
    )
