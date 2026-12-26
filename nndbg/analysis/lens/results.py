"""Result types for the lens plane."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from nndbg.core.results import Result


@dataclass
class LensResult(Result):
    """What each layer would predict if the model stopped there.

    Rows are layers, columns are token positions.
    """

    method: str
    layers: list[str]
    tokens: list[str] | None
    top_ids: torch.Tensor  # (layers, positions, k)
    top_probs: torch.Tensor  # (layers, positions, k)
    top_tokens: list[list[list[str]]] | None  # text of top_ids
    target: int
    target_prob: torch.Tensor  # (layers, positions)
    target_rank: torch.Tensor  # (layers, positions); 0 = top prediction
    kl: torch.Tensor  # KL(model output || lens), (layers, positions)
    entropy: torch.Tensor  # (layers, positions), nats

    def predictions(self, position: int = -1) -> list[tuple[str, str | int, float]]:
        """``(layer, top token, probability)`` for every layer at a position."""
        out = []
        for i, layer in enumerate(self.layers):
            token = self.top_tokens[i][position][0] if self.top_tokens else int(self.top_ids[i, position, 0])
            out.append((layer, token, float(self.top_probs[i, position, 0])))
        return out

    def decision_layer(self, position: int = -1) -> str | None:
        """First layer from which the target stays the top prediction."""
        is_top = (self.target_rank[:, position] == 0).tolist()
        if not is_top[-1]:
            return None
        first = len(is_top) - 1
        while first > 0 and is_top[first - 1]:
            first -= 1
        return self.layers[first]

    def plot(self, value: str = "top_prob", ax=None):
        """Heatmap of ``"top_prob"`` (default), ``"target_prob"``, ``"kl"`` or
        ``"entropy"``, labelled with each cell's top token."""
        from nndbg.viz.plotting import heatmap

        grid = self._grid(value)
        labels = [[cell[0] for cell in row] for row in self.top_tokens] if self.top_tokens else None
        if ax is None:
            import matplotlib.pyplot as plt

            size = (max(7.0, 0.95 * grid.shape[1] + 2.5), max(3.5, 0.36 * grid.shape[0] + 1.5))
            _, ax = plt.subplots(figsize=size, dpi=110)
        return heatmap(
            grid.numpy(), xticklabels=self.tokens, yticklabels=self.layers, annotations=labels,
            title=f"{self.method.capitalize()} lens", xlabel="token", ylabel="layer",
            colorbar_label=value.replace("_", " "), ax=ax,
        )

    def plotly(self, value: str = "top_prob"):
        from nndbg.viz.plotly_backend import heatmap

        columns = [f"{i}: {t}" for i, t in enumerate(self.tokens)] if self.tokens else None
        return heatmap(
            self._grid(value).numpy(), xticklabels=columns, yticklabels=self.layers,
            title=f"{self.method.capitalize()} lens",
        )

    def _grid(self, value: str) -> torch.Tensor:
        grids = {
            "top_prob": self.top_probs[..., 0], "target_prob": self.target_prob,
            "kl": self.kl, "entropy": self.entropy,
        }
        if value not in grids:
            raise ValueError(f"value must be one of {list(grids)}, got {value!r}")
        return grids[value]

    def __repr__(self) -> str:
        return (
            f"LensResult(method={self.method!r}, layers={len(self.layers)}, target={self.target}, "
            f"decision_layer={self.decision_layer()!r})"
        )


@dataclass
class JacobianLens(Result):
    """Fitted Jacobians: ``matrices[i]`` maps layer ``i``'s residual stream to
    its average first-order effect on the final layer's. Save it as ``.pt``."""

    layers: list[str]
    matrices: torch.Tensor  # (layers, d_model, d_model)
    n_prompts: int

    def matrix(self, layer: str) -> torch.Tensor:
        try:
            return self.matrices[self.layers.index(layer)]
        except ValueError:
            raise ValueError(f"This Jacobian lens was not fitted at {layer!r}. Fitted: {self.layers}") from None

    def __repr__(self) -> str:
        return f"JacobianLens(layers={len(self.layers)}, d_model={self.matrices.shape[-1]}, n_prompts={self.n_prompts})"
