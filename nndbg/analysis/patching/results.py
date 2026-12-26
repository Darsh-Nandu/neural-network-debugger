"""Result type for the activation-patching / causal-tracing plane."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from nndbg.core.results import Result


@dataclass
class PatchingResult(Result):
    """Effect of patching each layer (row) at each position or head (column).

    For ``causal_trace``, ``heads`` and ``attribution_patching``,
    ``matrix[i, j]`` is a fraction of the gap in ``metric`` between the clean
    and corrupted runs: recovered by the patch (``direction="denoise"``) or
    destroyed by it (``"noise"``). 1.0 = the whole gap, 0.0 = no effect.

    For ``mean_ablation`` it is ``clean - ablated`` in units of the metric.
    Positive = that position matters; near zero = unimportant.
    """

    matrix: torch.Tensor   # (n_layers, n_columns)
    layers: list[str]
    positions: list[int]
    tokens: list[str] | None
    target: int
    method: str = "causal_trace"
    metric: str = "logit"
    foil: int | None = None
    direction: str = "denoise"
    columns: str = "position"  # what a column is: "position" or "head"
    clean_value: float | None = None
    corrupted_value: float | None = None

    def best_cell(self) -> tuple[str, int, float]:
        """The (layer, position) with the highest absolute value."""
        abs_mat = self.matrix.abs()
        i, j = divmod(int(abs_mat.argmax()), abs_mat.shape[1])
        return self.layers[i], self.positions[j], float(self.matrix[i, j])

    def top_cells(self, k: int = 5) -> list[tuple[str, int, float]]:
        """The ``k`` strongest ``(layer, position or head, score)`` cells."""
        order = self.matrix.abs().flatten().argsort(descending=True)[:k].tolist()
        n = self.matrix.shape[1]
        return [(self.layers[i // n], self.positions[i % n], float(self.matrix[i // n, i % n])) for i in order]

    def _labels(self) -> tuple[list[str], str, str]:
        if self.columns == "position" and self.tokens:
            columns = [self.tokens[p] for p in self.positions]
        else:
            columns = [str(p) for p in self.positions]
        effect = {
            "mean_ablation": f"{self.metric} drop",
        }.get(self.method, f"{self.metric} " + ("recovery" if self.direction == "denoise" else "loss"))
        title = f"{self.method.replace('_', ' ').capitalize()} — {effect} (target id={self.target})"
        return columns, effect, title

    def plot(self, ax=None):
        from nndbg.viz.plotting import heatmap

        columns, effect, title = self._labels()
        return heatmap(
            self.matrix.numpy(),
            xticklabels=columns,
            yticklabels=self.layers,
            title=title,
            xlabel=self.columns,
            ylabel="layer",
            colorbar_label=effect,
            diverging=True,
            ax=ax,
        )

    def plotly(self):
        from nndbg.viz.plotly_backend import heatmap

        columns, _, title = self._labels()
        # Plotly merges equal category labels, so number repeated tokens.
        columns = [f"{i}: {c}" for i, c in zip(self.positions, columns)] if self.tokens else columns
        return heatmap(self.matrix.numpy(), xticklabels=columns, yticklabels=self.layers, title=title, diverging=True)

    def __repr__(self) -> str:
        layer, pos, score = self.best_cell()
        return (
            f"PatchingResult(method={self.method!r}, shape={tuple(self.matrix.shape)}, "
            f"target={self.target}, best=({layer!r}, {self.columns}={pos}, score={score:.3f}))"
        )
