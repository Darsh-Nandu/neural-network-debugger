"""Result type for the concept-erasure plane."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from nndbg.core.interventions import Project
from nndbg.core.results import Result


@dataclass
class ErasureResult(Result):
    """A fitted erasure: ``x -> projection @ (x - center) + center``.

    For INLP, the traces hold probe accuracy *before* each projection step. For
    LEACE they hold two values: before and after the erasure.
    """

    concept: str
    layer: str
    projection: torch.Tensor      # (d, d)
    accuracy_trace: list[float]   # probe accuracy on the training examples
    n_iters: int                  # iterations actually executed
    method: str = "inlp"
    center: torch.Tensor | None = None
    test_accuracy_trace: list[float] | None = None  # on held-out examples
    chance: float | None = None   # accuracy of guessing the largest class

    def apply(self, activations: torch.Tensor) -> torch.Tensor:
        """Remove the concept from ``(..., d)`` activations of this layer."""
        return self.edit()(activations.float())

    def edit(self, positions=None) -> Project:
        """This erasure as an intervention for ``inspector.intervene``."""
        return Project(self.projection, self.center, positions=positions)

    def _series(self) -> tuple[list, dict[str, list[float]], str, str]:
        n = len(self.accuracy_trace)
        series = {"training examples": self.accuracy_trace}
        if self.test_accuracy_trace is not None:
            series["held-out examples"] = self.test_accuracy_trace
        if self.chance is not None:
            series["chance"] = [self.chance] * n
        x, xlabel = (["before", "after"], "") if self.method == "leace" else (list(range(n)), "directions removed")
        return x, series, xlabel, f"{self.method.upper()} concept erasure — {self.concept!r} @ {self.layer}"

    def plot(self, ax=None):
        from nndbg.viz.plotting import line

        x, series, xlabel, title = self._series()
        return line(x, series, title=title, xlabel=xlabel, ylabel="probe accuracy", ax=ax)

    def plotly(self):
        from nndbg.viz.plotly_backend import line

        x, series, xlabel, title = self._series()
        return line(x, series, title=title, xlabel=xlabel, ylabel="probe accuracy")

    def __repr__(self) -> str:
        trace = self.test_accuracy_trace or self.accuracy_trace
        kind = "held-out" if self.test_accuracy_trace else "train"
        change = f"{trace[0]:.3f} -> {trace[-1]:.3f}" if trace else "n/a"
        return (
            f"ErasureResult(concept={self.concept!r}, method={self.method!r}, layer={self.layer!r}, "
            f"iters={self.n_iters}, {kind} accuracy {change})"
        )
