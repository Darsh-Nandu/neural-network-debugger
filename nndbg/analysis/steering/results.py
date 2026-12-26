"""Result types for the steering plane."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from nndbg.core.interventions import Add
from nndbg.core.results import Result


@dataclass
class SteeringVector(Result):
    """A direction in one layer's activations that stands for a behaviour."""

    name: str
    layer: str
    vector: torch.Tensor  # (hidden,)
    method: str
    activation_norm: float  # typical norm of this layer's activations
    separation: float | None = None  # share of (positive, negative) training pairs ordered correctly

    def edit(self, scale: float = 1.0, *, relative: bool = False, positions=None) -> Add:
        """The intervention that applies this vector.

        ``relative=True`` measures ``scale`` in units of the layer's typical
        activation norm, which makes strengths comparable between layers and
        models. Negative scales push away from the behaviour.
        """
        if relative:
            scale = scale * self.activation_norm / float(self.vector.norm().clamp_min(1e-12))
        return Add(self.vector, scale, positions=positions)

    def score(self, activations: torch.Tensor) -> torch.Tensor:
        """Projection of ``(..., hidden)`` activations onto the unit vector:
        a monitor for how strongly the behaviour is present."""
        unit = self.vector / self.vector.norm().clamp_min(1e-12)
        return activations.float() @ unit.to(activations.device, torch.float32)

    def __repr__(self) -> str:
        return (
            f"SteeringVector({self.name!r}, layer={self.layer!r}, method={self.method!r}, "
            f"norm={float(self.vector.norm()):.2f}"
            + (")" if self.separation is None else f", separation={self.separation:.3f})")
        )


@dataclass
class SteeringResult(Result):
    """Effect of a steering vector at several strengths."""

    name: str
    layer: str
    scales: list[float]
    values: list[float]
    metric: str
    completions: list[str] | None = None

    def plot(self, ax=None):
        from nndbg.viz.plotting import line

        return line(
            self.scales, {self.metric: self.values}, title=f"Steering {self.name!r} @ {self.layer}",
            xlabel="scale", ylabel=self.metric, ax=ax,
        )

    def plotly(self):
        from nndbg.viz.plotly_backend import line

        return line(
            self.scales, {self.metric: self.values}, title=f"Steering {self.name!r} @ {self.layer}",
            xlabel="scale", ylabel=self.metric,
        )
