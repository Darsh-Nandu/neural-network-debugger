"""Gradients with respect to activations, leaving parameters untouched."""
from __future__ import annotations

import torch


class Tap:
    """Records an activation and keeps it on the autograd graph.

    Use it as an edit in ``inspector.intervene``. If nothing upstream needs
    gradients (a frozen model), the graph starts here. Unlike
    ``loss.backward()``, differentiating with respect to ``tap.value`` never
    writes to the ``.grad`` of the user's parameters.
    """

    def __init__(self, where: str = "output") -> None:
        self.where = where
        self.value: torch.Tensor | None = None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.value = x if x.requires_grad else x.detach().requires_grad_(True)
        return self.value
