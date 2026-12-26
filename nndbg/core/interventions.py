"""Interventions — composable edits to a model's activations.

::

    with inspector.intervene({"transformer.h.5": Zero(positions=[-1])}):
        logits = inspector.logits("The capital of France is")

Subclass :class:`Intervention` and implement ``edit`` to write your own, or
pass any ``tensor -> tensor`` function.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

Index = Sequence[int] | slice | None


class Intervention:
    """Base class. Selects a slice of an activation and replaces it with
    ``edit(slice)``.

    Args:
        positions: token positions to edit (negative counts from the end of
            the tensor); all by default. While generating with a KV cache each
            step sees only the new token, so ``[-1]`` edits every step.
        dims: hidden dimensions (neurons, or one head's slice); all by default.
        where: ``"output"`` of the module, or its first positional ``"input"``.
    """

    def __init__(self, *, positions: Index = None, dims: Index = None, where: str = "output") -> None:
        if where not in ("output", "input"):
            raise ValueError(f"where must be 'output' or 'input', got {where!r}")
        self.positions = positions
        self.dims = dims
        self.where = where

    def edit(self, x: torch.Tensor) -> torch.Tensor:
        """Return the replacement for ``x``. Must not modify ``x`` in place."""
        raise NotImplementedError

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.positions is None and self.dims is None:
            return self.edit(x).to(dtype=x.dtype)
        if x.dim() > 3 or (self.positions is not None and x.dim() < 3):
            raise ValueError(
                f"positions= and dims= need a (batch, seq, hidden) activation, got shape {tuple(x.shape)}"
            )
        rows = _index(self.positions, x.shape[1] if x.dim() >= 3 else 1, x.device)
        cols = _index(self.dims, x.shape[-1], x.device)
        out = x.clone()
        if x.dim() >= 3:
            out[:, rows[:, None], cols] = self.edit(x[:, rows[:, None], cols]).to(dtype=x.dtype)
        else:
            out[:, cols] = self.edit(x[:, cols]).to(dtype=x.dtype)
        return out


class Zero(Intervention):
    """Set the activation to zero (zero ablation)."""

    def edit(self, x):
        return torch.zeros_like(x)


class Scale(Intervention):
    """Multiply the activation by ``factor``."""

    def __init__(self, factor: float, **kwargs) -> None:
        super().__init__(**kwargs)
        self.factor = factor

    def edit(self, x):
        return x * self.factor


class Replace(Intervention):
    """Overwrite the activation with ``value`` (broadcast to fit): a patch
    from another run, or a dataset mean."""

    def __init__(self, value: torch.Tensor, **kwargs) -> None:
        super().__init__(**kwargs)
        self.value = value

    def edit(self, x):
        return self.value.to(x).expand_as(x)


class Add(Intervention):
    """Add ``scale * vector`` (activation steering)."""

    def __init__(self, vector: torch.Tensor, scale: float = 1.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.vector = vector
        self.scale = scale

    def edit(self, x):
        return x + self.scale * self.vector.to(x)


class Project(Intervention):
    """Apply ``x -> matrix @ (x - center) + center`` (concept erasure)."""

    def __init__(self, matrix: torch.Tensor, center: torch.Tensor | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.matrix = matrix
        self.center = center

    def edit(self, x):
        center = 0 if self.center is None else self.center.to(x)
        return (x - center) @ self.matrix.to(x).T + center


def _index(index: Index, size: int, device) -> torch.Tensor:
    if index is None:
        return torch.arange(size, device=device)
    if isinstance(index, slice):
        return torch.arange(size, device=device)[index]
    out = torch.as_tensor(list(index), dtype=torch.long, device=device)
    if out.numel() and (out.max() >= size or out.min() < -size):
        raise IndexError(f"Index {list(index)} is out of range for size {size}")
    return out % size
