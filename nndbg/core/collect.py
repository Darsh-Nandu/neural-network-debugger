"""Shared activation collection, used by every dataset-level plane."""
from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
import torch.nn as nn

from nndbg.core.hooks import HookManager
from nndbg.core.inputs import batches
from nndbg.core.runtime import eval_mode

#: "last", "mean", "first", "max", "tokens", or ``fn(acts, mask) -> (batch, hidden)``
Pooling = str | Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@torch.no_grad()
def collect_activations(
    model: nn.Module,
    hooks: HookManager,
    inputs: Iterable,
    layers: list[str],
    *,
    pooling: Pooling = "last",
    device: torch.device | None = None,
    batch_size: int = 1,
    tokenizer=None,
    skip_silent: bool = False,
    **prepare_kwargs,
) -> dict[str, torch.Tensor]:
    """Run ``model`` over ``inputs`` and return ``{layer: (n_inputs, hidden)}``
    on the CPU, in input order.

    Args:
        inputs: any mix of text, tensors and tokenizer outputs, one example
            each; ``(input, label)`` pairs are accepted and the label ignored.
        pooling: how to collapse the sequence dimension: ``"last"``,
            ``"mean"``, ``"first"`` or ``"max"`` over real (unpadded) tokens, or
            a function ``(acts, mask) -> (batch, hidden)``. ``"tokens"`` keeps
            every token as its own row.
        batch_size: examples per forward pass.
        skip_silent: leave out layers that produced no tensor instead of
            raising.
    """
    collected: dict[str, dict[int, torch.Tensor]] = {name: {} for name in layers}
    can_mask = hasattr(model, "config")

    with eval_mode(model):
        for indices, batch in batches(
            inputs, batch_size=batch_size, tokenizer=tokenizer, can_mask=can_mask, **prepare_kwargs
        ):
            if device is not None:
                batch = batch.to(device)
            with hooks.capture(layers) as cache:
                batch.run(model)
            for name in layers:
                if name not in cache:
                    continue
                rows = _pool(cache[name], pooling, batch.mask)
                for i, row in zip(indices, rows):
                    collected[name][i] = row.cpu()

    out = {}
    for name, rows in collected.items():
        if rows:
            ordered = [rows[i] for i in sorted(rows)]
            out[name] = torch.cat(ordered) if pooling == "tokens" else torch.stack(ordered)
        elif not skip_silent:
            raise ValueError(
                f"No activation collected at {name!r}: the dataset is empty, or this module is a "
                f"container, is never called, or does not output a tensor. inspector.default_layers() "
                f"lists usable layers."
            )
    return out


def _pool(acts: torch.Tensor, pooling: Pooling, mask: torch.Tensor | None):
    if acts.dim() == 2:  # already (batch, hidden), e.g. an MLP or a pooler output
        return acts.unsqueeze(1) if pooling == "tokens" else acts
    if mask is None or mask.shape != acts.shape[:2]:
        mask = torch.ones(acts.shape[:2], dtype=torch.long, device=acts.device)
    mask = mask.to(acts.device).bool()

    if callable(pooling):
        return pooling(acts, mask)
    if pooling == "tokens":
        return [row[keep] for row, keep in zip(acts, mask)]
    if pooling in ("last", "first"):
        position = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
        if pooling == "last":
            index = position.masked_fill(~mask, -1).amax(dim=1)
        else:
            index = position.masked_fill(~mask, mask.shape[1]).amin(dim=1)
        return acts[torch.arange(len(acts), device=acts.device), index]
    weights = mask.view(*mask.shape, *[1] * (acts.dim() - 2))
    if pooling == "mean":
        return (acts * weights).sum(dim=1) / weights.sum(dim=1)
    if pooling == "max":
        return acts.masked_fill(~weights, float("-inf")).amax(dim=1)
    raise ValueError(
        f"Unknown pooling strategy: {pooling!r}. Use 'last', 'mean', 'first', 'max', 'tokens' or a function."
    )
