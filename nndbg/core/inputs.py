"""Input handling: text, token ids, feature tensors or tokenizer output.

Every plane accepts the same inputs and gets batching, padding and masking
from here.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

_INT_TYPES = (torch.long, torch.int, torch.short)


@dataclass
class ModelInput:
    """One batch, ready to run.

    ``key`` is the keyword ``value`` is passed under, or ``None`` to pass it
    positionally (plain ``nn.Module`` models).
    """

    value: torch.Tensor
    mask: torch.Tensor | None = None
    key: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_tokens(self) -> bool:
        return self.value.dtype in _INT_TYPES

    @property
    def lengths(self) -> torch.Tensor | None:
        """Real (unpadded) length of each sequence, or None if unpadded."""
        return None if self.mask is None else self.mask.sum(dim=-1).long()

    def to(self, device: torch.device) -> ModelInput:
        return ModelInput(
            self.value.to(device),
            None if self.mask is None else self.mask.to(device),
            self.key,
            {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in self.extra.items()},
        )

    def repeat(self, n: int) -> ModelInput:
        """Tile a batch of one ``n`` times."""

        def tile(t):
            return t.expand(n, *t.shape[1:]) if isinstance(t, torch.Tensor) and t.shape[0] == 1 else t

        return ModelInput(
            tile(self.value), tile(self.mask), self.key, {k: tile(v) for k, v in self.extra.items()}
        )

    def run(self, model, **kwargs):
        call = {**self.extra, **kwargs}
        if self.mask is not None:
            call["attention_mask"] = self.mask
        if self.key is None:
            return model(self.value, **call)
        return model(**{self.key: self.value}, **call)


def prepare(item, *, tokenizer=None, device=None, max_length=None, add_special_tokens=True) -> ModelInput:
    """Turn any supported input into a :class:`ModelInput`.

    Accepts a string, a list of strings, a tensor (token ids or features) or
    a mapping such as a tokenizer's output.
    """
    if isinstance(item, ModelInput):
        prepared = item
    elif isinstance(item, str) or (isinstance(item, (list, tuple)) and item and isinstance(item[0], str)):
        if tokenizer is None:
            raise ValueError("Text inputs need a tokenizer: Inspector(model, tokenizer).")
        texts = [item] if isinstance(item, str) else list(item)
        rows = [
            torch.tensor(
                tokenizer(
                    text,
                    truncation=max_length is not None,
                    max_length=max_length,
                    add_special_tokens=add_special_tokens,
                )["input_ids"],
                dtype=torch.long,
            )
            for text in texts
        ]
        if any(len(row) == 0 for row in rows):
            raise ValueError("A text input produced no tokens.")
        prepared = _pad([ModelInput(row.unsqueeze(0)) for row in rows], tokenizer, can_mask=True)
    elif isinstance(item, torch.Tensor):
        is_ids = item.dtype in _INT_TYPES
        prepared = ModelInput(item.unsqueeze(0) if item.dim() == 1 else item)
        if is_ids:
            prepared.value = prepared.value.long()
    elif isinstance(item, Mapping):
        fields = dict(item)
        mask = fields.pop("attention_mask", None)
        key = "input_ids" if "input_ids" in fields else next(
            (k for k, v in fields.items() if isinstance(v, torch.Tensor)), None
        )
        if key is None:
            raise ValueError(
                f"No tensor found in the input mapping (keys: {list(item)}). "
                f"Tokenize with return_tensors='pt'."
            )
        prepared = ModelInput(fields.pop(key), mask, key, fields)
    else:
        raise TypeError(
            f"Unsupported input type {type(item).__name__}. Pass text, a tensor, or a tokenizer's output."
        )
    return prepared if device is None else prepared.to(torch.device(device))


def strip_label(item):
    """Drop the label of an ``(input, label)`` pair; other inputs pass through."""
    return item[0] if isinstance(item, tuple) and len(item) == 2 else item


def batches(
    items: Iterable, *, batch_size: int, tokenizer=None, can_mask: bool = False, **prepare_kwargs
) -> Iterator[tuple[list[int], ModelInput]]:
    """Yield ``(original_indices, batch)``.

    Items are grouped by length to limit padding. Sequences are padded on the
    right, so position ids stay correct, and only when the model takes an
    attention mask; otherwise only equal-shaped items share a batch.
    """
    prepared = [prepare(strip_label(item), tokenizer=tokenizer, **prepare_kwargs) for item in items]
    order = sorted(range(len(prepared)), key=lambda i: tuple(prepared[i].value.shape[1:]))

    group: list[int] = []
    for i in order:
        if group and (len(group) >= batch_size or not _fits(prepared[group[0]], prepared[i], can_mask)):
            yield group, _pad([prepared[j] for j in group], tokenizer, can_mask)
            group = []
        group.append(i)
    if group:
        yield group, _pad([prepared[j] for j in group], tokenizer, can_mask)


def _fits(a: ModelInput, b: ModelInput, can_mask: bool) -> bool:
    if a.value.shape[0] != 1 or b.value.shape[0] != 1 or a.extra or b.extra or a.key != b.key:
        return False
    if a.value.dtype != b.value.dtype:
        return False
    if a.value.shape == b.value.shape:
        return (a.mask is None) == (b.mask is None)
    return can_mask and a.is_tokens and a.value.dim() == b.value.dim() == 2


def _pad(group: list[ModelInput], tokenizer, can_mask: bool) -> ModelInput:
    first = group[0]
    if len(group) == 1:
        return first
    if all(g.value.shape == first.value.shape for g in group):
        mask = None if first.mask is None else torch.cat([g.mask for g in group])
        return ModelInput(torch.cat([g.value for g in group]), mask, first.key)
    if not can_mask:
        raise ValueError("Inputs of different lengths need a model that accepts attention_mask.")

    pad_id = getattr(tokenizer, "pad_token_id", None)
    pad_id = pad_id if pad_id is not None else 0  # masked out, so the value is irrelevant
    longest = max(g.value.shape[1] for g in group)
    value = first.value.new_full((len(group), longest), pad_id)
    mask = value.new_zeros(value.shape)
    for row, g in enumerate(group):
        n = g.value.shape[1]
        value[row, :n] = g.value[0]
        mask[row, :n] = 1 if g.mask is None else g.mask[0]
    return ModelInput(value, mask, first.key or "input_ids")
