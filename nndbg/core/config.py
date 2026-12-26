"""InspectorConfig — defaults shared by every analysis plane."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class InspectorConfig:
    """Settings an :class:`~nndbg.Inspector` passes to all of its planes.

    Args:
        batch_size: examples per forward pass. Lower it if you run out of
            memory; results do not depend on it.
        max_length: truncate tokenized *text* inputs to this many tokens.
            Inputs you tokenized yourself are never truncated.
        add_special_tokens: passed to the tokenizer for text inputs.
    """

    batch_size: int = 16
    max_length: int | None = None
    add_special_tokens: bool = True

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}")
