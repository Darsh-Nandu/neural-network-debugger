"""ActivationStream — shuffled batches of activations from any amount of text."""
from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from nndbg.core.collect import _pool
from nndbg.core.inputs import batches, prepare, strip_label
from nndbg.core.runtime import eval_mode

if TYPE_CHECKING:
    from nndbg.inspector import Inspector


class _StopForwardError(Exception):
    """Ends a forward pass once every needed activation has been captured."""


class ActivationStream:
    """Runs a dataset through the model and yields shuffled ``(x, y)`` batches.

    Activations are held in a buffer of ``buffer_size`` rows. A dataset that
    fits is run through the model only once; a larger one is streamed, keeping
    half the buffer back at each refill so that neighbouring tokens, which are
    strongly correlated, end up in different batches.

    Args:
        dataset: texts, token ids, tokenizer outputs, ``(input, label)``
            pairs, rows with a ``text_column`` (HuggingFace datasets), or the
            path of a ``.txt`` file with one text per line.
        read: layer the inputs come from; ``"name::input"`` for its input.
        write: layer the targets come from.
        pooling: ``"tokens"`` for one row per token, or any other pooling.
        context_size: long texts are split into pieces of this many tokens.
        skip_first: ignore this many tokens at the start of each piece. The
            first position has an atypical, often huge activation in many models.
    """

    def __init__(
        self,
        inspector: Inspector,
        dataset: Iterable | str | Path,
        *,
        read: str,
        write: str | None = None,
        pooling="tokens",
        batch_size: int = 1024,
        buffer_size: int = 65536,
        context_size: int = 128,
        skip_first: int = 1,
        text_column: str = "text",
        seed: int = 0,
    ) -> None:
        self.inspector = inspector
        self.dataset = _TextFile(dataset) if isinstance(dataset, (str, Path)) else dataset
        self.one_shot = iter(self.dataset) is self.dataset if not isinstance(self.dataset, _TextFile) else False
        self.read = read
        self.write = write or read
        self.pooling = pooling
        self.batch_size = batch_size
        self.buffer_size = max(buffer_size, 2 * batch_size)
        self.context_size = context_size
        self.skip_first = skip_first if pooling == "tokens" else 0
        self.text_column = text_column
        self.generator = torch.Generator().manual_seed(seed)
        self.complete: int | None = None  # rows in one pass, once known
        self._bos = self._find_bos()

    # ------------------------------------------------------------------
    # Sequences
    # ------------------------------------------------------------------
    def _find_bos(self) -> list[int]:
        """Special tokens the tokenizer puts in front of a text."""
        tokenizer = self.inspector.tokenizer
        bos = getattr(tokenizer, "bos_token_id", None)
        if bos is None or not self.inspector.config.add_special_tokens:
            return []
        ids = tokenizer("a")["input_ids"]
        return [bos] if ids and ids[0] == bos else []

    def sequences(self) -> Iterator:
        """One pass over the dataset as model inputs, long texts split up."""
        for item in self.dataset:
            item = strip_label(item)
            if isinstance(item, Mapping) and isinstance(item.get(self.text_column), str):
                item = item[self.text_column]
            elif isinstance(item, Mapping) and not any(isinstance(v, torch.Tensor) for v in item.values()):
                raise ValueError(
                    f"Dataset rows have no text in column {self.text_column!r}; columns are {list(item)}. "
                    f"Set text_column=."
                )
            if isinstance(item, str):
                if self.inspector.tokenizer is None:
                    raise ValueError("Text inputs need a tokenizer: Inspector(model, tokenizer).")
                ids = self.inspector.tokenizer(item, add_special_tokens=False, verbose=False)["input_ids"]
                item = torch.tensor(ids, dtype=torch.long)
                if len(item) == 0:
                    continue
            if isinstance(item, torch.Tensor) and not item.is_floating_point() and self.pooling == "tokens":
                for row in item.unsqueeze(0) if item.dim() == 1 else item:
                    size = self.context_size - len(self._bos)
                    for piece in row.split(size):
                        if self._bos and piece[0] != self._bos[0]:
                            piece = torch.cat([piece.new_tensor(self._bos), piece])
                        if len(piece) > self.skip_first:
                            yield piece
            else:
                yield item

    # ------------------------------------------------------------------
    # Activations
    # ------------------------------------------------------------------
    def activations(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """One pass over the dataset as unshuffled CPU chunks ``(x, y)``."""
        chunk, size = [], self.inspector.config.batch_size * 8
        for sequence in self.sequences():
            chunk.append(sequence)
            if len(chunk) == size:
                yield self._run(chunk)
                chunk = []
        if chunk:
            yield self._run(chunk)

    @torch.no_grad()
    def _run(self, items: list) -> tuple[torch.Tensor, torch.Tensor]:
        inspector = self.inspector
        names = list(dict.fromkeys([self.read, self.write]))
        rows: dict[str, list[torch.Tensor]] = {name: [] for name in names}
        with eval_mode(inspector.model):
            for _, batch in batches(
                [prepare(i, tokenizer=inspector.tokenizer) for i in items],
                batch_size=inspector.config.batch_size,
                tokenizer=inspector.tokenizer,
                can_mask=hasattr(inspector.model, "config"),
            ):
                batch = batch.to(inspector.device)
                with inspector._hooks.capture(names) as cache, self._stop_after(names, cache):
                    batch.run(inspector.model)
                for name in names:
                    if name not in cache:
                        raise ValueError(
                            f"No activation at {name!r}: it is a container, was not called, or is not a tensor."
                        )
                    pooled = _pool(cache[name], self.pooling, batch.mask)
                    if isinstance(pooled, list):
                        # tokenizer padding is on the right, so real tokens start at 0
                        rows[name].extend(row[self.skip_first:].float().cpu() for row in pooled)
                    elif self.pooling == "tokens":  # (batch, 1, features): not a sequence model
                        rows[name].append(pooled.flatten(0, 1).float().cpu())
                    else:
                        rows[name].append(pooled.float().cpu())
        x = torch.cat(rows[self.read])
        return x, x if self.read == self.write else torch.cat(rows[self.write])

    def _stop_after(self, names: list[str], cache):
        """Skip the rest of the network when it cannot matter: for a
        recognized transformer, whose blocks each run exactly once."""
        arch = self.inspector._architecture
        modules = [n.removesuffix("::input") for n in names]
        if arch is None or not all(m.startswith(tuple(f"{b}." for b in arch.blocks)) or m in arch.blocks for m in modules):
            return contextlib.nullcontext()

        @contextlib.contextmanager
        def stopping():
            def hook(module, inputs, output):
                if all(name in cache for name in names):
                    raise _StopForwardError

            handles = [self.inspector._registry[m].register_forward_hook(hook) for m in set(modules)]
            try:
                yield
            except _StopForwardError:
                pass
            finally:
                for handle in handles:
                    handle.remove()

        return stopping()

    # ------------------------------------------------------------------
    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Shuffled batches, repeating the dataset for as long as it can be."""
        pool: list[tuple[torch.Tensor, torch.Tensor]] = []
        held = 0
        first_pass = True
        while True:
            seen = 0
            streamed = False
            for chunk in self.activations():
                pool.append(chunk)
                held += len(chunk[0])
                seen += len(chunk[0])
                if held >= self.buffer_size:
                    streamed = True
                    x, y = self._shuffled(pool)
                    n = (held // 2) // self.batch_size * self.batch_size
                    yield from self._cut(x[:n], None if y is x else y[:n])
                    rest = x[n:]
                    pool, held = [(rest, rest if y is x else y[n:])], held - n
            if seen == 0:
                if first_pass:
                    raise ValueError("The dataset produced no activations to train on.")
                break
            self.complete = seen
            if first_pass and not streamed:
                # Everything is in memory: never run the model again.
                while True:
                    x, y = self._shuffled(pool)
                    yield from self._cut(x, y)
                    pool = [(x, y)]
            first_pass = False
            if self.one_shot:
                break
        if held:
            yield from self._cut(*self._shuffled(pool))

    def _shuffled(self, pool):
        x = torch.cat([a for a, _ in pool])
        same = all(a is b for a, b in pool)
        order = torch.randperm(len(x), generator=self.generator)
        y = None if same else torch.cat([b for _, b in pool])[order]
        x = x[order]
        return x, x if same else y

    def _cut(self, x: torch.Tensor, y: torch.Tensor | None):
        # Drop a final partial batch, unless it is all there is.
        end = len(x) if len(x) < self.batch_size else len(x) // self.batch_size * self.batch_size
        for start in range(0, end, self.batch_size):
            part = x[start : start + self.batch_size]
            yield part, part if y is None or y is x else y[start : start + self.batch_size]

    def count(self) -> int:
        """Rows in one pass, found by tokenizing (the model is not run)."""
        if self.one_shot:
            raise ValueError("epochs= needs a dataset that can be read more than once; use steps= for a generator.")
        total = 0
        for item in self.sequences():
            value = prepare(item, tokenizer=self.inspector.tokenizer).value
            is_sequence = self.pooling == "tokens" and value.dim() >= (3 if value.is_floating_point() else 2)
            total += value.shape[0] * (value.shape[1] - self.skip_first if is_sequence else 1)
        return total


class _TextFile:
    """A text file, one example per non-empty line, re-read on every pass."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"No such text file: {self.path}")

    def __iter__(self):
        with self.path.open(encoding="utf-8") as lines:
            yield from (line.strip() for line in lines if line.strip())
