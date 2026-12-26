"""fit — the training loop shared by every ActivationModel."""
from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import torch

from nndbg.training.data import ActivationStream
from nndbg.training.model import ActivationModel

if TYPE_CHECKING:
    from nndbg.inspector import Inspector

M = TypeVar("M", bound=ActivationModel)


@dataclass
class TrainConfig:
    """Options of every training call (pass them as keyword arguments).

    Args:
        steps: optimizer steps. The dataset is repeated as often as needed.
        epochs: passes over the dataset, instead of ``steps``.
        batch_size: activations (tokens) per step. The *model's* batch size is
            ``InspectorConfig.batch_size``.
        lr: peak learning rate, reached after ``warmup`` and lowered to zero
            over the last ``decay`` (both fractions of training).
        grad_clip: maximum gradient norm; ``None`` to disable.
        buffer_size: activations kept in memory for shuffling. Lower it if you
            run out of memory (65,536 of GPT-2's take about 200 MB).
        context_size: split long texts into pieces of this many tokens.
        skip_first: leave out this many tokens at the start of each piece.
        text_column: column to read from HuggingFace dataset rows.
        seed: makes initialization and shuffling repeatable.
        log_every: steps between entries in ``model.history``
            (default: about 100 entries in total).
        checkpoint: file to save the model to while training and at the end.
        checkpoint_every: steps between checkpoints (default: 10 in total).
        callback: ``fn(step, model, metrics)`` called at every log entry.
            Return ``False`` to stop training early.
        progress: show a progress bar. Default: only in a terminal or notebook.
    """

    steps: int | None = None
    epochs: int | None = None
    batch_size: int = 1024
    lr: float = 1e-3
    warmup: float = 0.05
    decay: float = 0.2
    grad_clip: float | None = 1.0
    buffer_size: int = 65536
    context_size: int = 128
    skip_first: int = 1
    text_column: str = "text"
    seed: int = 0
    log_every: int | None = None
    checkpoint: str | Path | None = None
    checkpoint_every: int | None = None
    callback: Callable[[int, ActivationModel, dict], object] | None = None
    progress: bool | None = None

    def __post_init__(self) -> None:
        if self.steps is not None and self.epochs is not None:
            raise ValueError("Set steps or epochs, not both.")
        for name in ("steps", "epochs", "batch_size", "context_size"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")

    def lr_at(self, step: int, steps: int) -> float:
        """Learning-rate multiplier at a step."""
        warmup, decay = self.warmup * steps, self.decay * steps
        up = (step + 1) / warmup if warmup > 0 else 1.0
        down = (steps - step) / decay if decay > 0 else 1.0
        return min(1.0, up, down)


DEFAULT_STEPS = 2000


def fit(
    inspector: Inspector,
    model: M | Callable[[int, int], M],
    dataset,
    *,
    layer: str,
    target_layer: str | None = None,
    pooling="tokens",
    config: TrainConfig | None = None,
    **options,
) -> M:
    """Train ``model`` on the activations of ``layer``. See ``Inspector.fit``."""
    if config is not None and options:
        raise ValueError(f"Pass options in config or as keywords, not both (got {sorted(options)}).")
    config = config or TrainConfig(**options)
    stream = ActivationStream(
        inspector, dataset, read=layer, write=target_layer, pooling=pooling,
        batch_size=config.batch_size, buffer_size=config.buffer_size, context_size=config.context_size,
        skip_first=config.skip_first, text_column=config.text_column, seed=config.seed,
    )
    steps = config.steps or DEFAULT_STEPS
    if config.epochs is not None:
        rows = stream.count()
        steps = config.epochs * max(1, rows // config.batch_size)

    # A private random state, so training does not disturb the user's.
    devices = [inspector.device] if inspector.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(config.seed)
        return _loop(inspector, model, stream, steps, config)


def _loop(inspector, model, stream, steps: int, config: TrainConfig):
    device = inspector.device
    data = iter(stream)
    # Look at a few batches first: enough to measure the data's mean and scale.
    ahead = list(islice(data, 8))
    x0 = torch.cat([x for x, _ in ahead]).to(device)
    y0 = torch.cat([y for _, y in ahead]).to(device)
    if not isinstance(model, ActivationModel):
        model = model(x0.shape[-1], y0.shape[-1])
        if not isinstance(model, ActivationModel):
            raise TypeError(f"Expected an ActivationModel, got {type(model).__name__}.")
    model.to(device)
    model.read, model.write, model.pooling = stream.read, stream.write, stream.pooling
    model.skip_first = stream.skip_first
    if not model.history:  # a model that was trained before keeps its calibration
        with torch.no_grad():
            model.setup(x0, y0)
    del x0, y0

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=config.lr)
    log_every = config.log_every or max(1, steps // 100)
    checkpoint_every = config.checkpoint_every or max(1, steps // 10)
    offset = model.history[-1]["step"] if model.history else 0

    def batches():
        yield from ahead
        ahead.clear()
        yield from data

    model.train()
    done = 0
    with _Progress(config.progress, steps, type(model).__name__) as progress:
        for step, (x, y) in enumerate(islice(batches(), steps)):
            same = y is x
            x = x.to(device)
            y = x if same else y.to(device)
            model.progress = step / steps
            for group in optimizer.param_groups:
                group["lr"] = config.lr * config.lr_at(step, steps)

            loss, metrics = model.training_loss(x, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Training diverged at step {step + 1} (loss is {loss.item()}). Try a lower lr.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            model.after_backward()
            if config.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(params, config.grad_clip)
            optimizer.step()
            model.after_step()
            done = step + 1

            if done == 1 or done % log_every == 0 or done == steps:
                row = {"step": offset + done, "loss": float(loss.detach())}
                row.update({k: float(v) for k, v in metrics.items()})
                model.history.append(row)
                progress.update(done, row)
                if config.callback is not None and config.callback(done, model, row) is False:
                    break
            if config.checkpoint is not None and done % checkpoint_every == 0:
                model.save(config.checkpoint)

    if stream.one_shot and done < steps:
        warnings.warn(
            f"The dataset ran out after {done} of {steps} steps, so the learning rate never finished "
            f"decaying. Pass a list, or set steps={done}.",
            stacklevel=4,
        )
    model.progress = 1.0
    model.rows_seen = stream.complete
    model.eval()
    if config.checkpoint is not None:
        model.save(config.checkpoint)
    return model


class _Progress:
    """A progress bar with the latest metrics, or nothing."""

    def __init__(self, enabled: bool | None, steps: int, name: str) -> None:
        from nndbg.utils.console import console

        enabled = (console.is_terminal or console.is_jupyter) if enabled is None else enabled
        self.bar = None
        if enabled:
            from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

            self.bar = Progress(
                TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeRemainingColumn(),
                TextColumn("{task.fields[metrics]}"), console=console,
            )
            self.task = self.bar.add_task(f"Training {name}", total=steps, metrics="")

    def __enter__(self):
        if self.bar:
            self.bar.start()
        return self

    def __exit__(self, *exc):
        if self.bar:
            self.bar.stop()

    def update(self, step: int, row: dict) -> None:
        if self.bar:
            text = "  ".join(f"{k} {v:.3g}" for k, v in row.items() if k != "step")
            self.bar.update(self.task, completed=step, metrics=text)
