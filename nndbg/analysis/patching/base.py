"""PatchingAnalyzer — what causally produces a behaviour?

``causal_trace`` (Meng et al. 2022, ROME): swap one run's activation into
another at each (layer, position) and measure how much of the behaviour moves.

``heads``: the same experiment for every attention head (Wang et al. 2022).

``attribution_patching`` (Nanda 2023; Syed et al. 2023): a gradient
approximation of either one, in two forward passes and one backward pass.

``mean_ablation``: replace a run's activation at each (layer, position) with
the dataset mean and measure the drop, which finds positions whose deviation
from the average is load-bearing.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from nndbg.analysis.patching.results import PatchingResult
from nndbg.core.gradients import Tap
from nndbg.core.inputs import ModelInput
from nndbg.core.metrics import Metric, MetricContext, resolve_metric
from nndbg.core.runtime import eval_mode, extract_logits, last_logits

if TYPE_CHECKING:
    from nndbg.inspector import Inspector


class PatchingAnalyzer:
    """Example::

        clean = "The Eiffel Tower is in the city of"
        corrupted = "The Space Needle is in the city of"

        inspector.patching.causal_trace(clean, corrupted, target=" Paris").plot()
        inspector.patching.heads(
            clean, corrupted, target=" Paris", foil=" Seattle", metric="logit_diff"
        ).plot()

    All methods take text or token ids, ``target``/``foil`` as token text or
    ids, and ``metric`` as a registered name (``"logit"``, ``"prob"``,
    ``"logprob"``, ``"logit_diff"``, ``"neg_kl"``) or a function
    ``(logits, context) -> (batch,)``.
    """

    def __init__(self, inspector: Inspector) -> None:
        self._inspector = inspector

    # ------------------------------------------------------------------
    def causal_trace(
        self,
        clean,
        corrupted,
        *,
        target: int | str | None = None,
        foil: int | str | None = None,
        metric: str | Metric = "logit",
        layers: list[str] | None = None,
        positions: list[int] | None = None,
        direction: str = "denoise",
        batch_size: int | None = None,
    ) -> PatchingResult:
        """Patch each (layer, position) and measure the effect on ``metric``.

        Args:
            clean: the input that produces the desired behaviour.
            corrupted: an input with the same number of tokens that does not
                (e.g. a key entity swapped out).
            target: token to track. Defaults to the clean run's prediction.
            foil: the competing token, for ``metric="logit_diff"``.
            layers: layer names to scan. Defaults to every block.
            positions: token positions to scan. Defaults to every position.
            direction: ``"denoise"`` puts clean activations into the corrupted
                run and reports the fraction of the gap recovered (what is
                *sufficient*). ``"noise"`` puts corrupted activations into the
                clean run and reports the fraction lost (what is *necessary*).
            batch_size: patched runs per forward pass (default: the config's).
        """
        run = _Pair(self._inspector, clean, corrupted, target, foil, metric, direction)
        layer_names = list(layers or self._inspector.default_layers())
        source, base = run.capture(layer_names)
        layer_names = [n for n in layer_names if n in source] if layers is None else layer_names
        columns = _positions(positions, run.base.value.shape[1])

        rows = [
            run.score(name, "output", len(columns), batch_size, _patch_positions(source[name], columns))
            for name in layer_names
        ]
        return run.result(torch.stack(rows), layer_names, columns, "causal_trace")

    def heads(
        self,
        clean,
        corrupted,
        *,
        target: int | str | None = None,
        foil: int | str | None = None,
        metric: str | Metric = "logit",
        layers: list[int] | None = None,
        positions: list[int] | None = None,
        direction: str = "denoise",
        batch_size: int | None = None,
    ) -> PatchingResult:
        """Patch each attention head's output; the result is (layer × head).

        Args:
            layers: block *indices* to scan. Defaults to all.
            positions: patch heads only at these positions (default: all).

        The other arguments are those of :meth:`causal_trace`.
        """
        run = _Pair(self._inspector, clean, corrupted, target, foil, metric, direction)
        names, n_heads = self._head_layers(layers)
        source, _ = run.capture(names, where="input")
        where = _positions(positions, run.base.value.shape[1])
        rows = [
            run.score(name, "input", n_heads, batch_size, _patch_heads(source[name], n_heads, where))
            for name in names
        ]
        return run.result(torch.stack(rows), names, list(range(n_heads)), "heads")

    def attribution_patching(
        self,
        clean,
        corrupted,
        *,
        by: str = "position",
        target: int | str | None = None,
        foil: int | str | None = None,
        metric: str | Metric = "logit",
        layers: list | None = None,
        direction: str = "denoise",
    ) -> PatchingResult:
        """Estimate :meth:`causal_trace` (``by="position"``) or :meth:`heads`
        (``by="head"``) from a single gradient.

        Use it to scan a large model, then confirm the cells that stand out
        with the exact method: it is a linear approximation, and is least
        reliable for early layers and for large activation differences.
        """
        if by not in ("position", "head"):
            raise ValueError(f"by must be 'position' or 'head', got {by!r}")
        run = _Pair(self._inspector, clean, corrupted, target, foil, metric, direction)
        if by == "head":
            names, n_heads = self._head_layers(layers)
            where = "input"
        else:
            names, where = list(layers or self._inspector.default_layers()), "output"
        source, _ = run.capture(names, where=where)
        names = [n for n in names if n in source]

        taps = {name: Tap(where) for name in names}
        with torch.enable_grad(), self._inspector.intervene(taps):
            value = run.measure(run.base).sum()
            grads = torch.autograd.grad(value, [taps[n].value for n in names], allow_unused=True)

        rows = []
        for name, grad in zip(names, grads):
            base = taps[name].value.detach()
            effect = torch.zeros_like(base) if grad is None else grad * (source[name] - base)
            effect = effect[0].double()
            if by == "head":
                rows.append(effect.unflatten(-1, (n_heads, -1)).sum(dim=(0, 2)))
            else:
                rows.append(effect.flatten(1).sum(-1) if effect.dim() > 1 else effect)
        matrix = run.normalize(torch.stack([r.cpu() for r in rows]) + run.base_value)
        columns = list(range(matrix.shape[1]))
        return run.result(matrix, names, columns, "attribution_patching", by=by)

    def mean_ablation(
        self,
        clean,
        dataset: Sequence,
        *,
        target: int | str | None = None,
        foil: int | str | None = None,
        metric: str | Metric = "logit",
        layers: list[str] | None = None,
        positions: list[int] | None = None,
        batch_size: int | None = None,
    ) -> PatchingResult:
        """Ablate each (layer, position) to the dataset mean activation.

        The score is ``clean - ablated``: positive values mark positions whose
        deviation from the average supports the prediction.

        Args:
            clean: the reference input whose activations are ablated.
            dataset: inputs used to compute the mean at each position.
                Positions beyond the longest dataset input use the mean over
                all positions.
        """
        inspector = self._inspector
        run = _Pair(inspector, clean, clean, target, foil, metric, "noise")
        layer_names = list(layers or inspector.default_layers())
        source, _ = run.capture(layer_names)
        layer_names = [n for n in layer_names if n in source] if layers is None else layer_names
        columns = _positions(positions, run.base.value.shape[1])
        means = _mean_activations(inspector, dataset, {n: source[n] for n in layer_names})

        rows = [
            run.score(name, "output", len(columns), batch_size, _patch_positions(means[name], columns), raw=True)
            for name in layer_names
        ]
        return run.result(run.clean_value - torch.stack(rows), layer_names, columns, "mean_ablation")

    # ------------------------------------------------------------------
    def _head_layers(self, layers: list[int] | None) -> tuple[list[str], int]:
        arch = self._inspector.architecture
        if arch.n_heads is None:
            raise RuntimeError("NNDbg could not find the number of attention heads; set Architecture.n_heads.")
        indices = range(arch.n_layers) if layers is None else layers
        return [arch.head_out_name(i) for i in indices], arch.n_heads


class _Pair:
    """A clean and a corrupted run, and the metric that separates them."""

    def __init__(self, inspector, clean, corrupted, target, foil, metric, direction) -> None:
        if direction not in ("denoise", "noise"):
            raise ValueError(f"direction must be 'denoise' or 'noise', got {direction!r}")
        self.inspector = inspector
        self.direction = direction
        self.metric_name, self.metric = resolve_metric(metric)

        clean, corrupted = inspector.prepare(clean), inspector.prepare(corrupted)
        if clean.value.shape != corrupted.value.shape:
            raise ValueError(
                f"clean and corrupted must have the same shape for patching, got "
                f"{tuple(clean.value.shape)} and {tuple(corrupted.value.shape)}. For text, choose a "
                f"corruption with the same number of tokens."
                + "".join(
                    f"\n  {labels}" for x in (clean, corrupted)
                    if (labels := inspector.token_labels(x.value[0]))
                )
            )
        if clean.value.shape[0] != 1:
            raise ValueError(f"Patching takes one example at a time, got a batch of {clean.value.shape[0]}.")
        # Patches move activations from `source` into the `base` run.
        self.source, self.base = (clean, corrupted) if direction == "denoise" else (corrupted, clean)

        with torch.no_grad():
            clean_logits = self._logits(clean)
            self.context = MetricContext(
                target=int(clean_logits[0].argmax()) if target is None else inspector.token_id(target),
                foil=None if foil is None else inspector.token_id(foil),
                reference=clean_logits[0],
            )
            self.clean_value = float(self.metric(clean_logits, self.context)[0])
            same = corrupted is clean
            self.corrupted_value = self.clean_value if same else float(self.measure(corrupted)[0])
        self.base_value = self.corrupted_value if direction == "denoise" else self.clean_value

    def _logits(self, batch: ModelInput) -> torch.Tensor:
        with eval_mode(self.inspector.model):
            return last_logits(extract_logits(batch.run(self.inspector.model)), batch.lengths)

    def measure(self, batch: ModelInput) -> torch.Tensor:
        return self.metric(self._logits(batch), self.context)

    @torch.no_grad()
    def capture(self, layers: list[str], where: str = "output"):
        hooks, caches = self.inspector._hooks, []
        for run in (self.source, self.base):
            with hooks.capture(layers, capture_input=where == "input") as cache:
                self._logits(run)
            suffix = "::input" if where == "input" else ""
            caches.append({n: cache[n + suffix] for n in layers if n + suffix in cache})
        return caches

    @torch.no_grad()
    def score(self, layer, where, n_columns, batch_size, make_edit, raw=False) -> torch.Tensor:
        """Metric with column ``i`` of ``layer`` patched, for every column."""
        size = batch_size or self.inspector.config.batch_size
        values = []
        for start in range(0, n_columns, size):
            chunk = torch.arange(start, min(start + size, n_columns))
            edit = make_edit(chunk)
            edit.where = where
            with self.inspector.intervene({layer: edit}):
                values.append(self.measure(self.base.repeat(len(chunk))).cpu().double())
        scores = torch.cat(values)
        return scores if raw else self.normalize(scores)

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        gap = self.clean_value - self.corrupted_value
        if abs(gap) < 1e-8:
            warnings.warn(
                f"The clean and corrupted runs give the same {self.metric_name!r}, so there is no effect "
                f"to trace; scores are all zero.",
                stacklevel=4,
            )
            return torch.zeros_like(values)
        change = values - self.corrupted_value if self.direction == "denoise" else self.clean_value - values
        return change / gap

    def result(self, matrix, layers, columns, method, by="position") -> PatchingResult:
        return PatchingResult(
            matrix=matrix.float(),
            layers=list(layers),
            positions=list(columns),
            tokens=self.inspector.token_labels(self.base.value[0]),
            target=self.context.target,
            method=method,
            metric=self.metric_name,
            foil=self.context.foil,
            direction=self.direction,
            columns="head" if method == "heads" or by == "head" else "position",
            clean_value=self.clean_value,
            corrupted_value=self.corrupted_value,
        )


def _positions(positions: list[int] | None, size: int) -> list[int]:
    if positions is None:
        return list(range(size))
    if any(not -size <= p < size for p in positions):
        raise IndexError(f"positions {positions} are out of range for an input of length {size}")
    return [p % size for p in positions]


def _patch_positions(source: torch.Tensor, columns: list[int]):
    """Edit factory: row ``i`` of the batch gets ``source`` at one position."""

    def make(chunk: torch.Tensor):
        position = torch.tensor(columns)[chunk]

        def edit(x: torch.Tensor) -> torch.Tensor:
            out = x.clone()
            at = position.to(x.device)
            out[torch.arange(len(at), device=x.device), at] = source.to(x)[0, at]
            return out

        return edit

    return make


def _patch_heads(source: torch.Tensor, n_heads: int, positions: list[int]):
    """Edit factory: row ``i`` of the batch gets one head's output from ``source``."""

    def make(chunk: torch.Tensor):
        def edit(x: torch.Tensor) -> torch.Tensor:
            out = x.clone().unflatten(-1, (n_heads, -1))
            src = source.to(x).unflatten(-1, (n_heads, -1))
            for row, head in enumerate(chunk.tolist()):
                out[row, positions, head] = src[0, positions, head]
            return out.flatten(-2)

        return edit

    return make


@torch.no_grad()
def _mean_activations(inspector, dataset, like: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Per-position dataset means, shaped like the activations in ``like``."""
    layers = list(like)
    totals = {n: torch.zeros_like(a[0], dtype=torch.float32) for n, a in like.items()}
    counts = {n: torch.zeros(a.shape[1], device=a.device) for n, a in like.items()}
    overall = {n: torch.zeros_like(a[0, 0], dtype=torch.float32) for n, a in like.items()}
    seen = 0
    for item in dataset:
        item = item[0] if isinstance(item, tuple) else item
        batch = inspector.prepare(item)
        with inspector._hooks.capture(layers) as cache:
            inspector.forward(batch)
        seen += 1
        for name in layers:
            act = cache[name].float().mean(dim=0)  # (seq, ...)
            n = min(len(act), len(totals[name]))
            totals[name][:n] += act[:n]
            counts[name][:n] += 1
            overall[name] += act.mean(dim=0)
    if seen == 0:
        raise ValueError("mean_ablation needs at least one dataset input to compute means from.")

    means = {}
    for name in layers:
        count = counts[name]
        mean = totals[name] / count.clamp_min(1).view(-1, *[1] * (totals[name].dim() - 1))
        mean[count == 0] = overall[name] / seen
        means[name] = mean.unsqueeze(0).to(like[name].dtype)
    return means
