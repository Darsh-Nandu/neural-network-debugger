"""Metrics — what a causal experiment measures.

A metric maps last-token logits to one number per example. Refer to one by
name (``metric="logit_diff"``), pass a function, or add your own with
:func:`register_metric`.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass
class MetricContext:
    """What a metric may use besides the logits it scores."""

    target: int
    foil: int | None = None
    reference: torch.Tensor | None = None  # the clean run's (vocab,) logits


Metric = Callable[[torch.Tensor, MetricContext], torch.Tensor]
_METRICS: dict[str, Metric] = {}


def register_metric(name: str, fn: Metric | None = None):
    """Register ``fn(logits, context) -> (batch,)`` under ``name``. ``logits``
    is ``(batch, vocab)``. Works as a decorator."""

    def add(f: Metric) -> Metric:
        _METRICS[name] = f
        return f

    return add if fn is None else add(fn)


def metric_names() -> list[str]:
    return sorted(_METRICS)


def resolve_metric(metric: str | Metric) -> tuple[str, Metric]:
    if callable(metric):
        return getattr(metric, "__name__", "custom"), metric
    try:
        return metric, _METRICS[metric]
    except KeyError:
        raise ValueError(f"Unknown metric {metric!r}. Available: {', '.join(metric_names())}") from None


@register_metric("logit")
def _logit(logits, ctx):
    return logits[:, ctx.target]


@register_metric("prob")
def _prob(logits, ctx):
    return logits.float().softmax(-1)[:, ctx.target]


@register_metric("logprob")
def _logprob(logits, ctx):
    return logits.float().log_softmax(-1)[:, ctx.target]


@register_metric("logit_diff")
def _logit_diff(logits, ctx):
    if ctx.foil is None:
        raise ValueError("metric='logit_diff' compares two answers: pass foil= as well as target=.")
    return logits[:, ctx.target] - logits[:, ctx.foil]


@register_metric("neg_kl")
def _neg_kl(logits, ctx):
    """Minus KL(clean || run): 0 when the output matches the clean run."""
    clean = ctx.reference.float().log_softmax(-1).to(logits.device)
    return -(clean.exp() * (clean - logits.float().log_softmax(-1))).sum(-1)
