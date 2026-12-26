"""SteeringAnalyzer — can I push the model towards, or away from, a behaviour?

Builds a direction from contrasting examples and adds it to the residual
stream: contrastive activation addition (Rimsky et al. 2023), also the basis
of Anthropic's persona vectors (Chen et al. 2025).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import torch

from nndbg.analysis.steering.results import SteeringResult, SteeringVector
from nndbg.core.collect import Pooling
from nndbg.core.metrics import Metric, MetricContext, resolve_metric
from nndbg.core.runtime import last_logits

if TYPE_CHECKING:
    from nndbg.inspector import Inspector


class SteeringAnalyzer:
    """Example::

        vector = inspector.steering.fit(
            positive=["I love this film", ...],
            negative=["I hate this film", ...],
            layer="transformer.h.6",
            name="positivity",
        )
        inspector.steering.generate("The movie was", vector, scale=0.1, relative=True)
        inspector.steering.sweep("The movie was", vector, target=" great", foil=" terrible").plot()

    To combine vectors with other edits, use ``inspector.intervene({vector.layer: vector.edit(2.0)})``.
    """

    def __init__(self, inspector: Inspector) -> None:
        self._inspector = inspector

    def fit(
        self,
        positive: Sequence,
        negative: Sequence,
        *,
        layer: str,
        name: str = "steering",
        method: str | Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = "mean_diff",
        pooling: Pooling = "last",
    ) -> SteeringVector:
        """Find the direction that separates two sets of examples.

        Args:
            positive: inputs showing the behaviour.
            negative: inputs showing its opposite.
            method: ``"mean_diff"`` (difference of class means), ``"pca"``
                (main axis of the paired differences; needs lists of equal
                length, item ``i`` paired with item ``i``), or a function
                ``(pos_acts, neg_acts) -> vector``.
            pooling: which token(s) represent each example.
        """
        if not len(positive) or not len(negative):
            raise ValueError("Steering needs at least one positive and one negative example.")
        pos = self._inspector.collect(positive, [layer], pooling=pooling)[layer].float()
        neg = self._inspector.collect(negative, [layer], pooling=pooling)[layer].float()
        mean_diff = pos.mean(0) - neg.mean(0)

        if callable(method):
            vector, method_name = method(pos, neg), getattr(method, "__name__", "custom")
        elif method == "mean_diff":
            vector, method_name = mean_diff, method
        elif method == "pca":
            if len(pos) != len(neg):
                raise ValueError(f"method='pca' needs paired examples, got {len(pos)} and {len(neg)}.")
            # Uncentered: the shared shift between the pairs is the signal.
            axis = torch.linalg.svd(pos - neg, full_matrices=False).Vh[0]
            vector, method_name = axis * (axis @ mean_diff), method
        else:
            raise ValueError(f"method must be 'mean_diff', 'pca' or a function, got {method!r}")
        if vector.norm() < 1e-8:
            raise ValueError("The two sets have the same mean activation, so there is no direction to steer in.")

        gaps = (pos @ vector)[:, None] - (neg @ vector)[None, :]
        return SteeringVector(
            name=name,
            layer=layer,
            vector=vector,
            method=method_name,
            activation_norm=float(torch.cat([pos, neg]).norm(dim=-1).median()),
            separation=float((gaps > 0).float().mean() + 0.5 * (gaps == 0).float().mean()),
        )

    def generate(
        self,
        prompt,
        vector: SteeringVector | Sequence[SteeringVector],
        *,
        scale: float = 1.0,
        relative: bool = False,
        max_new_tokens: int = 40,
        **generate_kwargs,
    ) -> str:
        """Generate from ``prompt`` with the vector(s) added at every token.
        To steer with a trained feature, pass ``sae.steering_vector(42)``.

        Greedy by default; extra keyword arguments go to ``model.generate``.
        ``scale=0`` gives the unsteered completion.
        """
        with self._inspector.intervene(_edits(vector, scale, relative)):
            return self._inspector.generate(prompt, max_new_tokens=max_new_tokens, **generate_kwargs)

    @torch.no_grad()
    def sweep(
        self,
        prompt,
        vector: SteeringVector,
        *,
        target: int | str | None = None,
        foil: int | str | None = None,
        metric: str | Metric | None = None,
        scales: Sequence[float] = (-1.0, -0.5, 0.0, 0.5, 1.0),
        relative: bool = False,
        max_new_tokens: int = 0,
    ) -> SteeringResult:
        """Measure next-token behaviour at each strength.

        ``metric`` defaults to ``"logit_diff"`` if a foil is given, else
        ``"logprob"`` of the target (by default the unsteered prediction).
        ``max_new_tokens > 0`` also records a completion per strength.
        """
        inspector = self._inspector
        metric_name, fn = resolve_metric(metric or ("logit_diff" if foil is not None else "logprob"))
        batch = inspector.prepare(prompt)

        def run() -> torch.Tensor:
            return last_logits(inspector.logits(batch), batch.lengths)

        plain = run()
        context = MetricContext(
            target=int(plain[0].argmax()) if target is None else inspector.token_id(target),
            foil=None if foil is None else inspector.token_id(foil),
            reference=plain[0],
        )
        values, completions = [], []
        for scale in scales:
            with inspector.intervene(_edits(vector, scale, relative)):
                values.append(float(fn(run(), context)[0]))
            if max_new_tokens:
                completions.append(
                    self.generate(batch, vector, scale=scale, relative=relative, max_new_tokens=max_new_tokens)
                )
        return SteeringResult(
            name=vector.name, layer=vector.layer, scales=list(scales), values=values,
            metric=metric_name, completions=completions or None,
        )


def _edits(vectors, scale: float, relative: bool) -> dict[str, list]:
    vectors = [vectors] if isinstance(vectors, SteeringVector) else vectors
    edits: dict[str, list] = {}
    for vector in vectors:
        edits.setdefault(vector.layer, []).append(vector.edit(scale, relative=relative))
    return edits
