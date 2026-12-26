"""AttributionAnalyzer — which inputs caused this output?

Implements gradient-based attribution natively (no captum dependency):
saliency (Simonyan et al. 2014), gradient × input, SmoothGrad (Smilkov
et al. 2017), Integrated Gradients (Sundararajan et al. 2017), and
Grad-CAM (Selvaraju et al. 2017) adapted to sequence models.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from nndbg.analysis.attribution.results import AttributionResult
from nndbg.core.gradients import Tap
from nndbg.core.inputs import ModelInput
from nndbg.core.runtime import eval_mode, extract_logits, last_logits

if TYPE_CHECKING:
    from nndbg.inspector import Inspector

TargetFn = Callable[[torch.Tensor], torch.Tensor]


class AttributionAnalyzer:
    """Gradient-based attribution for any differentiable model.

    For token-input models (anything exposing ``get_input_embeddings()``,
    e.g. HuggingFace causal LMs) attribution is computed per input token,
    routed through ``inputs_embeds`` so the embedding lookup stays
    differentiable. For other models, gradients are taken directly with
    respect to the input tensor.

    Every method explains the same thing: ``target`` (a token as id or text, or
    a class index), which defaults to the model's prediction on the *original*
    input, or ``target_fn(logits)``, a function returning a scalar.

    ``saliency`` and ``smoothgrad`` scores are magnitudes (>= 0).
    ``gradient_x_input`` and ``integrated_gradients`` scores are signed:
    negative means the position argued *against* the target. Pass
    ``reduce="norm"`` for magnitudes instead.

    Example::

        result = inspector.attribution.saliency("The capital of France is", target=" Paris")
        result.plot()
        inspector.attribution.integrated_gradients(input_ids).plot()
        inspector.attribution.smoothgrad(input_ids).plot()
        inspector.attribution.gradient_x_input(input_ids).plot()
    """

    def __init__(self, inspector: Inspector) -> None:
        self._inspector = inspector

    # ------------------------------------------------------------------
    def saliency(self, inputs, *, target=None, target_fn: TargetFn | None = None) -> AttributionResult:
        """Vanilla gradient saliency: ``||d(target)/d(input)||`` per position."""
        run = _Run(self._inspector, inputs, target, target_fn)
        return run.result("saliency", _position_scores(run.gradient(run.value), "norm"))

    def gradient_x_input(
        self, inputs, *, target=None, target_fn: TargetFn | None = None, reduce: str = "sum"
    ) -> AttributionResult:
        """Gradient × input: a first-order estimate of how much each position
        contributed to the target, with its sign."""
        run = _Run(self._inspector, inputs, target, target_fn)
        return run.result("gradient_x_input", _position_scores(run.gradient(run.value) * run.value, reduce))

    def smoothgrad(
        self,
        inputs,
        *,
        target=None,
        target_fn: TargetFn | None = None,
        n_samples: int = 50,
        noise_std: float = 0.1,
        seed: int | None = None,
    ) -> AttributionResult:
        """SmoothGrad: the gradient averaged over ``n_samples`` copies of the
        input with Gaussian noise added, then reduced to a magnitude.

        Reduces the visual noise of vanilla saliency. Larger ``noise_std`` =
        more smoothing. Set ``seed`` for a repeatable result."""
        run = _Run(self._inspector, inputs, target, target_fn)
        generator = None
        if seed is not None:
            generator = torch.Generator(device=run.value.device).manual_seed(seed)

        def noisy(chunk: torch.Tensor) -> torch.Tensor:
            shape = (len(chunk), *run.value.shape[1:])
            noise = torch.randn(shape, generator=generator, device=run.value.device, dtype=run.value.dtype)
            return run.value + noise_std * noise

        grad = run.mean_gradient(n_samples, noisy)
        return run.result("smoothgrad", _position_scores(grad, "norm"))

    def integrated_gradients(
        self,
        inputs,
        *,
        target=None,
        target_fn: TargetFn | None = None,
        steps: int = 50,
        baseline: torch.Tensor | None = None,
        reduce: str = "sum",
    ) -> AttributionResult:
        """Integrated Gradients: average gradient along a straight-line path
        from a baseline (zeros, by default) to the actual input, scaled by
        ``(input - baseline)``.

        The signed scores add up to ``f(input) - f(baseline)``. The result's
        ``convergence_delta`` is how far off that sum is; raise ``steps`` if
        it is large compared to the scores."""
        if steps < 1:
            raise ValueError(f"steps must be at least 1, got {steps}")
        run = _Run(self._inspector, inputs, target, target_fn)
        start = torch.zeros_like(run.value) if baseline is None else baseline.to(run.value).expand_as(run.value)
        path = run.value - start

        def interpolate(chunk: torch.Tensor) -> torch.Tensor:
            alpha = ((chunk + 0.5) / steps).to(run.value)  # midpoint rule
            return start + alpha.view(-1, *[1] * (path.dim() - 1)) * path

        attributions = path * run.mean_gradient(steps, interpolate)
        with torch.no_grad():
            expected = float(run.objective(run.value)) - float(run.objective(start))
        result = run.result("integrated_gradients", _position_scores(attributions, reduce))
        result.convergence_delta = float(attributions.sum()) - expected
        return result

    def gradcam(
        self,
        inputs,
        *,
        layer: str,
        target=None,
        target_fn: TargetFn | None = None,
    ) -> AttributionResult:
        """Grad-CAM: gradient-weighted activation map at ``layer``,
        collapsed across the hidden dimension into a per-position score."""
        run = _Run(self._inspector, inputs, target, target_fn)
        tap = Tap()
        with torch.enable_grad(), self._inspector.intervene({layer: tap}):
            value = run.objective_from_inputs()
            if tap.value is None:
                raise RuntimeError(f"Layer {layer!r} was not used in the forward pass.")
            (grad,) = torch.autograd.grad(value, tap.value, allow_unused=True)
        if grad is None:
            raise RuntimeError(
                f"No gradient reached layer {layer!r} — it may not lie on the path "
                f"from the input to the selected target output."
            )
        activation = tap.value.detach()
        if activation.dim() == 3:
            weights = grad.mean(dim=1, keepdim=True)  # global-avg-pool over positions
            cam = torch.relu((weights * activation).sum(dim=-1)).squeeze(0)
        else:
            cam = torch.relu(grad * activation).squeeze(0)
        return run.result("gradcam", cam, layer=layer)


class _Run:
    """One input, its embedding, and the scalar being explained."""

    def __init__(self, inspector: Inspector, inputs, target, target_fn: TargetFn | None) -> None:
        self.inspector = inspector
        self.target_fn = target_fn
        self.batch = inspector.prepare(inputs)
        if self.batch.value.shape[0] != 1:
            raise ValueError(f"Attribution explains one example at a time, got a batch of {self.batch.value.shape[0]}.")

        model = inspector.model
        self.as_embeds = self.batch.is_tokens and hasattr(model, "get_input_embeddings")
        if self.as_embeds:
            with torch.no_grad():
                self.value = model.get_input_embeddings()(self.batch.value)
        else:
            self.value = self.batch.value.detach().float()

        # Fix the target now. Resolving it on each perturbed input instead
        # would average gradients of different outputs.
        self.target = None
        if target_fn is None:
            if target is None:
                with torch.no_grad():
                    self.target = int(self._last(self._logits(self.value))[0].argmax())
            else:
                self.target = inspector.token_id(target)

    def _logits(self, value: torch.Tensor) -> torch.Tensor:
        key = "inputs_embeds" if self.as_embeds else self.batch.key
        batch = ModelInput(value, None, key, self.batch.extra)
        if self.batch.mask is not None:
            batch.mask = self.batch.mask.expand(len(value), -1)
        with eval_mode(self.inspector.model):
            return extract_logits(batch.run(self.inspector.model))

    def _last(self, logits: torch.Tensor) -> torch.Tensor:
        lengths = self.batch.lengths
        return last_logits(logits, None if lengths is None else lengths.expand(len(logits)))

    def _select(self, logits: torch.Tensor) -> torch.Tensor:
        if self.target_fn is not None:
            return self.target_fn(logits)
        return self._last(logits)[:, self.target].sum()

    def objective(self, value: torch.Tensor) -> torch.Tensor:
        return self._select(self._logits(value))

    def objective_from_inputs(self) -> torch.Tensor:
        with eval_mode(self.inspector.model):
            return self._select(extract_logits(self.batch.run(self.inspector.model)))

    def gradient(self, value: torch.Tensor) -> torch.Tensor:
        value = value.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            return torch.autograd.grad(self.objective(value), value)[0]

    def mean_gradient(self, n: int, make: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """Average gradient over ``n`` variants; ``make(indices)`` builds a batch."""
        # A user's target_fn may look at row 0 only, so give it one row at a time.
        size = 1 if self.target_fn is not None or self.batch.extra else self.inspector.config.batch_size
        total = torch.zeros_like(self.value)
        for start in range(0, n, size):
            chunk = torch.arange(start, min(start + size, n), device=self.value.device)
            total += self.gradient(make(chunk)).sum(dim=0, keepdim=True)
        return total / n

    def result(self, method: str, scores: torch.Tensor, layer: str | None = None) -> AttributionResult:
        return AttributionResult(
            method=method,
            scores=scores.detach().float().cpu(),
            tokens=self.inspector.token_labels(self.batch.value[0]),
            layer=layer,
            target=self.target,
        )


def _position_scores(grad: torch.Tensor, reduce: str) -> torch.Tensor:
    """Collapse ``(1, seq, hidden, ...)`` to one score per position, or
    ``(1, features)`` to one per feature: signed ``"sum"`` or L2 ``"norm"``."""
    if reduce not in ("sum", "norm"):
        raise ValueError(f"reduce must be 'sum' or 'norm', got {reduce!r}")
    flat = grad.flatten(2)[0] if grad.dim() >= 3 else grad[0].unsqueeze(-1)
    return flat.sum(dim=-1) if reduce == "sum" else flat.norm(dim=-1)
