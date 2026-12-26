"""LensAnalyzer — what does each layer predict so far?

Reads intermediate residual streams out as vocabulary predictions:

- **Logit lens** (nostalgebraist 2020): apply the model's own final norm and
  output head to any layer. Free, but unreliable in early layers, whose
  representations are not yet in the output basis.
- **Jacobian lens** (Gurnee, Sofroniew, Lindsey et al. 2026, "Verbalizable
  Representations Form a Global Workspace in Language Models"): first map the
  layer through ``J``, the average derivative of the final residual stream
  with respect to it. The logit lens is the special case ``J = I``. ``J`` has
  to be fitted once per model.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

from nndbg.analysis.lens.results import JacobianLens, LensResult
from nndbg.core.arch import unembed
from nndbg.core.gradients import Tap
from nndbg.core.inputs import ModelInput, strip_label
from nndbg.core.runtime import eval_mode, extract_logits

if TYPE_CHECKING:
    from nndbg.inspector import Inspector


class LensAnalyzer:
    """Example::

        result = inspector.lens.logit("The capital of France is", target=" Paris")
        result.plot()
        result.decision_layer()  # where the answer settles

        jacobian = inspector.lens.fit_jacobian(texts)
        jacobian.save("gpt2_jlens.pt")
        inspector.lens.jacobian("The capital of France is", jacobian).plot()
    """

    def __init__(self, inspector: Inspector) -> None:
        self._inspector = inspector

    def logit(
        self,
        inputs,
        *,
        target: int | str | None = None,
        layers: list[str] | None = None,
        top_k: int = 5,
    ) -> LensResult:
        """Decode every block's residual stream with the logit lens.

        Args:
            inputs: one text or token-id sequence.
            target: token to follow. Defaults to the model's own prediction.
            layers: residual-stream layers to read. Defaults to every block.
            top_k: predictions to keep per layer and position.
        """
        return self._read(inputs, None, target, layers, top_k)

    def jacobian(
        self,
        inputs,
        lens: JacobianLens,
        *,
        target: int | str | None = None,
        layers: list[str] | None = None,
        top_k: int = 5,
    ) -> LensResult:
        """Decode with a Jacobian lens from :meth:`fit_jacobian`."""
        return self._read(inputs, lens, target, layers or lens.layers, top_k)

    @torch.no_grad()
    def _read(self, inputs, lens, target, layers, top_k) -> LensResult:
        inspector = self._inspector
        arch = inspector.architecture
        batch = inspector.prepare(inputs)
        if batch.value.shape[0] != 1:
            raise ValueError(f"The lens reads one sequence at a time, got a batch of {batch.value.shape[0]}.")
        layers = list(layers or arch.blocks)

        with inspector._hooks.capture(layers) as cache:
            final = extract_logits(inspector.forward(batch))[0].float().log_softmax(-1)
        target_id = int(final[-1].argmax()) if target is None else inspector.token_id(target)

        top_ids, top_probs, target_prob, target_rank, kl, entropy = [], [], [], [], [], []
        for name in layers:
            hidden = cache[name]
            if lens is not None:
                hidden = hidden.float() @ lens.matrix(name).to(hidden.device, torch.float32).T
            logp = unembed(inspector.model, arch, hidden)[0].float().log_softmax(-1).to(final.device)
            probs = logp.exp()
            values, ids = probs.topk(min(top_k, probs.shape[-1]), dim=-1)
            top_ids.append(ids.cpu())
            top_probs.append(values.cpu())
            target_prob.append(probs[:, target_id].cpu())
            target_rank.append((logp > logp[:, target_id, None]).sum(-1).cpu())
            kl.append((final.exp() * (final - logp)).sum(-1).cpu())
            entropy.append(-(probs * logp).sum(-1).cpu())

        ids = torch.stack(top_ids)
        text = None
        if inspector.tokenizer is not None:
            decode = inspector.tokenizer.decode
            text = [[[decode([t]) for t in cell] for cell in row] for row in ids.tolist()]
        return LensResult(
            method="logit" if lens is None else "jacobian",
            layers=layers,
            tokens=inspector.token_labels(batch.value[0]),
            top_ids=ids,
            top_probs=torch.stack(top_probs),
            top_tokens=text,
            target=target_id,
            target_prob=torch.stack(target_prob),
            target_rank=torch.stack(target_rank),
            kl=torch.stack(kl),
            entropy=torch.stack(entropy),
        )

    def fit_jacobian(
        self,
        dataset: Iterable,
        *,
        layers: list[str] | None = None,
        max_tokens: int = 64,
        skip_first: int = 0,
        batch_size: int | None = None,
    ) -> JacobianLens:
        """Average ``d h_final[t'] / d h_layer[t]`` over prompts and over all
        position pairs ``t' >= t``. For causal language models.

        Costs ``d_model / batch_size`` backward passes per prompt. The paper
        averages over 1,000 prompts of general text; expect noisy readouts
        from only a few.

        Args:
            dataset: general text (or token ids), not just your test prompts.
            max_tokens: use at most this many tokens per prompt.
            skip_first: ignore this many initial source positions, whose
                activations are atypical in many models.
            batch_size: output dimensions per backward pass.
        """
        inspector = self._inspector
        arch = inspector.architecture
        layers = list(layers or arch.blocks)
        last = arch.blocks[-1]
        size = batch_size or max(inspector.config.batch_size, 32)

        totals: torch.Tensor | None = None
        pairs = n_prompts = 0
        for item in dataset:
            batch = inspector.prepare(strip_label(item))
            ids = batch.value[:1, :max_tokens]
            n_tokens = ids.shape[1]
            if n_tokens <= skip_first:
                continue
            taps = {name: Tap() for name in dict.fromkeys([*layers, last])}
            tiled = ModelInput(ids, key=batch.key).repeat(size)
            with torch.enable_grad(), eval_mode(inspector.model), inspector.intervene(taps):
                tiled.run(inspector.model)
            final = taps[last].value
            sources = [taps[name].value for name in layers]
            d_model = final.shape[-1]
            if totals is None:
                totals = torch.zeros(len(layers), d_model, d_model)

            # Copy r of the prompt differentiates output dimension dims[r].
            for start in range(0, d_model, size):
                dims = torch.arange(start, min(start + size, d_model), device=final.device)
                rows = torch.arange(len(dims), device=final.device)
                grads = torch.autograd.grad(final[rows, :, dims].sum(), sources, retain_graph=True)
                for i, grad in enumerate(grads):
                    totals[i, dims.cpu()] += grad[: len(dims), skip_first:].sum(dim=1).float().cpu()
            used = n_tokens - skip_first
            pairs += used * (used + 1) // 2
            n_prompts += 1
        if totals is None:
            raise ValueError("fit_jacobian needs at least one prompt longer than skip_first tokens.")
        return JacobianLens(layers=layers, matrices=totals / pairs, n_prompts=n_prompts)
