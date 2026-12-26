"""SAEAnalyzer — train sparse autoencoders and transcoders, and use them.

A sparse autoencoder rewrites a layer's activations as a few active features
out of many, which tend to be more interpretable than neurons (Bricken et al.
2023, "Towards Monosemanticity"). A transcoder does the same for what an MLP
*computes*.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from nndbg.analysis.sae.model import SparseAutoencoder, Transcoder
from nndbg.analysis.sae.results import FeatureAttribution, FeatureReport, SAEEvaluation, SAEResult
from nndbg.core.collect import Pooling
from nndbg.core.gradients import Tap
from nndbg.core.interventions import Zero
from nndbg.core.metrics import Metric, MetricContext, resolve_metric
from nndbg.core.runtime import extract_logits, last_logits
from nndbg.training.data import ActivationStream
from nndbg.training.trainer import fit

if TYPE_CHECKING:
    from nndbg.inspector import Inspector


class SAEAnalyzer:
    """Example::

        sae = inspector.sae.train("corpus.txt", layer=6)
        print(sae)                                         # quality at a glance
        print(inspector.sae.evaluate(sae, held_out_texts))

        report = inspector.sae.explain(sae, texts)         # what do features mean?
        report.show()
        report.to_html("features.html")

        sae.save("my_sae.pt")

        # Later: attach it, and its features are a layer like any other
        inspector.attach("my_sae.pt", "sae")
        inspector.sae.attribute("sae", "The capital of France is").show()
        with inspector.intervene({"sae": Zero(dims=[42])}):
            inspector.generate("The capital of France is")
    """

    def __init__(self, inspector: Inspector) -> None:
        self._inspector = inspector
        self._trained: dict[str, SparseAutoencoder] = {}

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(
        self,
        dataset,
        *,
        layer: str | int,
        n_features: int | None = None,
        expansion: int = 8,
        activation: str | None = None,
        l1_coeff: float = 0.15,
        pooling: Pooling = "tokens",
        resume: SparseAutoencoder | str | Path | None = None,
        **options,
    ) -> SparseAutoencoder:
        """Train a sparse autoencoder on a layer's activations.

        Args:
            dataset: texts, token ids, a HuggingFace dataset, or the path of
                a ``.txt`` file with one text per line. Streamed, so it can be
                far larger than memory.
            layer: layer name, or a block index.
            n_features: features to learn. Default: ``expansion`` × the
                layer's width.
            activation: ``"topk:<k>"`` (``k`` active features per token),
                ``"batchtopk:<k>"`` or ``"relu"``. Default: ``"topk:32"``,
                with a lower ``k`` if there are fewer than 256 features.
            l1_coeff: sparsity penalty for ``"relu"``: higher means fewer
                active features.
            pooling: ``"tokens"`` learns from every token. Others learn from
                one vector per example.
            resume: continue training this model, or the one in this file.
            **options: any field of :class:`~nndbg.TrainConfig`: ``steps``,
                ``epochs``, ``lr``, ``batch_size``, ``checkpoint``, ...
        """
        name = self._layer(layer)
        return self._fit(SparseAutoencoder, dataset, name, name, n_features, expansion, activation, l1_coeff,
                         pooling, resume, options)

    def train_transcoder(
        self,
        dataset,
        *,
        layer: str | int,
        target_layer: str | None = None,
        n_features: int | None = None,
        expansion: int = 8,
        activation: str | None = None,
        l1_coeff: float = 0.15,
        resume: Transcoder | str | Path | None = None,
        **options,
    ) -> Transcoder:
        """Train a transcoder: sparse features that predict a module's output
        from its input.

        Args:
            layer: the module to imitate, or a block index for that block's MLP.
            target_layer: predict this layer's output instead, reading the
                *output* of ``layer``.

        The other arguments are those of :meth:`train`.
        """
        if isinstance(layer, int):
            layer = self._inspector.architecture.mlp_name(layer)
        read, write = (f"{layer}::input", layer) if target_layer is None else (layer, target_layer)
        return self._fit(Transcoder, dataset, read, write, n_features, expansion, activation, l1_coeff,
                         "tokens", resume, options)

    def _fit(self, kind, dataset, read, write, n_features, expansion, activation, l1_coeff, pooling, resume, options):
        inspector = self._inspector
        if resume is not None:
            model = resume if isinstance(resume, SparseAutoencoder) else self.load(resume)
            if (model.read, model.write) != (read, write):
                raise ValueError(f"The model to resume was trained on {model.read!r}, not {read!r}.")
        else:
            def model(input_dim: int, target_dim: int):
                count = n_features or expansion * input_dim
                chosen = activation or f"topk:{min(32, max(1, count // 8))}"
                return kind(input_dim, count, activation=chosen, l1_coeff=l1_coeff, target_dim=target_dim)

        model = fit(inspector, model, dataset, layer=read, target_layer=write, pooling=pooling, **options)
        if pooling == "tokens" and model.rows_seen is not None and model.rows_seen < 10 * model.n_features:
            warnings.warn(
                f"Trained {model.n_features:,} features on only {model.rows_seen:,} different tokens. They will "
                f"describe this dataset rather than the network. Use more text (100+ tokens per feature is a "
                f"good start) or a smaller n_features.",
                stacklevel=3,
            )
        self._trained[write] = model
        return model

    def load(self, path: str | Path) -> SparseAutoencoder:
        """Load a model you saved with ``sae.save(path)``, ready to use here."""
        model = SparseAutoencoder.load(path, device=self._inspector.device)
        for name in (model.read, model.write):
            if name is not None and name.removesuffix("::input") not in self._inspector._registry:
                raise ValueError(f"{path} was trained on layer {name!r}, which this network does not have.")
        self._trained[model.write] = model
        return model

    def _layer(self, layer: str | int) -> str:
        return self._inspector.architecture.block(layer) if isinstance(layer, int) else layer

    # ------------------------------------------------------------------
    # Quality
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, sae: SparseAutoencoder | str, dataset, *, context_size: int = 128) -> SAEEvaluation:
        """Measure quality on text the model was *not* trained on.

        Besides reconstruction and sparsity, this replaces the activation by
        its reconstruction inside the network and measures how much worse the
        network's next-token predictions get (``loss_recovered``): 100% = as
        good as the original, 0% = as bad as deleting the layer's output.
        That part needs a causal language model and is ``None`` otherwise.
        """
        sae = self._model(sae)
        skip_first = sae.skip_first
        stream = self._stream(sae, dataset, context_size, skip_first)
        total = 0
        fired = torch.zeros(sae.n_features, dtype=torch.long)
        l0 = squared_error = 0.0
        y_sum = y_squares = None
        for x, y in stream.activations():
            for start in range(0, len(x), 4096):
                part = x[start : start + 4096].to(self._inspector.device)
                target = y[start : start + 4096].to(part).double()
                features, output = sae(part)
                active = features > 0
                fired += active.sum(0).cpu()
                l0 += float(active.sum())
                squared_error += float((target - output).square().sum())
                y_sum = target.sum(0) if y_sum is None else y_sum + target.sum(0)
                y_squares = float(target.square().sum()) + (y_squares or 0.0)
                total += len(part)
        if total == 0:
            raise ValueError("The dataset produced no activations to evaluate on.")
        variance = y_squares - float(y_sum.square().sum()) / total
        clean, spliced, ablated = self._losses(sae, stream, skip_first)
        gap = None if clean is None else ablated - clean
        return SAEEvaluation(
            layer=sae.write,
            n_tokens=total,
            explained_variance=1 - squared_error / variance,
            l0=l0 / total,
            dead_fraction=float((fired == 0).float().mean()),
            feature_density=fired.double().div(total).float(),
            loss_clean=clean,
            loss_spliced=spliced,
            loss_ablated=ablated,
            loss_recovered=None if not gap else (ablated - spliced) / gap,
        )

    def _losses(self, sae, stream, skip_first: int):
        inspector = self._inspector
        arch = inspector._architecture
        head = getattr(inspector.model, "get_output_embeddings", lambda: None)()
        if arch is None or head is None or "MaskedLM" in type(inspector.model).__name__:
            return None, None, None
        after = slice(skip_first, None)
        where = "input" if sae.write.endswith("::input") else "output"
        runs = [{}, sae.splice(), {sae.write.removesuffix("::input"): Zero(positions=after, where=where)}]
        totals, count = [0.0, 0.0, 0.0], 0
        for sequence in stream.sequences():
            ids = inspector.prepare(sequence).value
            if not ids.dim() == 2 or ids.is_floating_point() or ids.shape[1] < skip_first + 2:
                continue
            for i, edits in enumerate(runs):
                with inspector.intervene(edits):
                    logits = extract_logits(inspector.forward(ids))[:, skip_first:-1].float()
                totals[i] += float(F.cross_entropy(logits.flatten(0, 1), ids[:, skip_first + 1 :].flatten(), reduction="sum"))
            count += ids[:, skip_first + 1 :].numel()
        return tuple(t / count for t in totals) if count else (None, None, None)

    def _stream(self, sae, dataset, context_size: int, skip_first: int) -> ActivationStream:
        sae._need_layer()
        dataset = dataset if isinstance(dataset, (str, Path)) else list(dataset)
        return ActivationStream(
            self._inspector, dataset, read=sae.read, write=sae.write, pooling="tokens",
            context_size=context_size, skip_first=skip_first,
        )

    # ------------------------------------------------------------------
    # Meaning
    # ------------------------------------------------------------------
    @torch.no_grad()
    def explain(
        self,
        sae: SparseAutoencoder | str,
        dataset,
        *,
        features: Sequence[int] | None = None,
        n_features: int = 20,
        examples: int = 5,
        window: int = 8,
        context_size: int = 128,
    ) -> FeatureReport:
        """Show the tokens that activate features most, in context, and the
        next tokens each feature pushes the network towards.

        Args:
            dataset: text to search for examples.
            features: which features to report. Default: the ``n_features``
                with the strongest activations among those that are active on
                fewer than 10% of tokens (denser ones are rarely interpretable).
            examples: passages per feature.
            window: tokens of context before and after the strongest one.
        """
        inspector = self._inspector
        sae = self._model(sae)
        skip_first = sae.skip_first
        stream = self._stream(sae, dataset, context_size, skip_first)
        sequences = [inspector.prepare(s).value[0].cpu() for s in stream.sequences()]
        if not sequences:
            raise ValueError("The dataset is empty.")

        # Pass 1: each feature's peak in each passage, keeping the best few.
        best_value = torch.full((examples, sae.n_features), -1.0)
        best_where = torch.zeros((examples, sae.n_features, 2), dtype=torch.long)
        fired, total = torch.zeros(sae.n_features), 0
        for i, acts in enumerate(self._encode_each(sae, sequences, skip_first)):
            fired += (acts > 0).sum(0)
            total += len(acts)
            peak, at = acts.max(dim=0)
            values = torch.cat([best_value, peak[None]])
            where = torch.cat([best_where, torch.stack([torch.full_like(at, i), at + skip_first], -1)[None]])
            best_value, order = values.topk(examples, dim=0)
            best_where = where.gather(0, order[..., None].expand(-1, -1, 2))
        density = fired / max(total, 1)

        if features is None:
            score = best_value[0].masked_fill((density >= 0.1) | (best_value[0] <= 0), -1.0)
            ranked = score.argsort(descending=True)[:n_features].tolist()
            features = [f for f in ranked if score[f] > 0]
        features = [int(f) for f in features]

        # Pass 2: activations around each of those peaks.
        wanted = {
            int(best_where[r, f, 0]) for f in features for r in range(examples) if best_value[r, f] > 0
        }
        order = sorted(wanted)
        acts = dict(zip(order, self._encode_each(sae, [sequences[i] for i in order], skip_first)))
        passages = []
        for f in features:
            rows = []
            for r in range(examples):
                if best_value[r, f] <= 0:
                    break
                i, at = best_where[r, f].tolist()
                start, end = max(0, at - window), min(len(sequences[i]), at + window + 1)
                values = torch.cat([torch.zeros(skip_first), acts[i][:, f]])[start:end]
                rows.append([[t, float(v)] for t, v in zip(self._text(sequences[i][start:end]), values)])
            passages.append(rows)
        return FeatureReport(
            layer=sae.write,
            features=features,
            density=density[features].tolist() if features else [],
            max_activation=best_value[0, features].tolist() if features else [],
            passages=passages,
            promotes=self._promoted(sae, features),
        )

    def _encode_each(self, sae, sequences, skip_first: int):
        """Feature activations of each sequence, on the CPU, one at a time."""
        inspector = self._inspector
        for ids in sequences:
            with inspector._hooks.capture([sae.read]) as cache:
                inspector.forward(ids)
            yield sae.encode(cache[sae.read][0, skip_first:].float()).float().cpu()

    def _text(self, ids: torch.Tensor) -> list[str]:
        tokenizer = self._inspector.tokenizer
        return [str(i) if tokenizer is None else tokenizer.decode([i]) for i in ids.tolist()]

    def _promoted(self, sae, features: list[int], k: int = 5) -> list[list[str]] | None:
        """Tokens whose logits each feature raises most, by its direct effect."""
        inspector = self._inspector
        head = getattr(inspector.model, "get_output_embeddings", lambda: None)()
        weight = getattr(head, "weight", None)
        if not features or weight is None or weight.shape[1] != sae.decoder.out_features:
            return None
        out = []
        for f in features:
            effect = weight.float() @ sae.direction(f).to(weight.device, torch.float32)
            out.append(self._text((effect - effect.mean()).topk(k).indices))
        return out

    # ------------------------------------------------------------------
    # Use
    # ------------------------------------------------------------------
    def attribute(
        self,
        sae: SparseAutoencoder | str,
        inputs,
        *,
        target: int | str | None = None,
        foil: int | str | None = None,
        metric: str | Metric | None = None,
    ) -> FeatureAttribution:
        """Which features, at which tokens, caused the network's prediction?

        Scores estimate how much ``metric`` would fall if the feature were
        switched off there: its activation times the gradient. Confirm the
        ones that matter with ``inspector.intervene(sae.edits(set={f: 0}))``.

        Args:
            inputs: one text or token-id sequence.
            target: token to explain. Default: the network's prediction.
            foil: explain the target *rather than* this token.
            metric: default ``"logit_diff"`` with a foil, else ``"logit"``.
        """
        sae = self._model(sae)
        inspector = self._inspector
        metric_name, fn = resolve_metric(metric or ("logit_diff" if foil is not None else "logit"))
        batch = inspector.prepare(inputs)
        if batch.value.shape[0] != 1:
            raise ValueError(f"Attribution explains one example at a time, got a batch of {batch.value.shape[0]}.")

        tap = Tap()
        with torch.enable_grad(), inspector.intervene(sae.feature_edits(tap)):
            logits = last_logits(extract_logits(inspector.forward(batch)), batch.lengths)
            context = MetricContext(
                target=int(logits[0].argmax()) if target is None else inspector.token_id(target),
                foil=None if foil is None else inspector.token_id(foil),
                reference=logits[0].detach(),
            )
            value = fn(logits, context)[0]
            (grad,) = torch.autograd.grad(value, tap.value)
        features = tap.value.detach()[0]
        scores = (features * grad[0]).float().cpu().to_sparse()
        return FeatureAttribution(
            layer=sae.write,
            tokens=inspector.token_labels(batch.value[0]),
            target=context.target,
            metric=metric_name,
            value=float(value.detach()),
            positions=scores.indices()[0],
            features=scores.indices()[1],
            scores=scores.values(),
            activations=features.float().cpu()[scores.indices()[0], scores.indices()[1]],
        )

    def _model(self, sae: SparseAutoencoder | str) -> SparseAutoencoder:
        """A model given directly or by the name it is attached under."""
        if isinstance(sae, str):
            attached = self._inspector._hooks.attached
            if sae not in attached:
                raise KeyError(f"No attached model named {sae!r}. Attached: {list(attached) or 'none'}")
            sae = attached[sae]
        if not isinstance(sae, SparseAutoencoder):
            raise TypeError(f"Expected a sparse autoencoder or transcoder, got {type(sae).__name__}.")
        return sae

    # ------------------------------------------------------------------
    def decompose(
        self,
        dataset: Sequence,
        *,
        layer: str | int | None = None,
        sae: SparseAutoencoder | None = None,
        pooling: Pooling = "last",
    ) -> SAEResult:
        """Encode one vector per example (by default its last token) and
        report features, reconstruction quality, and sparsity. Use
        ``pooling="tokens"`` for every token."""
        if sae is None:
            name = self._layer(layer) if layer is not None else None
            if name not in self._trained:
                raise RuntimeError(
                    f"No trained SAE for layer {name!r}. Call "
                    f"inspector.sae.train(dataset, layer={name!r}) first, or pass sae=..."
                )
            sae = self._trained[name]
        dataset = list(dataset)
        acts = self._inspector.collect(dataset, list(dict.fromkeys([sae.read, sae.write])), pooling=pooling)
        x = acts[sae.read].float().to(self._inspector.device)
        y = acts[sae.write].float().to(self._inspector.device)
        with torch.no_grad():
            features, reconstruction = sae(x)
        return SAEResult(
            feature_activations=features.cpu(),
            reconstruction=reconstruction.cpu(),
            reconstruction_loss=F.mse_loss(reconstruction, y).item(),
            sparsity=(features.abs() < 1e-6).float().mean().item(),
            layer=sae.write,
            loss_history=sae.loss_history,
        )
