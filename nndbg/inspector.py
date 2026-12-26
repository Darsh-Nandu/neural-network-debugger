"""Inspector — the single entrypoint into NNDbg.

Every analysis plane is created on first use, so importing nndbg, or
constructing an Inspector, never pulls in a plane's extra cost (sklearn,
matplotlib) until you actually use it.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from nndbg.core.arch import Architecture, detect_architecture
from nndbg.core.cache import ActivationCache
from nndbg.core.collect import Pooling, collect_activations
from nndbg.core.config import InspectorConfig
from nndbg.core.hooks import Edit, HookManager
from nndbg.core.inputs import ModelInput, prepare
from nndbg.core.planes import planes
from nndbg.core.registry import LayerRegistry
from nndbg.core.runtime import eval_mode, extract_logits, input_device, is_externally_placed

if TYPE_CHECKING:
    from nndbg.analysis.attention.base import AttentionAnalyzer
    from nndbg.analysis.attribution.base import AttributionAnalyzer
    from nndbg.analysis.erasure.base import ErasureAnalyzer
    from nndbg.analysis.geometry.base import GeometryAnalyzer
    from nndbg.analysis.latent.base import LatentAnalyzer
    from nndbg.analysis.lens.base import LensAnalyzer
    from nndbg.analysis.neurons.base import NeuronAnalyzer
    from nndbg.analysis.patching.base import PatchingAnalyzer
    from nndbg.analysis.probing.base import ProbingAnalyzer
    from nndbg.analysis.sae.base import SAEAnalyzer
    from nndbg.analysis.steering.base import SteeringAnalyzer
    from nndbg.training.attach import Attached


class Inspector:
    """Unified interface to all NNDbg analysis planes.

    Args:
        model: any ``nn.Module`` — a raw PyTorch model or a HuggingFace
            ``PreTrainedModel``.
        tokenizer: optional HuggingFace tokenizer. With one, every method
            that takes token ids also takes plain text.
        device: torch device string/object. Defaults to CUDA if available,
            else CPU. Models loaded with ``device_map`` or quantization stay
            where they are.
        config: shared defaults such as the batch size.
        architecture: where the model's blocks, heads and output layer are.
            Detected automatically for common transformer families.
    """

    if TYPE_CHECKING:  # created on first access by __getattr__
        lens: LensAnalyzer
        probing: ProbingAnalyzer
        attribution: AttributionAnalyzer
        attention: AttentionAnalyzer
        patching: PatchingAnalyzer
        steering: SteeringAnalyzer
        sae: SAEAnalyzer
        latent: LatentAnalyzer
        geometry: GeometryAnalyzer
        neurons: NeuronAnalyzer
        erasure: ErasureAnalyzer

    def __init__(
        self,
        model: nn.Module,
        tokenizer=None,
        *,
        device: str | torch.device | None = None,
        config: InspectorConfig | None = None,
        architecture: Architecture | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or InspectorConfig()

        if is_externally_placed(model):
            if device is not None:
                raise ValueError(
                    "This model was placed by device_map or quantization, so it cannot be moved. "
                    "Leave device unset."
                )
            self.device = input_device(model)
        else:
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.model.to(self.device)

        self._registry = LayerRegistry(model)
        self._hooks = HookManager(model, self._registry)
        self._architecture = architecture or detect_architecture(model)
        self._planes: dict[str, Any] = {}
        self._attachments: dict[str, Attached] = {}

    def __getattr__(self, name: str):
        # Only reached when normal lookup fails, i.e. for planes.
        if not name.startswith("_"):
            created = self._planes.get(name)
            if created is None and name in (available := planes()):
                created = self._planes[name] = available[name].create(self)
            if created is not None:
                return created
        raise AttributeError(f"{type(self).__name__!r} object has no attribute or plane {name!r}")

    def __dir__(self):
        return [*super().__dir__(), *planes()]

    # ------------------------------------------------------------------
    # Layers
    # ------------------------------------------------------------------
    @property
    def architecture(self) -> Architecture:
        """Names of the model's blocks, heads and output layer."""
        if self._architecture is None:
            raise RuntimeError(
                f"{type(self.model).__name__} is not a transformer NNDbg recognizes. Describe it with "
                f"Inspector(..., architecture=Architecture(...)) or nndbg.register_architecture(...)."
            )
        return self._architecture

    def layers(self) -> list[str]:
        """Return a list of all registered layer names."""
        return self._registry.names()

    def find_layers(self, pattern: str) -> list[str]:
        """Return layer names matching a regex pattern."""
        return self._registry.find(pattern)

    def default_layers(self) -> list[str]:
        """The layers a plane scans when you don't name any: one per block for
        a transformer, otherwise every module that can produce an output."""
        if self._architecture is not None:
            return list(self._architecture.blocks)
        return self._registry.runnable()

    def components(self, kind: str) -> list[str]:
        """One layer name per block: ``"block"``, ``"attn"`` or ``"mlp"``."""
        arch = self.architecture
        pick = {"block": arch.block, "attn": arch.attn_name, "mlp": arch.mlp_name}
        if kind not in pick:
            raise ValueError(f"kind must be one of {list(pick)}, got {kind!r}")
        return [pick[kind](i) for i in range(arch.n_layers)]

    # ------------------------------------------------------------------
    # Running the model
    # ------------------------------------------------------------------
    def prepare(self, inputs) -> ModelInput:
        """Turn text, a tensor or tokenizer output into a batch on the device."""
        return prepare(
            inputs,
            tokenizer=self.tokenizer,
            device=self.device,
            max_length=self.config.max_length,
            add_special_tokens=self.config.add_special_tokens,
        )

    def forward(self, inputs, **kwargs):
        """Run the model in eval mode and return its raw output."""
        with eval_mode(self.model):
            return self.prepare(inputs).run(self.model, **kwargs)

    @torch.no_grad()
    def logits(self, inputs) -> torch.Tensor:
        """The model's output logits for ``inputs``."""
        return extract_logits(self.forward(inputs))

    @torch.no_grad()
    def activations(self, inputs, layers: Sequence[str] | None = None) -> ActivationCache:
        """Record the raw activations of ``layers`` for one input or batch."""
        with self._hooks.capture(list(layers or self.default_layers())) as cache:
            self.forward(inputs)
        return cache

    def collect(
        self, dataset: Iterable, layers: Sequence[str] | None = None, *, pooling: Pooling = "last"
    ) -> dict[str, torch.Tensor]:
        """Pooled activations over a dataset: ``{layer: (n_examples, hidden)}``."""
        return collect_activations(
            self.model,
            self._hooks,
            dataset,
            list(layers or self.default_layers()),
            pooling=pooling,
            device=self.device,
            batch_size=self.config.batch_size,
            tokenizer=self.tokenizer,
            skip_silent=not layers,
            max_length=self.config.max_length,
            add_special_tokens=self.config.add_special_tokens,
        )

    def intervene(self, edits: dict[str, Edit | Sequence[Edit]]):
        """Context manager that edits activations during every forward pass::

            with inspector.intervene({"transformer.h.5": Scale(0.5)}):
                inspector.logits("The capital of France is")

        See :mod:`nndbg.core.interventions` for the built-in edits.
        """
        return self._hooks.intervene(edits)

    def fit(self, model, dataset, *, layer: str, target_layer: str | None = None, pooling: Pooling = "tokens", **options):
        """Train your own model on this network's activations.

        For sparse autoencoders and transcoders, use ``inspector.sae``. For
        anything else, pass a :class:`~nndbg.ActivationModel`.

        Args:
            model: an ``ActivationModel``, or a function ``(input_dim,
                target_dim) -> ActivationModel``. A model that was already
                trained continues from where it is.
            dataset: texts, token ids, a HuggingFace dataset, or the path of
                a ``.txt`` file. It is streamed, so it can be large.
            layer: where the inputs come from (``"name::input"`` for the
                module's input).
            target_layer: where the targets come from. Defaults to ``layer``.
            pooling: ``"tokens"`` trains on every token; ``"mean"``, ``"last"``
                etc. train on one vector per example.
            **options: any field of :class:`~nndbg.TrainConfig`, such as
                ``steps``, ``lr``, ``batch_size`` or ``checkpoint``.
        """
        from nndbg.training import fit

        return fit(self, model, dataset, layer=layer, target_layer=target_layer, pooling=pooling, **options)

    def attach(
        self,
        model,
        name: str | None = None,
        *,
        layer: str | None = None,
        target_layer: str | None = None,
        mode: str = "observe",
    ) -> Attached:
        """Make a trained model part of this network.

        Its features become a layer called ``name``, which works wherever a
        layer name does: probing, patching, neuron statistics, interventions::

            inspector.attach(sae, "sae")          # or attach("my_sae.pt")
            inspector.activations("Some text", ["sae"])["sae"]
            with inspector.intervene({"sae": Zero(dims=[42])}):
                inspector.generate("Once upon a time")
            inspector.detach("sae")

        Used in a ``with`` statement, it detaches itself at the end.

        Args:
            model: an :class:`~nndbg.ActivationModel`, such as a sparse
                autoencoder, or the file one was saved to.
            name: default: ``"sae"``, ``"transcoder"``, ... after its type.
            layer: only for a model that was not trained here: where its input
                comes from.
            target_layer: ... and what it predicts. Default: ``layer``.
            mode: ``"observe"`` leaves the network as it is until you edit
                features. ``"replace"`` runs the network on the model's
                output instead of its own activation.
        """
        from nndbg.training.attach import attach

        return attach(self, model, name, layer, target_layer, mode)

    def detach(self, name: str | None = None) -> None:
        """Remove an attached model, or all of them."""
        names = list(self._attachments) if name is None else [name]
        for n in names:
            if n not in self._attachments:
                raise KeyError(f"No attached model named {n!r}. Attached: {self.attached or 'none'}")
            self._attachments[n].detach()

    @property
    def attached(self) -> list[str]:
        """Names of the attached models."""
        return list(self._attachments)

    @torch.no_grad()
    def generate(self, prompt, *, max_new_tokens: int = 40, **options) -> str:
        """Continue ``prompt`` with any active interventions and attached
        models in effect. Greedy by default; other options go to
        ``model.generate``."""
        if self.tokenizer is None or not hasattr(self.model, "generate"):
            raise RuntimeError("Generation needs a HuggingFace causal LM and its tokenizer.")
        batch, tokenizer = self.prepare(prompt), self.tokenizer
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        mask = batch.mask if batch.mask is not None else torch.ones_like(batch.value)
        with eval_mode(self.model):
            output = self.model.generate(
                input_ids=batch.value, attention_mask=mask, max_new_tokens=max_new_tokens,
                **{"do_sample": False, "pad_token_id": pad, **options},
            )
        return tokenizer.decode(output[0, batch.value.shape[1]:], skip_special_tokens=True)

    # ------------------------------------------------------------------
    # Tokens
    # ------------------------------------------------------------------
    def token_id(self, token: int | str) -> int:
        """The id of a token given as an id or as text (must be one token)."""
        if not isinstance(token, str):
            return int(token)
        if self.tokenizer is None:
            raise ValueError(f"Looking up {token!r} needs a tokenizer: Inspector(model, tokenizer).")
        ids = self.tokenizer(token, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            pieces = self.tokenizer.convert_ids_to_tokens(ids)
            raise ValueError(
                f"{token!r} is {len(ids)} tokens ({pieces}), not one. Many tokenizers need a leading "
                f"space, e.g. ' Paris'."
            )
        return ids[0]

    def token_labels(self, ids: torch.Tensor) -> list[str] | None:
        """Readable text of each token id in a 1-D tensor, if there is a tokenizer."""
        if self.tokenizer is None or ids.is_floating_point():
            return None
        return self.tokenizer.convert_ids_to_tokens(ids.tolist())

    # ------------------------------------------------------------------
    def summary(self) -> None:
        """Pretty-print a summary of the model and available analysis planes."""
        from nndbg.viz.summary import print_summary

        print_summary(self)

    def __repr__(self) -> str:
        return (
            f"Inspector(model={type(self.model).__name__}, "
            f"device={self.device}, layers={len(self.layers())})"
        )
