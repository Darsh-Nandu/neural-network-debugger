"""Architecture adapters — where the standard parts of a transformer live.

GPT-2 calls its blocks ``transformer.h``; Llama calls them ``model.layers``.
An :class:`Architecture` records those names so planes can say "every block"
or "head 3 of layer 5" for any model. Common families are detected
automatically; :func:`register_architecture` adds your own.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn

_BLOCKS = (
    "transformer.h", "model.layers", "model.decoder.layers", "gpt_neox.layers",
    "model.language_model.layers", "language_model.model.layers", "transformer.blocks",
    "bert.encoder.layer", "roberta.encoder.layer", "electra.encoder.layer",
    "distilbert.transformer.layer", "backbone.layers",
    # headless base models
    "h", "layers", "decoder.layers", "encoder.layer", "transformer.layer", "blocks",
)
_ATTN = ("attn", "self_attn", "attention", "self_attention")
_MLP = ("mlp", "feed_forward", "ffn", "block_sparse_moe", "output")
_HEAD_OUT = ("c_proj", "o_proj", "out_proj", "dense", "out_lin", "output.dense", "attention.out_proj")
_NORM = (
    "transformer.ln_f", "model.norm", "model.decoder.final_layer_norm", "gpt_neox.final_layer_norm",
    "model.final_layernorm", "model.language_model.norm", "language_model.model.norm",
    "transformer.norm_f", "backbone.norm_f", "ln_f", "norm", "final_layer_norm",
)


@dataclass(frozen=True)
class Architecture:
    """Module names for one model. Optional parts are ``None`` when absent.

    Args:
        blocks: full names of the residual blocks, in order.
        attn: attention module name relative to a block.
        mlp: MLP module name relative to a block.
        head_out: name, relative to the attention module, of the linear layer
            whose *input* is the concatenated head outputs.
        final_norm: full name of the norm applied before the output head.
        unembed: full name of the output head.
        n_heads: attention heads per block.
    """

    blocks: tuple[str, ...]
    attn: str | None = None
    mlp: str | None = None
    head_out: str | None = None
    final_norm: str | None = None
    unembed: str | None = None
    n_heads: int | None = None

    @property
    def n_layers(self) -> int:
        return len(self.blocks)

    def block(self, layer: int) -> str:
        return self.blocks[layer]

    def attn_name(self, layer: int) -> str:
        return f"{self.blocks[layer]}.{self._need('attn')}"

    def mlp_name(self, layer: int) -> str:
        return f"{self.blocks[layer]}.{self._need('mlp')}"

    def head_out_name(self, layer: int) -> str:
        return f"{self.attn_name(layer)}.{self._need('head_out')}"

    def _need(self, part: str) -> str:
        value = getattr(self, part)
        if value is None:
            raise RuntimeError(
                f"NNDbg could not find this model's {part!r} module. Describe the model with "
                f"nndbg.register_architecture(...) or Inspector(..., architecture=...)."
            )
        return value


Matcher = Callable[[nn.Module], "Architecture | None"]
_CUSTOM: dict[str, Matcher] = {}


def register_architecture(name: str, build: Matcher) -> None:
    """Teach NNDbg a new model family.

    ``build(model)`` returns an :class:`Architecture`, or ``None`` if the
    model is not one it knows. Registered builders run before the built-in
    detection, most recent first. Reusing ``name`` replaces the old one.
    """
    _CUSTOM.pop(name, None)
    _CUSTOM[name] = build


def unregister_architecture(name: str) -> None:
    _CUSTOM.pop(name, None)


def detect_architecture(model: nn.Module) -> Architecture | None:
    """Find a model's transformer blocks, or return ``None`` if it has none."""
    for build in reversed(list(_CUSTOM.values())):
        found = build(model)
        if found is not None:
            return found

    modules = dict(model.named_modules())
    for path in _BLOCKS:
        container = modules.get(path)
        if not isinstance(container, nn.ModuleList) or len(container) == 0:
            continue
        block = container[0]
        attn = _first(block, _ATTN)
        if attn is None:
            continue
        head_out = _first(block.get_submodule(attn), _HEAD_OUT)
        return Architecture(
            blocks=tuple(f"{path}.{i}" for i in range(len(container))),
            attn=attn,
            mlp=_first(block, _MLP),
            head_out=head_out,
            final_norm=next((n for n in _NORM if n in modules), None),
            unembed=_unembed_name(model, modules),
            n_heads=_n_heads(model),
        )
    return None


def _first(module: nn.Module, candidates: tuple[str, ...]) -> str | None:
    names = {name for name, _ in module.named_modules()}
    return next((c for c in candidates if c in names), None)


def _unembed_name(model: nn.Module, modules: dict[str, nn.Module]) -> str | None:
    getter = getattr(model, "get_output_embeddings", None)
    head = getter() if getter is not None else None
    if head is None:
        return next((n for n in ("lm_head", "embed_out") if n in modules), None)
    return next((name for name, module in modules.items() if module is head), None)


def _text_config(model: nn.Module):
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "get_text_config"):
        return config.get_text_config()
    return config


def _n_heads(model: nn.Module) -> int | None:
    config = _text_config(model)
    for name in ("num_attention_heads", "n_head", "n_heads", "num_heads"):
        value = getattr(config, name, None)
        if isinstance(value, int):
            return value
    return None


def unembed(model: nn.Module, arch: Architecture, hidden: torch.Tensor, *, normalize: bool = True):
    """Decode a residual-stream vector into vocabulary logits, exactly as the
    model decodes its own final layer."""
    if arch.unembed is None or (normalize and arch.final_norm is None):
        raise RuntimeError(
            "This analysis reads the residual stream through the model's final norm and output head, "
            "and NNDbg could not find both. Load a causal LM, or pass architecture=Architecture(...)."
        )
    if normalize:
        norm = model.get_submodule(arch.final_norm)
        hidden = norm(_like(hidden, norm))
    head = model.get_submodule(arch.unembed)
    logits = head(_like(hidden, head))
    config = _text_config(model)
    cap = getattr(config, "final_logit_softcapping", None)  # Gemma 2 and 3
    if cap:
        logits = torch.tanh(logits / cap) * cap
    scale = getattr(config, "logits_scaling", None)  # Granite
    return logits / scale if scale else logits


def _like(x: torch.Tensor, module: nn.Module) -> torch.Tensor:
    param = next(module.parameters(), None)
    return x if param is None else x.to(device=param.device, dtype=param.dtype)
