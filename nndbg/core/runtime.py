"""Helpers for running a model without disturbing its state."""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn


@contextlib.contextmanager
def eval_mode(model: nn.Module):
    """Run in eval mode, then restore each submodule's own training flag.

    Without this, dropout and batch-norm make every analysis of a model that
    is still in training mode random.
    """
    training = [m for m in model.modules() if m.training]
    if not training:
        yield
        return
    model.eval()
    try:
        yield
    finally:
        for module in training:
            module.training = True


def is_externally_placed(model: nn.Module) -> bool:
    """True if moving the model would break it (``device_map`` or quantized)."""
    if getattr(model, "hf_device_map", None):
        return True
    return bool(getattr(model, "is_quantized", False) or getattr(model, "quantization_method", None))


def input_device(model: nn.Module) -> torch.device:
    """The device a model expects its inputs on."""
    if hasattr(model, "get_input_embeddings"):
        with contextlib.suppress(NotImplementedError, AttributeError):
            return model.get_input_embeddings().weight.device
    param = next(model.parameters(), None)
    return param.device if param is not None else torch.device("cpu")


def extract_logits(output) -> torch.Tensor:
    """The logits of a HuggingFace output, or the output itself if a tensor."""
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(
        f"Expected the model to return logits, got {type(output).__name__}. "
        f"Load the model with its output head (e.g. AutoModelForCausalLM)."
    )


def last_logits(logits: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
    """``(batch, vocab)`` logits at each sequence's last real token."""
    if logits.dim() != 3:
        return logits
    if lengths is None:
        return logits[:, -1]
    rows = torch.arange(logits.shape[0], device=logits.device)
    return logits[rows, lengths.to(logits.device) - 1]
