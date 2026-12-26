"""Attaching trained models to a network."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from nndbg.training.model import ActivationModel

if TYPE_CHECKING:
    from nndbg.inspector import Inspector


class Attached:
    """A model attached with ``inspector.attach``. Detach it with
    :meth:`detach`, or by using it in a ``with`` statement."""

    def __init__(self, inspector: Inspector, name: str, model: ActivationModel, mode: str) -> None:
        self.name, self.model, self.mode = name, model, mode
        self._inspector = inspector
        self._handles = inspector._hooks.install(model.splice()) if mode == "replace" else []
        inspector._attachments[name] = self
        if model.has_features:
            inspector._hooks.attached[name] = model

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []
        if self._inspector._attachments.get(self.name) is self:
            del self._inspector._attachments[self.name]
            self._inspector._hooks.attached.pop(self.name, None)

    def __enter__(self) -> Attached:
        return self

    def __exit__(self, *exc) -> None:
        self.detach()

    def __repr__(self) -> str:
        return f"Attached({self.name!r}, mode={self.mode!r}, {self.model!r})"


def attach(inspector, model, name, layer, target_layer, mode) -> Attached:
    if mode not in ("observe", "replace"):
        raise ValueError(f"mode must be 'observe' or 'replace', got {mode!r}")
    if isinstance(model, (str, Path)):
        import nndbg.analysis.latent.base  # noqa: F401  (registers the built-in types)
        import nndbg.analysis.sae.model  # noqa: F401

        model = ActivationModel.load(model)
    if not isinstance(model, ActivationModel):
        raise TypeError(f"attach takes an ActivationModel or the file of one, got {type(model).__name__}.")
    if layer is not None:
        model.read, model.write = layer, target_layer or layer
    model._need_layer()
    for where in (model.read, model.write):
        if where.removesuffix("::input") not in inspector._registry:
            raise ValueError(f"The model belongs to layer {where!r}, which this network does not have.")
    if mode == "observe" and not model.has_features:
        raise TypeError(
            f"{type(model).__name__} has no features to observe: define encode() and decode(), "
            f"or attach it with mode='replace'."
        )

    name = name or {"SparseAutoencoder": "sae", "ActivationVAE": "vae"}.get(type(model).__name__, type(model).__name__.lower())
    if name in inspector._attachments:
        raise ValueError(f"A model named {name!r} is already attached. Detach it, or choose another name=.")
    if name in inspector._registry or "::" in name:
        raise ValueError(f"{name!r} cannot be used as a name: it is a layer of the network or contains '::'.")
    model.to(inspector.device).eval()
    return Attached(inspector, name, model, mode)
