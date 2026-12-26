"""HookManager — forward-hook activation capture and activation patching."""
from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from nndbg.core.cache import ActivationCache
from nndbg.core.registry import LayerRegistry

if TYPE_CHECKING:
    from nndbg.training.model import ActivationModel

Edit = Callable[[torch.Tensor], torch.Tensor]


class HookManager:
    """Attaches forward hooks to named layers of a model.

    Three modes, all scoped to a ``with`` block so hooks are always cleaned
    up even if the forward pass raises:

    * :meth:`capture` — record each layer's output into an
      :class:`ActivationCache`.
    * :meth:`intervene` — edit activations with composable interventions.
    * :meth:`patch` — replace each layer's output with a supplied tensor
      during the forward pass (used for activation patching / causal
      tracing).
    """

    def __init__(self, model: nn.Module, registry: LayerRegistry | None = None) -> None:
        self.model = model
        self.registry = registry or LayerRegistry(model)
        #: trained models whose features can be used as layers, by name
        self.attached: dict[str, ActivationModel] = {}

    @contextlib.contextmanager
    def capture(
        self,
        layers: Iterable[str],
        *,
        detach: bool = True,
        retain_grad: bool = False,
        capture_input: bool = False,
    ):
        """Capture the output of each named layer during a forward pass.

        Args:
            layers: layer names (see ``registry.names()``). Add
                ``"::input"`` to a name to record the module's input instead
                of its output.
            detach: detach + clone captured tensors off the autograd graph.
                Set ``False`` when a gradient-based method (attribution,
                GradCAM) needs to backward through the captured activation.
            retain_grad: call ``.retain_grad()`` on captured tensors so
                ``cache[name].grad`` is populated after ``loss.backward()``.
                Only meaningful when ``detach=False``.
            capture_input: also capture the module's input, stored under
                ``f"{layer}::input"``.

        Yields:
            An :class:`ActivationCache` populated once the block exits the
            forward pass (it's filled live, so it can also be read inside
            the ``with`` block right after the forward call).
        """
        cache = ActivationCache()
        handles: list[torch.utils.hooks.RemovableHandle] = []

        try:
            for name in layers:
                if name in self.attached:
                    handles.append(self._capture_features(name, cache, detach))
                    continue
                if name.endswith("::input"):
                    module = self.registry[name.removesuffix("::input")]
                    handles.append(module.register_forward_pre_hook(_capture_input_hook(name, cache, detach)))
                    continue
                handles.append(
                    self.registry[name].register_forward_hook(
                        _capture_hook(name, cache, detach, retain_grad, capture_input)
                    )
                )
            yield cache
        finally:
            for handle in handles:
                handle.remove()

    @contextlib.contextmanager
    def intervene(self, edits: dict[str, Edit | Sequence[Edit]]):
        """Edit activations during the forward pass.

        Args:
            edits: mapping of layer name -> an
                :class:`~nndbg.core.interventions.Intervention`, any
                ``tensor -> tensor`` function (applied to the output), or a
                list of them, applied in order.
        """
        handles = self.install(edits)
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def install(self, edits: dict[str, Edit | Sequence[Edit]]) -> list[torch.utils.hooks.RemovableHandle]:
        """Like :meth:`intervene`, but stays until the returned handles are
        removed."""
        handles: list[torch.utils.hooks.RemovableHandle] = []
        try:
            for name, layer_edits in edits.items():
                layer_edits = [layer_edits] if callable(layer_edits) else list(layer_edits)
                if name in self.attached:
                    handles += self.install(self.attached[name].feature_edits(_compose(layer_edits)))
                    continue
                module = self.registry[name]
                for edit in layer_edits:
                    if getattr(edit, "where", "output") == "input":
                        handles.append(module.register_forward_pre_hook(_input_edit_hook(name, edit)))
                    else:
                        handles.append(module.register_forward_hook(_output_edit_hook(name, edit)))
        except BaseException:
            for handle in handles:
                handle.remove()
            raise
        return handles

    def _capture_features(self, name: str, cache: ActivationCache, detach: bool):
        attached = self.attached[name]
        module = self.registry[attached.read.removesuffix("::input")]

        def store(x):
            if isinstance(x, torch.Tensor):
                features = attached.features_of(x)
                cache[name] = features.detach() if detach else features

        if attached.read.endswith("::input"):
            return module.register_forward_pre_hook(lambda _, inputs: store(inputs[0] if inputs else None))
        return module.register_forward_hook(
            lambda _, inputs, output: store(output[0] if isinstance(output, tuple) else output)
        )

    @contextlib.contextmanager
    def patch(self, replacements: dict[str, torch.Tensor]):
        """Replace named layers' outputs during the forward pass.

        Args:
            replacements: mapping of layer name -> tensor to substitute in
                place of that layer's normal output. The tensor must match
                the shape the model expects at that point (build it by
                cloning a captured activation and overwriting the slice you
                want to patch).
        """
        handles: list[torch.utils.hooks.RemovableHandle] = []
        for name, value in replacements.items():
            module = self.registry[name]
            handles.append(module.register_forward_hook(_patch_hook(value)))
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()


def _compose(edits):
    def apply(x):
        for edit in edits:
            x = edit(x)
        return x

    return apply


def _capture_hook(name, cache, detach, retain_grad, capture_input):
    def hook(module, inputs, output):
        tensor = output[0] if isinstance(output, tuple) else output
        if not isinstance(tensor, torch.Tensor):
            return
        if retain_grad and tensor.requires_grad:
            tensor.retain_grad()
        cache[name] = tensor.detach().clone() if detach else tensor
        if capture_input and inputs:
            in_tensor = inputs[0]
            if isinstance(in_tensor, torch.Tensor):
                cache[f"{name}::input"] = in_tensor.detach().clone() if detach else in_tensor

    return hook


def _capture_input_hook(name, cache, detach):
    def hook(module, inputs):
        if inputs and isinstance(inputs[0], torch.Tensor):
            cache[name] = inputs[0].detach().clone() if detach else inputs[0]

    return hook


def _output_edit_hook(name, edit):
    def hook(module, inputs, output):
        first = output[0] if isinstance(output, tuple) else output
        if not isinstance(first, torch.Tensor):
            raise TypeError(f"Cannot edit {name!r}: it outputs {type(first).__name__}, not a tensor.")
        edited = edit(first)
        return (edited, *output[1:]) if isinstance(output, tuple) else edited

    return hook


def _input_edit_hook(name, edit):
    def hook(module, inputs):
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            raise TypeError(f"Cannot edit the input of {name!r}: it is not called with a positional tensor.")
        return (edit(inputs[0]), *inputs[1:])

    return hook


def _patch_hook(value):
    def hook(module, inputs, output):
        if isinstance(output, tuple):
            return (value, *output[1:])
        return value

    return hook
