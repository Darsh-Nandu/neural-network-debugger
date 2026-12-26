"""Plane registry — how analysis planes, built-in or yours, reach the Inspector."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import entry_points


@dataclass(frozen=True)
class Plane:
    name: str
    description: str
    factory: Callable | str  # a callable taking the Inspector, or "module:attr"

    def create(self, inspector):
        factory = self.factory
        if isinstance(factory, str):
            module, attr = factory.split(":")
            factory = getattr(import_module(module), attr)
        return factory(inspector)


def _builtin(name: str, attr: str, description: str) -> Plane:
    return Plane(name, description, f"nndbg.analysis.{name}.base:{attr}")


_PLANES: dict[str, Plane] = {
    p.name: p
    for p in (
        _builtin("lens", "LensAnalyzer", "What does each layer predict so far? - logit lens, Jacobian lens"),
        _builtin("probing", "ProbingAnalyzer", "Where is concept X encoded? - linear/SVM/MLP probes per layer"),
        _builtin("attribution", "AttributionAnalyzer", "Which inputs caused this output? - saliency / GxI / SmoothGrad / IG / GradCAM"),
        _builtin("attention", "AttentionAnalyzer", "What does each head attend to? - per-head heatmaps, rollout, entropy"),
        _builtin("patching", "PatchingAnalyzer", "What causally produces a behaviour? - layers, heads, ablation, attribution patching"),
        _builtin("steering", "SteeringAnalyzer", "Can I push the model towards a behaviour? - contrastive steering vectors"),
        _builtin("sae", "SAEAnalyzer", "What features does this layer use? - train sparse autoencoders and transcoders"),
        _builtin("latent", "LatentAnalyzer", "Where do activations sit in a compressed latent space? - VAE + anomaly"),
        _builtin("geometry", "GeometryAnalyzer", "How similar are layers to each other? - linear CKA, PCA, UMAP"),
        _builtin("neurons", "NeuronAnalyzer", "What is each neuron doing? - dead neurons, top examples, kurtosis"),
        _builtin("erasure", "ErasureAnalyzer", "Remove a concept from representations - LEACE, INLP"),
    )
}
_BUILTIN = frozenset(_PLANES)
_plugins_loaded = False


def register_plane(name: str, factory: Callable | str, description: str = "") -> None:
    """Add a plane, reachable as ``inspector.<name>``.

    ``factory`` is called with the Inspector on first use; an analyzer class
    whose ``__init__`` takes an Inspector works as is. Packages can register
    planes without being imported through the ``nndbg.planes`` entry point.
    """
    from nndbg.inspector import Inspector

    if not name.isidentifier() or name.startswith("_"):
        raise ValueError(f"Plane name must be a public Python identifier, got {name!r}")
    if name in _BUILTIN or hasattr(Inspector, name):
        raise ValueError(f"{name!r} is already used by NNDbg. Choose another name.")
    _PLANES[name] = Plane(name, description, factory)


def unregister_plane(name: str) -> None:
    if name in _BUILTIN:
        raise ValueError(f"{name!r} is a built-in plane.")
    _PLANES.pop(name, None)


def planes() -> dict[str, Plane]:
    """Every available plane, including those from installed plugins."""
    global _plugins_loaded
    if not _plugins_loaded:
        _plugins_loaded = True
        for entry in entry_points(group="nndbg.planes"):
            if entry.name not in _PLANES:
                register_plane(entry.name, entry.value, f"plugin: {entry.value}")
    return dict(_PLANES)
