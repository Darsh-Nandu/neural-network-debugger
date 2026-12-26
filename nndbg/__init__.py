"""
NNDbg — A diagnostic toolkit for neural networks.

Built around a single entrypoint, ``Inspector``, exposing focused analysis
planes (lenses, probing, attribution, attention, activation patching,
steering, sparse autoencoders, ...) for PyTorch and HuggingFace models.
"""

from nndbg._version import __version__
from nndbg.core import (
    Add,
    Architecture,
    InspectorConfig,
    Intervention,
    Project,
    Replace,
    Result,
    Scale,
    Zero,
    load_result,
    register_architecture,
    register_metric,
    register_plane,
)
from nndbg.inspector import Inspector
from nndbg.training import ActivationModel, TrainConfig
from nndbg.utils.logging import is_verbose, set_verbose

__all__ = [
    "Inspector", "InspectorConfig", "Architecture", "__version__",
    "Intervention", "Add", "Project", "Replace", "Scale", "Zero",
    "Result", "load_result",
    "ActivationModel", "TrainConfig",
    "register_architecture", "register_metric", "register_plane",
    "set_verbose", "is_verbose",
]
