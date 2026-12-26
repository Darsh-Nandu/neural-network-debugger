"""
NNDbg — interpretability and debugging for PyTorch and Hugging Face models.

Everything starts from ``Inspector``, which gives access to the analysis
modules (lens, patching, steering, probing, attribution, sparse autoencoders,
...), to live edits, and to training models of your own.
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
