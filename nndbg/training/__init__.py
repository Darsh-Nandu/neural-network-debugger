"""Train your own models on a network's activations.

Sparse autoencoders and transcoders are built in (``inspector.sae``). For any
other kind of model, subclass :class:`ActivationModel` and call
``inspector.fit(model, dataset, layer=...)``: activation collection, shuffling,
schedules, progress, checkpoints and saving are taken care of.
"""
from nndbg.training.data import ActivationStream
from nndbg.training.model import ActivationModel
from nndbg.training.trainer import TrainConfig, fit

__all__ = ["ActivationModel", "ActivationStream", "TrainConfig", "fit"]
