"""ActivationModel — the base class of everything trained on activations."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from nndbg.core.interventions import Intervention

_TYPES: dict[str, type[ActivationModel]] = {}


class ActivationModel(nn.Module):
    """A model trained on activations ``x`` (and a target ``y``).

    Implement :meth:`training_loss`; the rest is optional::

        class LinearMap(nndbg.ActivationModel):
            def __init__(self, dim):
                super().__init__(dim=dim)            # saved with the weights
                self.linear = nn.Linear(dim, dim)

            def training_loss(self, x, y):
                loss = (self.linear(x) - y).pow(2).mean()
                return loss, {"mse": loss}

        model = inspector.fit(LinearMap(768), texts, layer="h.3", target_layer="h.9")
        model.save("map.pt")
        model = LinearMap.load("map.pt")

    ``y`` equals ``x`` unless a ``target_layer`` is given. Keyword arguments
    given to ``super().__init__`` must be the ones needed to construct the
    class again; :meth:`load` does so.

    To use the model inside the network with ``inspector.attach``, define:

    - ``forward(x)``: the prediction of ``y``. Enough for ``mode="replace"``.
    - ``encode(x)`` and ``decode(features)``: makes the features a layer that
      every analysis can read and edit.

    Attributes:
        read: layer the inputs come from (set by training).
        write: layer the targets come from (set by training).
        history: training metrics, one dict per logged step.
        progress: fraction of training completed, for schedules in the loss.
        skip_first: positions at the start of a sequence the model was not
            trained on. It leaves them alone when used in the network.
    """

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        _TYPES[cls.__name__] = cls

    def __init__(self, **hparams) -> None:
        super().__init__()
        self.hparams = hparams
        self.read: str | None = None
        self.write: str | None = None
        self.pooling: str = "tokens"
        self.skip_first = 0
        self.history: list[dict[str, float]] = []
        self.progress = 1.0
        self.rows_seen: int | None = None  # rows in one pass over the training data

    def setup(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Called once before training with a sample of the data, e.g. to
        measure its scale or initialize a bias."""

    def training_loss(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Return the loss of a batch and a dict of metrics to log."""
        raise NotImplementedError

    def after_backward(self) -> None:
        """Called between ``backward()`` and the optimizer step."""

    def after_step(self) -> None:
        """Called after each optimizer step, e.g. to enforce a constraint."""

    # ------------------------------------------------------------------
    # Inside the network
    # ------------------------------------------------------------------
    @property
    def has_features(self) -> bool:
        return hasattr(self, "encode") and hasattr(self, "decode")

    def features_of(self, x: torch.Tensor) -> torch.Tensor:
        """Features of a layer's activations, zero at skipped positions."""
        features = self.encode(x)
        skip = self._skipped(x)
        if skip:
            features = features.clone()
            features[:, :skip] = 0
        return features

    def _skipped(self, x: torch.Tensor) -> int:
        # While generating with a cache, x holds only new tokens: skip nothing.
        return self.skip_first if x.dim() == 3 and x.shape[1] > self.skip_first else 0

    def splice(self) -> dict[str, list]:
        """Edits for ``inspector.intervene`` that put this model's output in
        place of the network's own activation."""

        def output(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return self.decode(self.features_of(x)) if self.has_features else self(x)

        return self._wire(output)

    def feature_edits(self, edit) -> dict[str, list]:
        """Edits that apply ``edit(features) -> features`` in the network.

        Only the *change* in features is written back. What the model fails to
        reconstruct stays as it was, so an edit that changes nothing leaves
        the network exactly as before.
        """
        if not self.has_features:
            raise TypeError(f"{type(self).__name__} has no features to edit: define encode() and decode().")

        def change(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            before = self.features_of(x)
            after = edit(before)
            # Detached, so that gradients with respect to the features are
            # those of their effect on the network.
            return y + (self.decode(after) - self.decode(before.detach())).to(y)

        return self._wire(change)

    def _wire(self, change) -> dict[str, list]:
        """Edits that set ``write`` to ``change(read, write)``."""
        self._need_layer()
        module, target = self.read.removesuffix("::input"), self.write.removesuffix("::input")
        reads = "input" if module != self.read else "output"
        writes = "input" if target != self.write else "output"

        if self.read == self.write:
            source = None
            edits: dict[str, list] = {}
        else:
            source = _Remember(reads)
            edits = {module: [source]}

        def apply(y: torch.Tensor) -> torch.Tensor:
            x = y if source is None else source.value
            new = change(x, y).to(y.dtype)
            skip = self._skipped(y)
            return torch.cat([y[:, :skip], new[:, skip:]], dim=1) if skip else new

        edits.setdefault(target, []).append(_Function(apply, writes))
        return edits

    def _need_layer(self) -> None:
        if self.read is None or self.write is None:
            raise RuntimeError(
                "This model does not know its layer yet. Train it, or attach it with "
                "inspector.attach(model, layer=...)."
            )

    @property
    def loss_history(self) -> list[float]:
        return [row["loss"] for row in self.history]

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        """Save the weights and everything needed to load them again."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": type(self).__name__,
            "hparams": self.hparams,
            "state": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "read": self.read,
            "write": self.write,
            "pooling": self.pooling if isinstance(self.pooling, str) else "custom",
            "skip_first": self.skip_first,
            "history": self.history,
        }
        partial = path.with_name(path.name + ".partial")  # never leave a half-written model
        torch.save(payload, partial)
        partial.replace(path)
        return path

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> ActivationModel:
        """Load a model saved by :meth:`save`.

        ``ActivationModel.load`` finds the right class by name; a class of your
        own must be defined or imported first.
        """
        payload = torch.load(Path(path), map_location=device, weights_only=True)
        kind = _TYPES.get(payload["type"])
        if kind is None:
            raise ValueError(f"{path} holds a {payload['type']!r}. Import the module that defines it first.")
        if not issubclass(kind, cls):
            raise ValueError(f"{path} holds a {payload['type']}, not a {cls.__name__}.")
        model = kind(**payload["hparams"])
        model.load_state_dict(payload["state"])
        for name in ("read", "write", "pooling", "skip_first", "history"):
            setattr(model, name, payload[name])
        return model.to(device).eval()


class _Remember(Intervention):
    """Changes nothing; keeps the activation for a later edit."""

    def __init__(self, where: str) -> None:
        super().__init__(where=where)
        self.value: torch.Tensor | None = None

    def __call__(self, x):
        self.value = x
        return x


class _Function(Intervention):
    """A plain function applied to a module's input or output."""

    def __init__(self, function, where: str) -> None:
        super().__init__(where=where)
        self.function = function

    def __call__(self, x):
        return self.function(x)
