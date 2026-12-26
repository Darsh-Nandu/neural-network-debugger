"""Result — the base class of everything a plane returns."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import torch

_TYPES: dict[str, type[Result]] = {}


class Result:
    """Adds saving, loading and ``to_dict`` to a result dataclass.

    Subclasses register themselves by class name, so results of your own
    planes round-trip through :func:`load_result` as well.
    """

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        _TYPES[cls.__name__] = cls

    def to_dict(self) -> dict[str, Any]:
        """Fields as plain Python values (tensors become nested lists)."""
        return {f.name: _plain(getattr(self, f.name)) for f in dataclasses.fields(self)}

    def save(self, path: str | Path) -> Path:
        """Write to ``path``: ``.json`` (readable) or ``.pt`` (compact)."""
        from nndbg._version import __version__

        path = Path(path)
        payload = {"nndbg_version": __version__, "type": type(self).__name__}
        values = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        if path.suffix == ".json":
            payload["fields"] = {k: _encode(v) for k, v in values.items()}
            path.write_text(json.dumps(payload, indent=1) + "\n")
        elif path.suffix == ".pt":
            torch.save({**payload, "fields": values}, path)
        else:
            raise ValueError(f"Results are saved as .json or .pt, got {path.name!r}")
        return path


def load_result(path: str | Path) -> Result:
    """Load a result written by :meth:`Result.save`."""
    path = Path(path)
    if path.suffix == ".json":
        payload = json.loads(path.read_text())
        fields = {k: _decode(v) for k, v in payload["fields"].items()}
    else:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        fields = payload["fields"]
    name = payload["type"]
    if name not in _TYPES:
        import nndbg.analysis.all_results  # noqa: F401  (registers the built-in types)
    if name not in _TYPES:
        raise ValueError(f"Unknown result type {name!r}. Import the plugin that defines it first.")
    return _TYPES[name](**fields)


def _plain(value):
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _encode(value):
    if isinstance(value, torch.Tensor):
        return {"__tensor__": value.tolist(), "dtype": str(value.dtype).removeprefix("torch.")}
    if isinstance(value, dict):
        return {"__dict__": [[_encode(k), _encode(v)] for k, v in value.items()]}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    if hasattr(value, "item"):  # numpy scalars
        return value.item()
    return value


def _decode(value):
    if isinstance(value, dict):
        if "__tensor__" in value:
            return torch.tensor(value["__tensor__"], dtype=getattr(torch, value["dtype"]))
        return {_decode(k): _decode(v) for k, v in value["__dict__"]}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    return value
