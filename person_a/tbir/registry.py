"""Name -> class registries so that experiments are selected from YAML configs.

Every team member registers their own datasets, models and losses here with a
decorator; the training/evaluation scripts never need to be edited.
"""
from __future__ import annotations

from typing import Callable, Dict, List, TypeVar

T = TypeVar("T")


class Registry:
    """A small string -> class mapping with helpful error messages."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: Dict[str, type] = {}

    def register(self, name: str) -> Callable[[T], T]:
        def decorator(cls: T) -> T:
            if name in self._items:
                raise KeyError(f"{self.kind} '{name}' is already registered.")
            self._items[name] = cls  # type: ignore[assignment]
            return cls

        return decorator

    def get(self, name: str) -> type:
        if name not in self._items:
            raise KeyError(
                f"Unknown {self.kind} '{name}'. Available: {self.names()}"
            )
        return self._items[name]

    def names(self) -> List[str]:
        return sorted(self._items)


DATASETS = Registry("dataset")
MODELS = Registry("model")
LOSSES = Registry("loss")
