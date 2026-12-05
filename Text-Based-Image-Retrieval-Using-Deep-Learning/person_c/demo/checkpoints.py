"""Dataset-specific checkpoint routing, independent of GPU libraries."""
from pathlib import Path

class CheckpointRouter:
    def __init__(self, root=None, zero_shot=False):
        if not zero_shot and root is None:
            raise ValueError("Supply --checkpoint-root or explicitly select --zero-shot")
        self.root = Path(root) if root is not None else None
        self.zero_shot = zero_shot
        self.active = None

    def path(self, dataset):
        if dataset not in ("cub200", "flowers102"):
            raise ValueError(f"Unsupported dataset: {dataset}")
        if self.zero_shot:
            return None
        path = self.root / dataset / "best.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing trained weights: {path}")
        return path

    def activate(self, dataset, loader):
        path = self.path(dataset)
        if self.active != dataset:
            # A failed load must never leave a possibly mixed model marked active.
            self.active = None
            if path is not None:
                loader(path)
            self.active = dataset
