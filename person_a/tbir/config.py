"""YAML configuration loading with inheritance (`base:`) and CLI overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml

DEFAULTS: Dict[str, Any] = {
    "seed": 42,
    "output_root": "runs",
    "setting": "",
    "data": {
        "root": None,
        "karpathy_json": None,
        "max_images": None,  # limit every split (for quick debugging)
        "sample_mode": "all_pairs",  # or "random_caption"
    },
    "model": {},
    "loss": {"name": "infonce"},
    "train": {
        "epochs": 5,
        "batch_size": 128,
        "eval_batch_size": 256,
        "lr": 1e-5,
        "weight_decay": 0.1,
        "warmup_ratio": 0.05,
        "grad_clip": 1.0,
        "num_workers": 2,
        "amp": True,
        "save_last": True,
        "resume": True,
    },
}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `override` into a copy of `base`."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load_with_base(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    base = data.pop("base", None)
    if base:
        parent = _load_with_base((path.parent / base).resolve())
        data = deep_merge(parent, data)
    return data


def set_by_dotted_key(cfg: Dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    node = cfg
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def load_config(path: str, overrides: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Load a YAML config, apply defaults and `key.sub=value` overrides."""
    cfg = deep_merge(DEFAULTS, _load_with_base(Path(path)))
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got '{item}'")
        key, raw = item.split("=", 1)
        set_by_dotted_key(cfg, key.strip(), yaml.safe_load(raw))
    _validate(cfg)
    return cfg


def _validate(cfg: Dict[str, Any]) -> None:
    for key in ("experiment_name",):
        if not cfg.get(key):
            raise ValueError(f"Config is missing '{key}'.")
    if not cfg["data"].get("name"):
        raise ValueError("Config is missing 'data.name'.")
    if not cfg["model"].get("name"):
        raise ValueError("Config is missing 'model.name'.")
    if cfg["data"]["sample_mode"] not in ("all_pairs", "random_caption"):
        raise ValueError("data.sample_mode must be 'all_pairs' or 'random_caption'.")


def save_config(cfg: Dict[str, Any], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
