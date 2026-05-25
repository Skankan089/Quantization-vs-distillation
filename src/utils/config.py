from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any, Dict

from omegaconf import OmegaConf


def apply_config_file(args: Namespace) -> Namespace:
    config_path = getattr(args, "config", None)
    if not config_path:
        return args

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(config, dict):
        raise ValueError("Config file must be a mapping/dictionary")

    _apply_mapping(args, config)
    return args


def _apply_mapping(args: Namespace, values: Dict[str, Any]) -> None:
    for key, value in values.items():
        if key == "distillation" and isinstance(value, dict):
            # Flatten nested distillation settings into CLI args.
            for nested_key, nested_value in value.items():
                if hasattr(args, nested_key) and getattr(args, nested_key) is None:
                    setattr(args, nested_key, nested_value)
            continue

        if hasattr(args, key) and getattr(args, key) is None:
            setattr(args, key, value)


def set_default_if_none(args: Namespace, key: str, value: Any) -> None:
    if getattr(args, key) is None:
        setattr(args, key, value)
