"""Configuration loading utilities for OncoVision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path("configs/train_config.yaml")


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to a YAML configuration file.

    Returns:
        Parsed configuration as a dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the config file is empty or does not contain a mapping.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if config is None:
        raise ValueError(f"Configuration file is empty: {path}")
    if not isinstance(config, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")

    return config


def get_nested_config(config: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Read a nested configuration value by key path.

    Args:
        config: Parsed configuration dictionary.
        keys: Ordered key path, for example ("model", "num_classes").

    Returns:
        The nested configuration value.

    Raises:
        KeyError: If any key is missing.
    """
    current: Any = config
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            joined_keys = ".".join(keys)
            raise KeyError(f"Missing required config key: {joined_keys}")
        current = current[key]
    return current
