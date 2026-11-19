from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings while replacing all non-mapping values."""
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_experiment(path: str | Path) -> dict[str, Any]:
    """Load an experiment and recursively merge its component YAML files."""
    path = Path(path).resolve()
    experiment = read_yaml(path)
    components = experiment.pop("components", [])
    config: dict[str, Any] = {}
    for component in components:
        config = deep_merge(config, read_yaml(path.parent / component))
    return deep_merge(config, experiment)


def set_by_dotted_key(config: dict[str, Any], key: str, value: Any) -> None:
    target = config
    parts = key.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply CLI values of the form ``section.key=value`` using YAML parsing."""
    config = deepcopy(config)
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid override '{override}'; expected key=value")
        key, raw_value = override.split("=", 1)
        set_by_dotted_key(config, key, yaml.safe_load(raw_value))
    return config


def dump_config(config: dict[str, Any], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

