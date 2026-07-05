"""Config loading helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import EvalConfig


def _load_mapping(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        return json.loads(text)

    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Loading YAML configs requires PyYAML. Install it in the active environment "
                "or pass a JSON config file."
            ) from exc
        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ValueError(f"Config file {path} must contain a mapping at the top level.")
        return data

    raise ValueError(f"Unsupported config suffix for {path}; expected .yaml, .yml, or .json.")


def load_eval_config(path: str | Path) -> EvalConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    return EvalConfig.from_dict(_load_mapping(config_path))
