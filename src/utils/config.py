"""YAML configuration loading."""
from pathlib import Path
from typing import Any
import yaml


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load a YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)
