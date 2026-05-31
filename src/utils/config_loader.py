"""
src/utils/config_loader.py
==========================
Centralized configuration management.
Loads YAML config and provides typed access throughout the pipeline.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from loguru import logger


# ── Resolve project root regardless of where the script is called from ──────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load YAML configuration file and return as a nested dict.

    Args:
        config_path: Optional path override. Defaults to config/config.yaml.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If config file does not exist.
        yaml.YAMLError: If config file is malformed.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    logger.info(f"Configuration loaded from: {path}")
    return config


def get_nested(config: Dict, *keys: str, default: Any = None) -> Any:
    """
    Safely retrieve a nested config value using dot-path keys.

    Example:
        get_nested(cfg, "detection", "confidence_threshold", default=0.5)

    Args:
        config: The config dictionary.
        *keys: Sequence of keys forming the nested path.
        default: Value returned if path does not exist.

    Returns:
        The value at the nested path, or default.
    """
    result = config
    for key in keys:
        if isinstance(result, dict):
            result = result.get(key, default)
        else:
            return default
    return result


def ensure_output_dirs(config: Dict[str, Any]) -> None:
    """
    Create all output directories defined in config['paths'] if they don't exist.

    Args:
        config: Loaded configuration dictionary.
    """
    paths_cfg = config.get("paths", {})
    for key, rel_path in paths_cfg.items():
        abs_path = PROJECT_ROOT / rel_path
        abs_path.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Ensured directory: {abs_path}")
    logger.info("All output directories are ready.")


def resolve_path(config: Dict[str, Any], *path_keys: str) -> Path:
    """
    Resolve a path from config relative to the project root.

    Args:
        config: Loaded configuration dictionary.
        *path_keys: Keys to navigate config['paths'].

    Returns:
        Absolute Path object.
    """
    rel = get_nested(config, "paths", *path_keys, default="outputs")
    return PROJECT_ROOT / rel
