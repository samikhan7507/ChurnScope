"""ChurnScope: customer churn prediction core (data, features, training, serving)."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import yaml

__version__ = "2.0.0"

BACKEND_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Load YAML config. Relative paths inside it resolve against the backend root."""
    cfg_path = Path(path or os.getenv("CONFIG_PATH", BACKEND_ROOT / "config" / "config.yaml"))
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)
    # Container / deployment overrides (state lives on a volume, not in the image)
    if os.getenv("MODEL_DIR"):
        cfg["paths"]["model_dir"] = os.environ["MODEL_DIR"]
        cfg["paths"]["registry"] = str(Path(os.environ["MODEL_DIR"]) / "registry.json")
    if os.getenv("DATA_PATH"):
        cfg["data"]["raw_path"] = os.environ["DATA_PATH"]
    return cfg


def resolve(path: str | os.PathLike) -> Path:
    """Resolve a config path against the backend root (absolute paths pass through)."""
    p = Path(path)
    return p if p.is_absolute() else BACKEND_ROOT / p


def get_logger(name: str) -> logging.Logger:
    """Console logging only: no file handlers at import time (avoids container permission errors)."""
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)
