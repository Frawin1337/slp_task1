"""Utility functions for experiment pipeline."""

from __future__ import annotations

import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Ensure deterministic behavior (may slow down training)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def snapshot_code(src_dir: Path, dest_dir: Path) -> None:
    """Copy all Python files from src/ to code_snapshot/."""
    src_dir = Path(src_dir)
    dest_dir = Path(dest_dir)

    # Create destination directory
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Copy all .py files
    for py_file in src_dir.glob("*.py"):
        shutil.copy2(py_file, dest_dir / py_file.name)

    print(f"Code snapshot saved to {dest_dir}")


def create_run_dir(base_dir: Path, label: Optional[str] = None) -> Path:
    """Create experiment run directory with timestamp."""
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    # Generate timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create run directory name
    if label:
        run_name = f"{timestamp}_{label}"
    else:
        run_name = timestamp

    run_dir = base_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    (run_dir / "model").mkdir(exist_ok=True)
    (run_dir / "eval").mkdir(exist_ok=True)
    (run_dir / "code_snapshot").mkdir(exist_ok=True)

    return run_dir


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load and validate YAML config file."""
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Basic validation
    # Check if this is a full pipeline config (has "models" key, with or without "pipeline")
    is_full_pipeline = "models" in config
    
    if is_full_pipeline:
        # Full pipeline config requires: models, data
        # "pipeline" key is optional (old format) vs "ensemble" key (new format)
        required_keys = ["models", "data"]
    else:
        # Single model config requires: model, data, training
        required_keys = ["model", "data", "training"]
    
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required config key: {key}")

    return config


def save_config(config: Dict[str, Any], save_path: Path) -> None:
    """Save config to YAML file."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

