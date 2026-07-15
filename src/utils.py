from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_output_dirs(output_dir: str | os.PathLike[str]) -> dict[str, Path]:
    root = ensure_dir(output_dir)
    dirs = {
        "root": root,
        "models": ensure_dir(root / "models"),
        "predictions": ensure_dir(root / "predictions"),
        "logs": ensure_dir(root / "logs"),
        "figures": ensure_dir(root / "figures"),
    }
    return dirs


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def get_config(config: Mapping[str, Any], path: str, default: Any = None) -> Any:
    current: Any = config
    for key in path.split("."):
        if not isinstance(current, Mapping) or key not in current:
            return default
        current = current[key]
    return current


def save_json(data: Mapping[str, Any], path: str | os.PathLike[str]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def update_config_from_args(config: dict[str, Any], args: Any) -> dict[str, Any]:
    config = dict(config)
    data_cfg = dict(config.get("data", {}))
    split_cfg = dict(config.get("split", {}))
    lightgbm_cfg = dict(config.get("lightgbm", {}))
    deep_cfg = dict(config.get("deep", {}))
    temporal_cfg = dict(config.get("temporal", {}))

    if getattr(args, "label_col", None):
        data_cfg["label_col"] = args.label_col
    if getattr(args, "seed", None) is not None:
        split_cfg["seed"] = int(args.seed)
        lightgbm_cfg["random_state"] = int(args.seed)
    if getattr(args, "threshold", None) is not None:
        lightgbm_cfg["threshold"] = float(args.threshold)
        deep_cfg["threshold"] = float(args.threshold)

    for arg_name in (
        "batch_size",
        "learning_rate",
        "max_epochs",
        "hidden_dim",
        "embedding_dim",
        "dropout",
        "recurrent_layers",
        "num_workers",
        "device",
    ):
        value = getattr(args, arg_name, None)
        if value is not None:
            deep_cfg[arg_name] = value
    for arg_name in ("num_leaves", "n_estimators", "early_stopping_rounds"):
        value = getattr(args, arg_name, None)
        if value is not None:
            lightgbm_cfg[arg_name] = value
    if getattr(args, "lgb_learning_rate", None) is not None:
        lightgbm_cfg["learning_rate"] = float(args.lgb_learning_rate)
    if getattr(args, "sequence_length", None) is not None:
        temporal_cfg["max_sequence_length"] = int(args.sequence_length)
    if getattr(args, "rebuild_course_cache", False):
        data_cfg["rebuild_course_cache"] = True

    config["data"] = data_cfg
    config["split"] = split_cfg
    config["lightgbm"] = lightgbm_cfg
    config["deep"] = deep_cfg
    config["temporal"] = temporal_cfg
    config["runtime"] = {
        "data_dir": getattr(args, "data_dir", "data/raw"),
        "output_dir": getattr(args, "output_dir", "outputs"),
    }
    return config
