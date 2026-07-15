from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


ENCODINGS = ("utf-8-sig", "utf-8", "gbk", "gb18030")


def load_csv_auto_encoding(path: str | Path, nrows: int | None = None, **kwargs: Any) -> pd.DataFrame:
    """
    Try common Chinese CSV encodings and return a pandas DataFrame.

    nrows is supported for quick debug runs.
    """
    path = Path(path)
    last_error: Exception | None = None
    for encoding in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=encoding, nrows=nrows, **kwargs)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"Unable to read {path} with encodings: {', '.join(ENCODINGS)}; last error: {last_error}",
    )


def _require_file(data_dir: Path, filename: str, role: str) -> Path:
    path = data_dir / filename
    if not path.exists():
        available = ", ".join(p.name for p in data_dir.glob("*.csv"))
        raise FileNotFoundError(
            f"未找到{role}文件：{path}。请检查 configs/default.yaml 中的文件名。"
            f"当前目录下 CSV：{available or '无'}"
        )
    return path


def _normalize_key_columns(df: pd.DataFrame | None, id_col: str) -> pd.DataFrame | None:
    if df is None:
        return None
    df = df.copy()
    if id_col in df.columns:
        df[id_col] = df[id_col].astype(str).str.strip()
    if "课程代码" in df.columns:
        df["课程代码"] = df["课程代码"].astype(str).str.strip()
    if "分部代码" in df.columns:
        df["分部代码"] = df["分部代码"].astype(str).str.strip()
    if "单位代码" in df.columns:
        df["单位代码"] = df["单位代码"].astype(str).str.strip()
    return df


def load_raw_data(data_dir: str | Path, config: dict[str, Any], debug_rows: int | None = None) -> dict[str, pd.DataFrame | None]:
    """
    Load all raw data files.

    Returns:
        dict with student_info, behavior, grades, credits, transfer,
        discipline, live, courses, and optional labels.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"原始数据目录不存在：{data_dir}")

    data_cfg = config.get("data", {})
    id_col = data_cfg.get("id_col", "学号")
    required_files = {
        "student_info": ("student_info_file", "学生基本信息.csv", "学生基本信息"),
        "behavior": ("behavior_file", "25秋学生行为统计.csv", "学生行为统计"),
        "grades": ("grade_file", "25秋期末成绩.csv", "期末成绩"),
        "credits": ("credit_file", "学分相关数据.csv", "学分相关数据"),
        "transfer": ("transfer_file", "转学转专业相关数据.csv", "转学转专业相关数据"),
        "discipline": ("discipline_file", "违纪相关.csv", "违纪相关"),
        "live": ("live_file", "直播相关数据.csv", "直播相关数据"),
        "courses": ("course_file", "各分部开设课程及学分.csv", "课程侧信息"),
    }

    raw: dict[str, pd.DataFrame | None] = {}
    for key, (cfg_key, default_name, role) in required_files.items():
        path = _require_file(data_dir, data_cfg.get(cfg_key, default_name), role)
        print(f"读取{role}：{path}")
        raw[key] = _normalize_key_columns(load_csv_auto_encoding(path, nrows=debug_rows, dtype={id_col: str}), id_col)

    label_file = data_cfg.get("label_file", "labels.csv")
    labels_path = data_dir / label_file
    if labels_path.exists():
        print(f"读取标签文件：{labels_path}")
        raw["labels"] = _normalize_key_columns(load_csv_auto_encoding(labels_path, nrows=debug_rows, dtype={id_col: str}), id_col)
    else:
        print(f"未找到可选标签文件：{labels_path}，将尝试使用学生基本信息中的标签字段。")
        raw["labels"] = None

    return raw
