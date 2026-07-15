from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


ENCODINGS = ("utf-8-sig", "utf-8", "gbk", "gb18030")


def load_csv_auto_encoding(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """
    Try common Chinese CSV encodings and return a pandas DataFrame.

    """
    path = Path(path)
    last_error: Exception | None = None
    for encoding in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=encoding, **kwargs)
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


def _normalize_id(df: pd.DataFrame | None, id_col: str) -> pd.DataFrame | None:
    if df is None:
        return None
    if id_col not in df.columns:
        raise KeyError(f"未找到主键字段：{id_col}。当前字段：{list(df.columns)}")
    df = df.copy()
    df[id_col] = df[id_col].astype(str).str.strip()
    return df


def load_raw_data(data_dir: str | Path, config: dict[str, Any]):
    """
    Load student info, behavior, grade, and optional labels CSV files.

    Returns:
        student_info_df, behavior_df, grade_df, labels_df
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"原始数据目录不存在：{data_dir}")

    data_cfg = config.get("data", {})
    id_col = data_cfg.get("id_col", "学号")
    student_path = _require_file(data_dir, data_cfg.get("student_info_file", "学生基本信息.csv"), "学生基本信息")
    behavior_path = _require_file(data_dir, data_cfg.get("behavior_file", "25秋学生行为统计.csv"), "学生行为统计")
    grade_path = _require_file(data_dir, data_cfg.get("grade_file", "25秋期末成绩.csv"), "期末成绩")

    print(f"读取学生基本信息：{student_path}")
    student_info_df = load_csv_auto_encoding(student_path, dtype={id_col: str})
    print(f"读取学生行为统计：{behavior_path}")
    behavior_df = load_csv_auto_encoding(behavior_path, dtype={id_col: str})
    print(f"读取期末成绩：{grade_path}")
    grade_df = load_csv_auto_encoding(grade_path, dtype={id_col: str})

    label_file = data_cfg.get("label_file", "labels.csv")
    labels_path = data_dir / label_file
    labels_df = None
    if labels_path.exists():
        print(f"读取标签文件：{labels_path}")
        labels_df = load_csv_auto_encoding(labels_path, dtype={id_col: str})
    else:
        print(f"未找到可选标签文件：{labels_path}，将尝试使用学生基本信息中的标签字段。")

    return (
        _normalize_id(student_info_df, id_col),
        _normalize_id(behavior_df, id_col),
        _normalize_id(grade_df, id_col),
        _normalize_id(labels_df, id_col),
    )
