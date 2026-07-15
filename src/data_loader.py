from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pandas as pd


ENCODINGS = ("utf-8-sig", "utf-8", "gbk", "gb18030")


def load_csv_auto_encoding(path: str | Path, nrows: int | None = None, **kwargs: Any) -> pd.DataFrame:
    path = Path(path)
    last_error: Exception | None = None
    for encoding in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=encoding, nrows=nrows, **kwargs)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeError(f"无法使用常见中文编码读取 {path}；最后错误：{last_error}")


def iter_csv_auto_encoding(
    path: str | Path,
    chunksize: int,
    **kwargs: Any,
) -> Iterator[pd.DataFrame]:
    path = Path(path)
    last_error: Exception | None = None
    for encoding in ENCODINGS:
        try:
            reader = pd.read_csv(path, encoding=encoding, chunksize=chunksize, **kwargs)
            first = next(reader)
            yield first
            yield from reader
            return
        except StopIteration:
            return
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeError(f"无法使用常见中文编码分块读取 {path}；最后错误：{last_error}")


def _require_file(data_dir: Path, filename: str, role: str) -> Path:
    path = data_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"未找到{role}文件：{path}。请检查配置中的文件名。")
    return path


def _normalize_key_columns(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    df = df.copy()
    if id_col in df.columns:
        df[id_col] = df[id_col].astype("string").str.strip()
    if "学期" in df.columns:
        df["学期"] = df["学期"].astype("string").str.strip()
    for col in ("分部代码", "单位代码", "课程代码"):
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()
    return df


def _ensure_unique_labels(labels: pd.DataFrame, id_col: str, label_col: str) -> pd.DataFrame:
    if id_col not in labels.columns or label_col not in labels.columns:
        raise KeyError(f"标签文件必须包含字段：{id_col}、{label_col}")
    conflicts = labels.groupby(id_col, dropna=False)[label_col].nunique(dropna=False)
    if (conflicts > 1).any():
        examples = conflicts[conflicts > 1].index.astype(str).tolist()[:10]
        raise ValueError(f"标签文件存在同一学号的冲突标签，示例：{examples}")
    return labels.drop_duplicates(id_col, keep="first").reset_index(drop=True)


def load_training_data(
    data_dir: str | Path,
    config: dict[str, Any],
    debug_rows: int | None = None,
) -> dict[str, Any]:
    """加载当前可用版本：学生信息、学期行为、标签和课程元数据路径。"""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"数据目录不存在：{data_dir}")

    data_cfg = config.get("data", {})
    id_col = data_cfg.get("id_col", "学号")
    label_col = data_cfg.get("label_col", "是否辍学")
    student_path = _require_file(
        data_dir,
        data_cfg.get("student_info_file", "filltered/筛选后学生基本信息_带标签.csv"),
        "筛选后学生基本信息",
    )
    behavior_path = _require_file(
        data_dir,
        data_cfg.get("behavior_file", "filltered/筛选后学生行为数据_带标签.csv"),
        "筛选后学生行为",
    )
    label_path = _require_file(
        data_dir,
        data_cfg.get("label_file", "filltered/筛选后样本标签.csv"),
        "筛选后标签",
    )
    course_path = _require_file(
        data_dir,
        data_cfg.get("course_file", "各分部开设课程及学分.csv"),
        "课程元数据",
    )

    print(f"读取筛选后学生信息：{student_path}")
    student_info = _normalize_key_columns(
        load_csv_auto_encoding(student_path, nrows=debug_rows, dtype={id_col: str}), id_col
    )
    if id_col not in student_info.columns:
        raise KeyError(f"学生基本信息缺少字段：{id_col}")
    if student_info[id_col].isna().any() or student_info[id_col].duplicated().any():
        raise ValueError("筛选后学生基本信息必须保证学号非空且每名学生仅一行")

    print(f"读取筛选后学生行为：{behavior_path}")
    behavior = _normalize_key_columns(
        load_csv_auto_encoding(behavior_path, dtype={id_col: str, "学期": str}), id_col
    )
    required_behavior = {id_col, "学期"}
    missing_behavior = sorted(required_behavior - set(behavior.columns))
    if missing_behavior:
        raise KeyError(f"学生行为数据缺少字段：{missing_behavior}")
    selected_ids = set(student_info[id_col].astype(str))
    behavior = behavior[behavior[id_col].astype(str).isin(selected_ids)].copy()
    missing_behavior_ids = selected_ids - set(behavior[id_col].astype(str))
    if missing_behavior_ids:
        raise ValueError(f"有 {len(missing_behavior_ids)} 名筛选学生没有任何行为记录")

    print(f"读取筛选后标签：{label_path}")
    labels = _normalize_key_columns(load_csv_auto_encoding(label_path, dtype={id_col: str}), id_col)
    labels = _ensure_unique_labels(labels, id_col, label_col)
    labels = labels[labels[id_col].astype(str).isin(selected_ids)].copy()
    missing_label_ids = selected_ids - set(labels[id_col].astype(str))
    if missing_label_ids:
        raise ValueError(f"标签表缺少 {len(missing_label_ids)} 名筛选学生")

    return {
        "student_info": student_info,
        "behavior": behavior,
        "labels": labels,
        "course_path": course_path,
    }


# 保留旧函数名，避免已有外部调用立即失效。
load_raw_data = load_training_data
