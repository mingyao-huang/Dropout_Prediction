from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils import ensure_dir, get_config


ID_COL = "学号"

STATIC_CATEGORICAL_COLUMNS = [
    "分部代码",
    "分部名称",
    "学院代码",
    "学院名称",
    "性别",
    "专业名称",
    "学生类别",
    "专业层次",
    "学科门类",
    "民族",
    "籍贯",
    "家庭住址",
    "政治面貌",
    "文化程度",
    "毕业学校",
    "毕业专业",
    "原门类",
    "班级信息",
]

HIGH_CARDINALITY_COLUMNS = ["家庭住址", "毕业学校", "毕业专业", "专业名称", "班级信息"]

BEHAVIOR_NUMERIC_COLUMNS = [
    "在线天数",
    "学生课程行为总数",
    "学生浏览数据",
    "学生提交形考数",
    "学生被评阅形考数",
    "学生发帖总次数",
    "学生回帖总次数",
    "学生被回帖数",
    "学生访问时长",
]

BEHAVIOR_DERIVED_COLUMNS = [
    "平均每日访问时长",
    "平均每日行为数",
    "浏览占比",
    "形考提交占比",
    "形考评阅占比",
    "论坛互动总数",
    "论坛互动占比",
    "是否零在线",
    "是否零行为",
    "是否零访问时长",
    "是否未提交形考",
]

BEHAVIOR_LOG_COLUMNS = [
    "学生课程行为总数",
    "学生浏览数据",
    "学生提交形考数",
    "学生被评阅形考数",
    "学生发帖总次数",
    "学生回帖总次数",
    "学生被回帖数",
    "学生访问时长",
    "论坛互动总数",
    "平均每日访问时长",
    "平均每日行为数",
]

GRADE_FEATURE_COLUMNS = [
    "修读课程数",
    "有效成绩课程数",
    "平均成绩",
    "最高成绩",
    "最低成绩",
    "成绩标准差",
    "成绩中位数",
    "及格课程数",
    "不及格课程数",
    "及格率",
    "不及格率",
    "零分课程数",
    "零分比例",
    "高分课程数",
    "高分比例",
    "成绩缺失课程数",
    "成绩缺失比例",
    "是否存在零分",
    "是否全部不及格",
    "是否全部及格",
    "是否无成绩记录",
]


def _id_col(config: dict[str, Any]) -> str:
    return get_config(config, "data.id_col", ID_COL)


def _label_col(config: dict[str, Any]) -> str:
    return get_config(config, "data.label_col", "是否辍学")


def _present(columns: list[str], df: pd.DataFrame) -> list[str]:
    return [col for col in columns if col in df.columns]


def _clean_category(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("未知").str.strip().replace({"": "未知"})


def _merge_low_frequency(series: pd.Series, min_count: int) -> pd.Series:
    counts = series.value_counts(dropna=False)
    rare_values = counts[counts < min_count].index
    return series.mask(series.isin(rare_values), "其他")


def _extract_year(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text:
        return np.nan
    match = re.search(r"(19|20)\d{2}", text)
    if match:
        return float(match.group(0))
    match = re.match(r"^(\d{4})(?:\.0)?$", text)
    if match:
        return float(match.group(1))
    return np.nan


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / (denominator + 1)


def normalize_label_series(series: pd.Series, label_col: str) -> pd.Series:
    positive = {"1", "是", "辍学", "退学", "清退", "超期清退", "主动退学", "学籍注销", "true", "yes", "y"}
    negative = {"0", "否", "未辍学", "正常", "在籍", "正常在籍", "正常毕业", "false", "no", "n"}

    def convert(value: Any) -> float:
        if pd.isna(value):
            return np.nan
        if isinstance(value, (int, np.integer)) and value in (0, 1):
            return int(value)
        if isinstance(value, (float, np.floating)) and value in (0.0, 1.0):
            return int(value)
        text = str(value).strip().lower()
        if text in positive:
            return 1
        if text in negative:
            return 0
        return np.nan

    mapped = series.map(convert)
    invalid = mapped.isna() & series.notna()
    if invalid.any():
        examples = series[invalid].astype(str).drop_duplicates().head(10).tolist()
        raise ValueError(f"标签字段 {label_col} 存在无法映射为 0/1 的取值：{examples}。请手动转换后再训练。")
    return mapped.astype("Int64")


def build_student_features(student_info_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    id_col = _id_col(config)
    label_col = _label_col(config)
    min_count = int(get_config(config, "preprocessing.min_category_count", 5))
    current_year = int(get_config(config, "preprocessing.current_year", 2025))

    df = student_info_df.copy()
    if id_col not in df.columns:
        raise KeyError(f"学生基本信息中未找到字段：{id_col}")
    df[id_col] = df[id_col].astype(str).str.strip()

    output = pd.DataFrame({id_col: df[id_col]})
    for col in _present(STATIC_CATEGORICAL_COLUMNS, df):
        cleaned = _clean_category(df[col])
        if col in HIGH_CARDINALITY_COLUMNS:
            cleaned = _merge_low_frequency(cleaned, min_count)
        output[col] = cleaned

    birth_year = df["出生日期"].map(_extract_year) if "出生日期" in df.columns else pd.Series(np.nan, index=df.index)
    age = current_year - birth_year
    output["年龄"] = age.mask((age < 15) | (age > 80), np.nan)

    class_info = df["班级信息"] if "班级信息" in df.columns else pd.Series("", index=df.index)
    enrollment_year = class_info.map(_extract_year)
    output["入学年份"] = enrollment_year
    years = current_year - enrollment_year
    output["已学习年限"] = years.mask((years < 0) | (years > 20), np.nan)

    level = df["专业层次"].astype(str) if "专业层次" in df.columns else pd.Series("", index=df.index)
    output["是否本科"] = level.str.contains("本科", na=False).astype(int)
    output["是否专科"] = (level.str.contains("专科", na=False) | level.str.contains("高职", na=False)).astype(int)

    if label_col in df.columns:
        output[label_col] = normalize_label_series(df[label_col], label_col)
    return output


def build_behavior_features(behavior_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    id_col = _id_col(config)
    use_log1p = bool(get_config(config, "preprocessing.use_log1p", True))
    if id_col not in behavior_df.columns:
        raise KeyError(f"学生行为统计中未找到字段：{id_col}")

    df = behavior_df.copy()
    df[id_col] = df[id_col].astype(str).str.strip()
    for col in _present(BEHAVIOR_NUMERIC_COLUMNS, df):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] < 0, col] = np.nan

    agg_dict: dict[str, str] = {col: "sum" for col in _present(BEHAVIOR_NUMERIC_COLUMNS, df)}
    if "学期" in df.columns:
        agg_dict["学期"] = "first"
    features = df.groupby(id_col, as_index=False).agg(agg_dict)

    for col in BEHAVIOR_NUMERIC_COLUMNS:
        if col not in features.columns:
            features[col] = np.nan

    features["平均每日访问时长"] = _safe_ratio(features["学生访问时长"], features["在线天数"])
    features["平均每日行为数"] = _safe_ratio(features["学生课程行为总数"], features["在线天数"])
    features["浏览占比"] = _safe_ratio(features["学生浏览数据"], features["学生课程行为总数"])
    features["形考提交占比"] = _safe_ratio(features["学生提交形考数"], features["学生课程行为总数"])
    features["形考评阅占比"] = _safe_ratio(features["学生被评阅形考数"], features["学生提交形考数"])
    features["论坛互动总数"] = (
        features["学生发帖总次数"].fillna(0)
        + features["学生回帖总次数"].fillna(0)
        + features["学生被回帖数"].fillna(0)
    )
    features["论坛互动占比"] = _safe_ratio(features["论坛互动总数"], features["学生课程行为总数"])
    features["是否零在线"] = (features["在线天数"].fillna(0) == 0).astype(int)
    features["是否零行为"] = (features["学生课程行为总数"].fillna(0) == 0).astype(int)
    features["是否零访问时长"] = (features["学生访问时长"].fillna(0) == 0).astype(int)
    features["是否未提交形考"] = (features["学生提交形考数"].fillna(0) == 0).astype(int)

    if use_log1p:
        for col in BEHAVIOR_LOG_COLUMNS:
            if col in features.columns:
                features[f"log1p_{col}"] = np.log1p(features[col].clip(lower=0))
    return features


def _grade_group_features(group: pd.DataFrame) -> pd.Series:
    scores = group["成绩_numeric"]
    valid = scores.dropna()
    valid_count = int(valid.shape[0])
    total_count = int(group.shape[0])
    pass_count = int((valid >= 60).sum())
    fail_count = int((valid < 60).sum())
    zero_count = int((valid == 0).sum())
    high_count = int((valid >= 85).sum())
    missing_count = int(scores.isna().sum())

    if valid_count == 0:
        mean = max_score = min_score = std = median = 0.0
    else:
        mean = float(valid.mean())
        max_score = float(valid.max())
        min_score = float(valid.min())
        std = float(valid.std(ddof=0))
        median = float(valid.median())

    return pd.Series(
        {
            "修读课程数": total_count,
            "有效成绩课程数": valid_count,
            "平均成绩": mean,
            "最高成绩": max_score,
            "最低成绩": min_score,
            "成绩标准差": std,
            "成绩中位数": median,
            "及格课程数": pass_count,
            "不及格课程数": fail_count,
            "及格率": pass_count / valid_count if valid_count else 0.0,
            "不及格率": fail_count / valid_count if valid_count else 0.0,
            "零分课程数": zero_count,
            "零分比例": zero_count / valid_count if valid_count else 0.0,
            "高分课程数": high_count,
            "高分比例": high_count / valid_count if valid_count else 0.0,
            "成绩缺失课程数": missing_count,
            "成绩缺失比例": missing_count / total_count if total_count else 0.0,
            "是否存在零分": int(zero_count > 0),
            "是否全部不及格": int(valid_count > 0 and fail_count == valid_count),
            "是否全部及格": int(valid_count > 0 and pass_count == valid_count),
            "是否无成绩记录": 0,
        }
    )


def build_grade_features(grade_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    id_col = _id_col(config)
    if id_col not in grade_df.columns:
        raise KeyError(f"期末成绩中未找到字段：{id_col}")
    if "成绩" not in grade_df.columns:
        raise KeyError("期末成绩中未找到字段：成绩")

    df = grade_df.copy()
    df[id_col] = df[id_col].astype(str).str.strip()
    df["成绩_numeric"] = pd.to_numeric(df["成绩"], errors="coerce")
    df.loc[(df["成绩_numeric"] < 0) | (df["成绩_numeric"] > 100), "成绩_numeric"] = np.nan
    grouped = df.groupby(id_col)
    try:
        features = grouped.apply(_grade_group_features, include_groups=False).reset_index()
    except TypeError:
        features = grouped.apply(_grade_group_features).reset_index()
    return features


def merge_all_features(
    student_features: pd.DataFrame,
    behavior_features: pd.DataFrame,
    grade_features: pd.DataFrame,
    labels_df: pd.DataFrame | None,
    config: dict[str, Any],
) -> pd.DataFrame:
    id_col = _id_col(config)
    label_col = _label_col(config)
    processed_dir = Path(get_config(config, "runtime.processed_dir", "data/processed"))

    df = student_features.copy()
    for frame in (df, behavior_features, grade_features):
        frame[id_col] = frame[id_col].astype(str).str.strip()

    df = df.merge(behavior_features, on=id_col, how="left")
    grade_missing = ~df[id_col].isin(set(grade_features[id_col].astype(str)))
    df = df.merge(grade_features, on=id_col, how="left")

    behavior_cols = [col for col in df.columns if col in BEHAVIOR_NUMERIC_COLUMNS + BEHAVIOR_DERIVED_COLUMNS or col.startswith("log1p_")]
    grade_cols = [col for col in GRADE_FEATURE_COLUMNS if col in df.columns]
    df[behavior_cols] = df[behavior_cols].fillna(0)
    df[grade_cols] = df[grade_cols].fillna(0)
    if "是否无成绩记录" in df.columns:
        df.loc[grade_missing, "是否无成绩记录"] = 1

    if labels_df is not None:
        labels = labels_df[[id_col, label_col]].copy()
        labels[id_col] = labels[id_col].astype(str).str.strip()
        labels[label_col] = normalize_label_series(labels[label_col], label_col)
        if label_col in df.columns:
            df = df.drop(columns=[label_col])
        df = df.merge(labels, on=id_col, how="left")

    if label_col not in df.columns:
        raise ValueError(
            f"未找到标签字段：{label_col}。请在 学生基本信息.csv 中添加该字段，或提供 data/raw/labels.csv。"
        )

    before = len(df)
    df[label_col] = normalize_label_series(df[label_col], label_col)
    df = df.dropna(subset=[label_col]).copy()
    df[label_col] = df[label_col].astype(int)
    dropped = before - len(df)
    if dropped:
        print(f"删除缺失标签样本：{dropped}")

    ensure_dir(processed_dir)
    full_path = processed_dir / "full_features.csv"
    df.to_csv(full_path, index=False, encoding="utf-8-sig")
    print(f"保存完整建模表：{full_path}")
    return df

