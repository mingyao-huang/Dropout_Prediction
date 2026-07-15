from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils import ensure_dir, get_config


ID_COL = "学号"
EPS = 1e-6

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
STUDENT_BASIC_NUMERIC_COLUMNS = ["年龄", "入学年份", "已学习年限", "是否本科", "是否专科", "是否高起本"]

COURSE_CONTEXT_FEATURE_COLUMNS = [
    "分部开设课程数",
    "分部课程学分有效数",
    "分部课程总学分",
    "分部课程平均学分",
    "分部课程学分标准差",
    "分部课程最低学分",
    "分部课程最高学分",
    "分部统设课程比例",
    "分部必修课程比例",
    "分部选修课程比例",
    "分部总部考试课程比例",
    "分部课程学分缺失比例",
    "是否缺少分部课程信息",
]

CREDIT_FEATURE_COLUMNS = [
    "已获得学分",
    "毕业最低学分",
    "学分完成率",
    "学分完成率_clip",
    "剩余学分",
    "是否达到毕业最低学分",
    "年均获得学分",
    "预期学制",
    "学习时间进度",
    "学分进度差",
    "学分滞后程度",
    "是否学分严重滞后",
    "是否无学分记录",
]

TRANSFER_FEATURE_COLUMNS = ["是否转学_binary", "是否转专业_binary", "是否发生学籍路径变动"]
DISCIPLINE_FEATURE_COLUMNS = ["违纪次数", "是否有违纪", "log1p_违纪次数"]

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
    "是否无行为记录",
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

BEHAVIOR_TIMESTEP_COLUMNS = [
    *BEHAVIOR_NUMERIC_COLUMNS,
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

GRADE_BASE_FEATURE_COLUMNS = [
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

GRADE_CREDIT_FEATURE_COLUMNS = [
    "成绩记录总学分",
    "平均课程学分",
    "最高课程学分",
    "最低课程学分",
    "学分加权平均成绩",
    "通过学分",
    "未通过学分",
    "零分课程学分",
    "高分课程学分",
    "通过学分率",
    "未通过学分率",
    "零分学分率",
    "高分学分率",
    "课程学分缺失课程数",
    "课程学分缺失比例",
]

GRADE_FEATURE_COLUMNS = GRADE_BASE_FEATURE_COLUMNS + GRADE_CREDIT_FEATURE_COLUMNS

LIVE_FEATURE_COLUMNS = [
    "直播记录课程数",
    "观看直播总次数",
    "观看回放总次数",
    "直播回放总观看次数",
    "平均每课观看直播次数",
    "平均每课观看回放次数",
    "平均每课总观看次数",
    "观看直播课程数",
    "观看回放课程数",
    "有任意观看课程数",
    "零观看课程数",
    "观看直播课程比例",
    "观看回放课程比例",
    "有任意观看课程比例",
    "零观看课程比例",
    "直播观看占比",
    "回放观看占比",
    "是否完全无直播观看",
    "是否无直播记录",
    "直播记录总学分",
    "有任意观看课程学分",
    "零观看课程学分",
    "观看覆盖学分率",
    "零观看学分率",
    "平均观看课程学分",
    "直播课程学分缺失课程数",
    "直播课程学分缺失比例",
    "log1p_观看直播总次数",
    "log1p_观看回放总次数",
    "log1p_直播回放总观看次数",
    "log1p_平均每课观看直播次数",
    "log1p_平均每课观看回放次数",
    "log1p_平均每课总观看次数",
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
    return series.mask(series.isin(counts[counts < min_count].index), "其他")


def _to_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _extract_year(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    match = re.search(r"(19|20)\d{2}", str(value).strip())
    return float(match.group(0)) if match else np.nan


def _mode_or_unknown(series: pd.Series) -> str:
    values = series.dropna().astype(str)
    return "未知" if values.empty else values.mode().iloc[0]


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


def build_student_basic_features(student_info_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    id_col = _id_col(config)
    label_col = _label_col(config)
    min_count = int(get_config(config, "preprocessing.min_category_count", 5))
    current_year = int(get_config(config, "preprocessing.current_year", 2025))
    df = student_info_df.copy()
    if id_col not in df.columns:
        raise KeyError(f"学生基本信息中未找到字段：{id_col}")
    df[id_col] = df[id_col].astype(str).str.strip()
    df = df.drop_duplicates(id_col, keep="first").reset_index(drop=True)
    output = pd.DataFrame({id_col: df[id_col]})

    for col in _present(STATIC_CATEGORICAL_COLUMNS, df):
        cleaned = _clean_category(df[col])
        if col in HIGH_CARDINALITY_COLUMNS:
            cleaned = _merge_low_frequency(cleaned, min_count)
        output[col] = cleaned

    birth_year = df["出生日期"].map(_extract_year) if "出生日期" in df.columns else pd.Series(np.nan, index=df.index)
    age = current_year - birth_year
    output["年龄"] = age.mask((age < 15) | (age > 80), np.nan)
    id_prefix = pd.to_numeric(df[id_col].str.extract(r"^(\d{2})", expand=False), errors="coerce")
    id_year = (2000 + id_prefix).where((2000 + id_prefix).between(2000, current_year))
    class_info = (
        df["班级信息"].astype("string")
        if "班级信息" in df.columns
        else pd.Series("", index=df.index, dtype="string")
    )
    class_prefix = pd.to_numeric(class_info.str.extract(r"^\s*(\d{2})", expand=False), errors="coerce")
    class_year = (2000 + class_prefix).where((2000 + class_prefix).between(2000, current_year))
    enrollment_year = id_year.fillna(class_year)
    output["入学年份"] = enrollment_year
    years = current_year - enrollment_year
    output["已学习年限"] = years.mask(years < 0, np.nan)
    level = df["专业层次"].astype(str) if "专业层次" in df.columns else pd.Series("", index=df.index)
    output["是否本科"] = level.str.contains("本科", na=False).astype(int)
    output["是否专科"] = (level.str.contains("专科", na=False) | level.str.contains("高职", na=False)).astype(int)
    output["是否高起本"] = level.str.contains("高起本", na=False).astype(int)

    if label_col in df.columns:
        output[label_col] = normalize_label_series(df[label_col], label_col)
    return output


def build_student_features(student_info_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    return build_student_basic_features(student_info_df, config)


def _expected_years(level: Any, config: dict[str, Any]) -> float:
    text = "" if pd.isna(level) else str(level)
    mapping = get_config(config, "preprocessing.expected_years_by_level", {}) or {}
    for key, value in mapping.items():
        if str(key) in text:
            return float(value)
    return float(get_config(config, "preprocessing.expected_years_default", 2.5))


def build_credit_features(credit_df: pd.DataFrame, student_basic_features: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    id_col = _id_col(config)
    df = credit_df.copy()
    if id_col not in df.columns:
        raise KeyError(f"学分相关数据中未找到字段：{id_col}")
    df[id_col] = df[id_col].astype(str).str.strip()
    for col in ["已获得学分", "毕业最低学分", "百分比"]:
        if col in df.columns:
            df[col] = _to_number(df[col])
        else:
            df[col] = np.nan
    agg = df.groupby(id_col, as_index=False).agg({"已获得学分": "max", "毕业最低学分": "max", "百分比": "max"})
    basic_cols = _present([id_col, "专业层次", "已学习年限"], student_basic_features)
    features = agg.merge(student_basic_features[basic_cols], on=id_col, how="left")
    features["学分完成率"] = features["百分比"]
    missing_pct = features["学分完成率"].isna()
    features.loc[missing_pct, "学分完成率"] = features.loc[missing_pct, "已获得学分"] / (
        features.loc[missing_pct, "毕业最低学分"] + EPS
    )
    features["学分完成率_clip"] = features["学分完成率"].clip(lower=0, upper=1)
    features["剩余学分"] = (features["毕业最低学分"] - features["已获得学分"]).clip(lower=0)
    features["是否达到毕业最低学分"] = (features["已获得学分"] >= features["毕业最低学分"]).astype(int)
    features["预期学制"] = features.get("专业层次", pd.Series("", index=features.index)).map(lambda x: _expected_years(x, config))
    features["学习时间进度"] = features["已学习年限"] / (features["预期学制"] + EPS)
    features["年均获得学分"] = features["已获得学分"] / (features["已学习年限"].fillna(0).clip(lower=0) + 1)
    features["学分进度差"] = features["学分完成率_clip"] - features["学习时间进度"]
    features["学分滞后程度"] = (features["学习时间进度"] - features["学分完成率_clip"]).clip(lower=0)
    features["是否学分严重滞后"] = (features["学分滞后程度"] >= 0.3).astype(int)
    features["是否无学分记录"] = 0
    return features[[id_col] + CREDIT_FEATURE_COLUMNS]


def build_transfer_features(transfer_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    id_col = _id_col(config)
    df = transfer_df.copy()
    if id_col not in df.columns:
        raise KeyError(f"转学转专业相关数据中未找到字段：{id_col}")
    df[id_col] = df[id_col].astype(str).str.strip()
    text_transfer = df.get("是否转学", pd.Series("", index=df.index)).astype(str)
    text_major = df.get("是否转专业", pd.Series("", index=df.index)).astype(str)
    df["是否转学_binary"] = (text_transfer.str.contains("转学") & ~text_transfer.str.contains("未转学")).astype(int)
    df["是否转专业_binary"] = (text_major.str.contains("转专业") & ~text_major.str.contains("未转专业")).astype(int)
    df["是否发生学籍路径变动"] = df[["是否转学_binary", "是否转专业_binary"]].max(axis=1)
    return df.groupby(id_col, as_index=False)[TRANSFER_FEATURE_COLUMNS].max()


def build_discipline_features(discipline_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    id_col = _id_col(config)
    df = discipline_df.copy()
    if id_col not in df.columns:
        raise KeyError(f"违纪相关数据中未找到字段：{id_col}")
    df[id_col] = df[id_col].astype(str).str.strip()
    df["违纪次数"] = _to_number(df.get("违纪次数", pd.Series(0, index=df.index))).fillna(0).clip(lower=0)
    features = df.groupby(id_col, as_index=False)["违纪次数"].sum()
    features["是否有违纪"] = (features["违纪次数"] > 0).astype(int)
    features["log1p_违纪次数"] = np.log1p(features["违纪次数"])
    return features


def build_behavior_features(behavior_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    id_col = _id_col(config)
    if id_col not in behavior_df.columns:
        raise KeyError(f"学生行为统计中未找到字段：{id_col}")
    df = behavior_df.copy()
    df[id_col] = df[id_col].astype(str).str.strip()
    for col in BEHAVIOR_NUMERIC_COLUMNS:
        df[col] = _to_number(df[col]) if col in df.columns else 0
        df.loc[df[col] < 0, col] = np.nan
    features = df.groupby(id_col, as_index=False)[BEHAVIOR_NUMERIC_COLUMNS].sum()
    features["平均每日访问时长"] = features["学生访问时长"] / (features["在线天数"] + 1)
    features["平均每日行为数"] = features["学生课程行为总数"] / (features["在线天数"] + 1)
    features["浏览占比"] = features["学生浏览数据"] / (features["学生课程行为总数"] + 1)
    features["形考提交占比"] = features["学生提交形考数"] / (features["学生课程行为总数"] + 1)
    features["形考评阅占比"] = features["学生被评阅形考数"] / (features["学生提交形考数"] + 1)
    features["论坛互动总数"] = features["学生发帖总次数"] + features["学生回帖总次数"] + features["学生被回帖数"]
    features["论坛互动占比"] = features["论坛互动总数"] / (features["学生课程行为总数"] + 1)
    features["是否零在线"] = (features["在线天数"].fillna(0) == 0).astype(int)
    features["是否零行为"] = (features["学生课程行为总数"].fillna(0) == 0).astype(int)
    features["是否零访问时长"] = (features["学生访问时长"].fillna(0) == 0).astype(int)
    features["是否未提交形考"] = (features["学生提交形考数"].fillna(0) == 0).astype(int)
    features["是否无行为记录"] = 0
    if bool(get_config(config, "preprocessing.use_log1p", True)):
        for col in BEHAVIOR_LOG_COLUMNS:
            features[f"log1p_{col}"] = np.log1p(features[col].fillna(0).clip(lower=0))
    return features


def build_course_features(course_df: pd.DataFrame, config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    df = course_df.copy()
    required = ["单位代码", "课程代码", "课程名称", "学分", "课程类型", "课程性质", "考试单位"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"课程侧信息缺少字段：{missing}")
    df["单位代码"] = df["单位代码"].astype(str).str.strip()
    df["课程代码"] = df["课程代码"].astype(str).str.strip()
    df["课程名称"] = _clean_category(df["课程名称"])
    df["学分"] = _to_number(df["学分"])
    for col in ["课程类型", "课程性质", "考试单位"]:
        df[col] = _clean_category(df[col])
    df = df.drop_duplicates()
    attrs = {"学分": "mean", "课程名称": _mode_or_unknown, "课程类型": _mode_or_unknown, "课程性质": _mode_or_unknown, "考试单位": _mode_or_unknown}
    return {
        "course_by_branch": df.groupby(["单位代码", "课程代码"], as_index=False).agg(attrs),
        "course_by_code": df.groupby("课程代码", as_index=False).agg(attrs),
    }


def _enrich_with_course(records: pd.DataFrame, course_features: dict[str, pd.DataFrame], student_basic_features: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    id_col = _id_col(config)
    df = records.copy()
    df[id_col] = df[id_col].astype(str).str.strip()
    df["课程代码"] = df["课程代码"].astype(str).str.strip()
    df = df.merge(student_basic_features[_present([id_col, "分部代码"], student_basic_features)], on=id_col, how="left")
    if "分部代码" in df.columns:
        df["分部代码"] = df["分部代码"].astype(str).str.strip()
    by_code = course_features["course_by_code"].rename(columns={c: f"fallback_{c}" for c in ["学分", "课程名称", "课程类型", "课程性质", "考试单位"]})
    df = df.merge(course_features["course_by_branch"], left_on=["分部代码", "课程代码"], right_on=["单位代码", "课程代码"], how="left")
    df = df.merge(by_code, on="课程代码", how="left")
    for col in ["学分", "课程类型", "课程性质", "考试单位"]:
        fallback_col = f"fallback_{col}"
        df[col] = df[col].where(df[col].notna(), df[fallback_col]) if fallback_col in df.columns else df[col]
    for col in ["课程类型", "课程性质", "考试单位"]:
        df[col] = _clean_category(df[col])
    return df


def _course_context_cache_path(config: dict[str, Any]) -> Path:
    configured = get_config(config, "data.course_cache_file", "data/processed/course_branch_context.csv")
    return Path(configured)


def build_course_context_features(course_path: str | Path, config: dict[str, Any]) -> pd.DataFrame:
    """按分部聚合课程元数据；课程表没有学号，因此只构造分部课程上下文。"""
    from data_loader import iter_csv_auto_encoding, load_csv_auto_encoding

    course_path = Path(course_path)
    cache_path = _course_context_cache_path(config)
    rebuild = bool(get_config(config, "data.rebuild_course_cache", False))
    if cache_path.exists() and not rebuild and cache_path.stat().st_mtime >= course_path.stat().st_mtime:
        print(f"读取课程上下文缓存：{cache_path}")
        cached = load_csv_auto_encoding(cache_path, dtype={"单位代码": str})
        cached["单位代码"] = cached["单位代码"].astype(str).str.strip()
        return cached

    print(f"分块聚合课程元数据：{course_path}")
    chunksize = int(get_config(config, "data.course_chunksize", 200_000))
    usecols = ["单位代码", "课程代码", "学分", "课程类型", "课程性质", "考试单位"]
    seen_pairs: set[tuple[str, str]] = set()
    partials: list[pd.DataFrame] = []

    for chunk in iter_csv_auto_encoding(
        course_path,
        chunksize=chunksize,
        usecols=usecols,
        dtype={"单位代码": str, "课程代码": str},
    ):
        chunk["单位代码"] = chunk["单位代码"].astype("string").str.strip()
        chunk["课程代码"] = chunk["课程代码"].astype("string").str.strip()
        chunk = chunk.dropna(subset=["单位代码", "课程代码"])
        chunk = chunk[(chunk["单位代码"] != "") & (chunk["课程代码"] != "")]
        chunk = chunk.drop_duplicates(["单位代码", "课程代码"], keep="first")
        keys = list(zip(chunk["单位代码"].astype(str), chunk["课程代码"].astype(str)))
        is_new = [key not in seen_pairs for key in keys]
        if not any(is_new):
            continue
        chunk = chunk.loc[is_new].copy()
        seen_pairs.update(key for key, keep in zip(keys, is_new) if keep)

        chunk["学分_numeric"] = pd.to_numeric(chunk["学分"], errors="coerce")
        chunk.loc[chunk["学分_numeric"] < 0, "学分_numeric"] = np.nan
        chunk["学分有效"] = chunk["学分_numeric"].notna().astype(int)
        chunk["学分平方"] = chunk["学分_numeric"].fillna(0).pow(2)
        course_type = chunk["课程类型"].astype("string")
        chunk["统设"] = (
            course_type.str.contains("统设", na=False) & ~course_type.str.contains("非统设", na=False)
        ).astype(int)
        chunk["必修"] = chunk["课程性质"].astype("string").str.contains("必修", na=False).astype(int)
        chunk["选修"] = chunk["课程性质"].astype("string").str.contains("选修", na=False).astype(int)
        chunk["总部考试"] = chunk["考试单位"].astype("string").str.contains("总部", na=False).astype(int)
        chunk["课程数"] = 1

        partial = chunk.groupby("单位代码", as_index=False).agg(
            课程数=("课程数", "sum"),
            学分有效数=("学分有效", "sum"),
            学分和=("学分_numeric", "sum"),
            学分平方和=("学分平方", "sum"),
            学分最小值=("学分_numeric", "min"),
            学分最大值=("学分_numeric", "max"),
            统设数=("统设", "sum"),
            必修数=("必修", "sum"),
            选修数=("选修", "sum"),
            总部考试数=("总部考试", "sum"),
        )
        partials.append(partial)

    if not partials:
        raise ValueError(f"课程元数据没有可用的单位代码+课程代码记录：{course_path}")

    combined = pd.concat(partials, ignore_index=True)
    sums = combined.groupby("单位代码", as_index=False).agg(
        课程数=("课程数", "sum"),
        学分有效数=("学分有效数", "sum"),
        学分和=("学分和", "sum"),
        学分平方和=("学分平方和", "sum"),
        学分最小值=("学分最小值", "min"),
        学分最大值=("学分最大值", "max"),
        统设数=("统设数", "sum"),
        必修数=("必修数", "sum"),
        选修数=("选修数", "sum"),
        总部考试数=("总部考试数", "sum"),
    )
    course_count = sums["课程数"].clip(lower=1)
    credit_count = sums["学分有效数"].clip(lower=1)
    credit_mean = sums["学分和"] / credit_count
    credit_variance = (sums["学分平方和"] / credit_count - credit_mean.pow(2)).clip(lower=0)
    output = pd.DataFrame(
        {
            "单位代码": sums["单位代码"].astype(str),
            "分部开设课程数": sums["课程数"],
            "分部课程学分有效数": sums["学分有效数"],
            "分部课程总学分": sums["学分和"],
            "分部课程平均学分": credit_mean,
            "分部课程学分标准差": np.sqrt(credit_variance),
            "分部课程最低学分": sums["学分最小值"],
            "分部课程最高学分": sums["学分最大值"],
            "分部统设课程比例": sums["统设数"] / course_count,
            "分部必修课程比例": sums["必修数"] / course_count,
            "分部选修课程比例": sums["选修数"] / course_count,
            "分部总部考试课程比例": sums["总部考试数"] / course_count,
            "分部课程学分缺失比例": 1 - sums["学分有效数"] / course_count,
        }
    ).fillna(0)
    ensure_dir(cache_path.parent)
    output.to_csv(cache_path, index=False, encoding="utf-8-sig")
    print(f"保存课程上下文缓存：{cache_path}（{len(output)} 个分部）")
    return output


def build_behavior_timestep_features(behavior_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    id_col = _id_col(config)
    if id_col not in behavior_df.columns or "学期" not in behavior_df.columns:
        raise KeyError(f"行为数据必须包含字段：{id_col}、学期")
    df = behavior_df.copy()
    df[id_col] = df[id_col].astype(str).str.strip()
    df["学期"] = df["学期"].astype(str).str.strip()
    df["学期排序"] = pd.to_numeric(df["学期"], errors="coerce")
    if df["学期排序"].isna().any():
        examples = df.loc[df["学期排序"].isna(), "学期"].drop_duplicates().head(10).tolist()
        raise ValueError(f"行为数据存在无法排序的学期：{examples}")
    for col in BEHAVIOR_NUMERIC_COLUMNS:
        values = pd.to_numeric(df[col], errors="coerce") if col in df.columns else 0.0
        df[col] = pd.Series(values, index=df.index).fillna(0).clip(lower=0)
    df["平均每日访问时长"] = df["学生访问时长"] / (df["在线天数"] + 1)
    df["平均每日行为数"] = df["学生课程行为总数"] / (df["在线天数"] + 1)
    df["浏览占比"] = df["学生浏览数据"] / (df["学生课程行为总数"] + 1)
    df["形考提交占比"] = df["学生提交形考数"] / (df["学生课程行为总数"] + 1)
    df["形考评阅占比"] = df["学生被评阅形考数"] / (df["学生提交形考数"] + 1)
    df["论坛互动总数"] = df["学生发帖总次数"] + df["学生回帖总次数"] + df["学生被回帖数"]
    df["论坛互动占比"] = df["论坛互动总数"] / (df["学生课程行为总数"] + 1)
    df["是否零在线"] = (df["在线天数"] == 0).astype(int)
    df["是否零行为"] = (df["学生课程行为总数"] == 0).astype(int)
    df["是否零访问时长"] = (df["学生访问时长"] == 0).astype(int)
    df["是否未提交形考"] = (df["学生提交形考数"] == 0).astype(int)
    return df[[id_col, "学期", "学期排序", *BEHAVIOR_TIMESTEP_COLUMNS]].sort_values(
        [id_col, "学期排序"]
    )


def build_behavior_aggregate_features(behavior_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    id_col = _id_col(config)
    steps = build_behavior_timestep_features(behavior_df, config)
    window = max(1, int(get_config(config, "temporal.max_sequence_length", 1)))
    steps = steps.groupby(id_col, group_keys=False, sort=False).tail(window).copy()
    grouped = steps.groupby(id_col, sort=False)

    stats = grouped[BEHAVIOR_TIMESTEP_COLUMNS].agg(["last", "mean", "max", "min", "std"])
    stats.columns = [f"行为_{stat}_{col}" for col, stat in stats.columns]
    stats = stats.fillna(0).reset_index()

    steps["相对时间步"] = grouped.cumcount().astype(float)
    n = grouped.size().astype(float)
    sum_x = grouped["相对时间步"].sum()
    sum_x2 = steps.assign(_x2=steps["相对时间步"].pow(2)).groupby(id_col)["_x2"].sum()
    denominator = n * sum_x2 - sum_x.pow(2)
    trend_data: dict[str, pd.Series] = {}
    for col in BEHAVIOR_NUMERIC_COLUMNS:
        sum_y = grouped[col].sum()
        sum_xy = steps.assign(_xy=steps["相对时间步"] * steps[col]).groupby(id_col)["_xy"].sum()
        slope = ((n * sum_xy - sum_x * sum_y) / denominator.replace(0, np.nan)).fillna(0)
        trend_data[f"行为_趋势_{col}"] = slope
    trends = pd.DataFrame(trend_data).reset_index()
    output = stats.merge(trends, on=id_col, how="left")
    if bool(get_config(config, "temporal.include_sequence_length_feature", False)):
        output["行为_观测学期数"] = output[id_col].map(grouped.size()).fillna(0)
    return output


def build_current_model_table(
    student_info_df: pd.DataFrame,
    behavior_df: pd.DataFrame,
    course_context_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    id_col = _id_col(config)
    label_col = _label_col(config)
    basic = build_student_basic_features(student_info_df, config)
    if label_col in basic.columns:
        basic = basic.drop(columns=[label_col])

    context = course_context_df.copy()
    context["单位代码"] = context["单位代码"].astype(str).str.strip()
    basic["分部代码"] = basic["分部代码"].astype(str).str.strip()
    df = basic.merge(context, left_on="分部代码", right_on="单位代码", how="left")
    df = df.drop(columns=["单位代码"], errors="ignore")
    missing_course = df["分部开设课程数"].isna()
    for col in COURSE_CONTEXT_FEATURE_COLUMNS:
        if col == "是否缺少分部课程信息":
            continue
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["是否缺少分部课程信息"] = missing_course.astype(int)

    behavior_features = build_behavior_aggregate_features(behavior_df, config)
    df = df.merge(behavior_features, on=id_col, how="left")
    behavior_cols = [col for col in behavior_features.columns if col != id_col]
    df["是否无行为记录"] = df[behavior_cols].isna().all(axis=1).astype(int)
    df[behavior_cols] = df[behavior_cols].fillna(0)

    labels = labels_df[[id_col, label_col]].copy()
    labels[id_col] = labels[id_col].astype(str).str.strip()
    labels[label_col] = normalize_label_series(labels[label_col], label_col)
    labels = labels.drop_duplicates(id_col, keep="first")
    df = df.merge(labels, on=id_col, how="left")
    if df[label_col].isna().any():
        raise ValueError(f"建模表有 {int(df[label_col].isna().sum())} 名学生缺少标签")
    df[label_col] = df[label_col].astype(int)
    return df


def _grade_group_features(group: pd.DataFrame) -> pd.Series:
    scores = group["成绩_numeric"]
    valid = scores.dropna()
    valid_count = int(valid.shape[0])
    total_count = int(group.shape[0])
    pass_mask = scores >= 60
    fail_mask = scores < 60
    zero_mask = scores == 0
    high_mask = scores >= 85
    credits = group["学分"]
    valid_credits = credits.fillna(0)
    total_credits = float(valid_credits.sum())
    weighted_mask = scores.notna() & credits.notna()
    weighted_credit_sum = float(group.loc[weighted_mask, "学分"].sum())
    weighted_avg = float((group.loc[weighted_mask, "成绩_numeric"] * group.loc[weighted_mask, "学分"]).sum() / (weighted_credit_sum + EPS))
    pass_credits = float(valid_credits[pass_mask.fillna(False)].sum())
    fail_credits = float(valid_credits[fail_mask.fillna(False)].sum())
    zero_credits = float(valid_credits[zero_mask.fillna(False)].sum())
    high_credits = float(valid_credits[high_mask.fillna(False)].sum())
    pass_count = int(pass_mask.sum())
    fail_count = int(fail_mask.sum())
    zero_count = int(zero_mask.sum())
    high_count = int(high_mask.sum())
    missing_count = int(scores.isna().sum())
    return pd.Series(
        {
            "修读课程数": total_count,
            "有效成绩课程数": valid_count,
            "平均成绩": float(valid.mean()) if valid_count else 0.0,
            "最高成绩": float(valid.max()) if valid_count else 0.0,
            "最低成绩": float(valid.min()) if valid_count else 0.0,
            "成绩标准差": float(valid.std(ddof=0)) if valid_count else 0.0,
            "成绩中位数": float(valid.median()) if valid_count else 0.0,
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
            "成绩记录总学分": total_credits,
            "平均课程学分": float(credits.mean()) if credits.notna().any() else 0.0,
            "最高课程学分": float(credits.max()) if credits.notna().any() else 0.0,
            "最低课程学分": float(credits.min()) if credits.notna().any() else 0.0,
            "学分加权平均成绩": weighted_avg,
            "通过学分": pass_credits,
            "未通过学分": fail_credits,
            "零分课程学分": zero_credits,
            "高分课程学分": high_credits,
            "通过学分率": pass_credits / (total_credits + EPS),
            "未通过学分率": fail_credits / (total_credits + EPS),
            "零分学分率": zero_credits / (total_credits + EPS),
            "高分学分率": high_credits / (total_credits + EPS),
            "课程学分缺失课程数": int(credits.isna().sum()),
            "课程学分缺失比例": int(credits.isna().sum()) / total_count if total_count else 0.0,
        }
    )


def add_category_count_ratio_features(df: pd.DataFrame, group_col: str, cat_col: str, prefix: str) -> pd.DataFrame:
    if cat_col not in df.columns:
        return pd.DataFrame({group_col: df[group_col].drop_duplicates()})
    temp = df[[group_col, cat_col]].copy()
    temp[cat_col] = _clean_category(temp[cat_col])
    counts = pd.crosstab(temp[group_col], temp[cat_col])
    counts.columns = [f"{prefix}_{col}_count" for col in counts.columns]
    counts = counts.reset_index()
    count_cols = [col for col in counts.columns if col.endswith("_count")]
    total = counts[count_cols].sum(axis=1).replace(0, np.nan)
    ratios = pd.DataFrame({group_col: counts[group_col]})
    for col in count_cols:
        ratios[col.replace("_count", "_ratio")] = counts[col] / total
    return counts.merge(ratios, on=group_col, how="left").fillna(0)


def build_grade_features(
    grade_df: pd.DataFrame,
    course_features: dict[str, pd.DataFrame] | None = None,
    student_basic_features: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    config = config or {}
    id_col = _id_col(config)
    if id_col not in grade_df.columns:
        raise KeyError(f"期末成绩中未找到字段：{id_col}")
    df = grade_df.copy()
    if course_features is not None and student_basic_features is not None:
        df = _enrich_with_course(df, course_features, student_basic_features, config)
    else:
        df["学分"] = np.nan
        for col in ["课程类型", "课程性质", "考试单位"]:
            df[col] = "未知"
    df[id_col] = df[id_col].astype(str).str.strip()
    df["成绩_numeric"] = _to_number(df["成绩"])
    df.loc[(df["成绩_numeric"] < 0) | (df["成绩_numeric"] > 100), "成绩_numeric"] = np.nan
    df["学分"] = _to_number(df["学分"])
    grouped = df.groupby(id_col)
    try:
        features = grouped.apply(_grade_group_features, include_groups=False).reset_index()
    except TypeError:
        features = grouped.apply(_grade_group_features).reset_index()
    for cat_col in ["课程类型", "课程性质", "考试单位"]:
        features = features.merge(add_category_count_ratio_features(df, id_col, cat_col, cat_col), on=id_col, how="left")
    return features.fillna(0)


def _live_group_features(group: pd.DataFrame) -> pd.Series:
    live = group["观看直播次数"].fillna(0)
    replay = group["观看回放次数"].fillna(0)
    total_by_course = live + replay
    course_count = int(group.shape[0])
    live_sum = float(live.sum())
    replay_sum = float(replay.sum())
    total_watch = live_sum + replay_sum
    watched_mask = total_by_course > 0
    zero_mask = total_by_course == 0
    credits = group["学分"]
    valid_credits = credits.fillna(0)
    total_credits = float(valid_credits.sum())
    watched_credits = float(valid_credits[watched_mask].sum())
    zero_credits = float(valid_credits[zero_mask].sum())
    return pd.Series(
        {
            "直播记录课程数": course_count,
            "观看直播总次数": live_sum,
            "观看回放总次数": replay_sum,
            "直播回放总观看次数": total_watch,
            "平均每课观看直播次数": live_sum / (course_count + 1),
            "平均每课观看回放次数": replay_sum / (course_count + 1),
            "平均每课总观看次数": total_watch / (course_count + 1),
            "观看直播课程数": int((live > 0).sum()),
            "观看回放课程数": int((replay > 0).sum()),
            "有任意观看课程数": int(watched_mask.sum()),
            "零观看课程数": int(zero_mask.sum()),
            "观看直播课程比例": int((live > 0).sum()) / (course_count + 1),
            "观看回放课程比例": int((replay > 0).sum()) / (course_count + 1),
            "有任意观看课程比例": int(watched_mask.sum()) / (course_count + 1),
            "零观看课程比例": int(zero_mask.sum()) / (course_count + 1),
            "直播观看占比": live_sum / (total_watch + 1),
            "回放观看占比": replay_sum / (total_watch + 1),
            "是否完全无直播观看": int(total_watch == 0),
            "是否无直播记录": 0,
            "直播记录总学分": total_credits,
            "有任意观看课程学分": watched_credits,
            "零观看课程学分": zero_credits,
            "观看覆盖学分率": watched_credits / (total_credits + EPS),
            "零观看学分率": zero_credits / (total_credits + EPS),
            "平均观看课程学分": watched_credits / (int(watched_mask.sum()) + 1),
            "直播课程学分缺失课程数": int(credits.isna().sum()),
            "直播课程学分缺失比例": int(credits.isna().sum()) / course_count if course_count else 0.0,
        }
    )


def build_live_features(live_df: pd.DataFrame, course_features: dict[str, pd.DataFrame], student_basic_features: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    id_col = _id_col(config)
    if id_col not in live_df.columns:
        raise KeyError(f"直播相关数据中未找到字段：{id_col}")
    df = _enrich_with_course(live_df.copy(), course_features, student_basic_features, config)
    df[id_col] = df[id_col].astype(str).str.strip()
    for col in ["观看直播次数", "观看回放次数", "学分"]:
        df[col] = _to_number(df[col])
        if col != "学分":
            df[col] = df[col].fillna(0).clip(lower=0)
    grouped = df.groupby(id_col)
    try:
        features = grouped.apply(_live_group_features, include_groups=False).reset_index()
    except TypeError:
        features = grouped.apply(_live_group_features).reset_index()
    for col in ["观看直播总次数", "观看回放总次数", "直播回放总观看次数", "平均每课观看直播次数", "平均每课观看回放次数", "平均每课总观看次数"]:
        features[f"log1p_{col}"] = np.log1p(features[col].fillna(0).clip(lower=0))
    return features


def build_student_side_features(student_info_df: pd.DataFrame, credit_df: pd.DataFrame, transfer_df: pd.DataFrame, discipline_df: pd.DataFrame, config: dict[str, Any]):
    student_basic = build_student_basic_features(student_info_df, config)
    return (
        student_basic,
        build_credit_features(credit_df, student_basic, config),
        build_transfer_features(transfer_df, config),
        build_discipline_features(discipline_df, config),
    )


def build_dynamic_side_features(behavior_df: pd.DataFrame, grade_df: pd.DataFrame, live_df: pd.DataFrame, course_df: pd.DataFrame, student_basic_features: pd.DataFrame, config: dict[str, Any]):
    courses = build_course_features(course_df, config)
    return (
        build_behavior_features(behavior_df, config),
        build_grade_features(grade_df, courses, student_basic_features, config),
        build_live_features(live_df, courses, student_basic_features, config),
    )


def _merge_feature_frame(df: pd.DataFrame, frame: pd.DataFrame, id_col: str, columns: list[str], no_record_col: str | None) -> pd.DataFrame:
    frame = frame.copy()
    frame[id_col] = frame[id_col].astype(str).str.strip()
    missing_mask = ~df[id_col].isin(set(frame[id_col]))
    out = df.merge(frame, on=id_col, how="left")
    present_cols = [col for col in columns if col in out.columns]
    if present_cols:
        out[present_cols] = out[present_cols].fillna(0)
    if no_record_col:
        if no_record_col not in out.columns:
            out[no_record_col] = 0
        out.loc[missing_mask, no_record_col] = 1
    return out


def merge_all_features(
    student_basic_features: pd.DataFrame,
    credit_features: pd.DataFrame,
    transfer_features: pd.DataFrame,
    discipline_features: pd.DataFrame,
    behavior_features: pd.DataFrame,
    grade_features: pd.DataFrame,
    live_features: pd.DataFrame,
    labels_df: pd.DataFrame | None,
    config: dict[str, Any],
) -> pd.DataFrame:
    id_col = _id_col(config)
    label_col = _label_col(config)
    df = student_basic_features.copy()
    df[id_col] = df[id_col].astype(str).str.strip()
    df = _merge_feature_frame(df, credit_features, id_col, CREDIT_FEATURE_COLUMNS, "是否无学分记录")
    df = _merge_feature_frame(df, transfer_features, id_col, TRANSFER_FEATURE_COLUMNS, None)
    df = _merge_feature_frame(df, discipline_features, id_col, DISCIPLINE_FEATURE_COLUMNS, None)
    behavior_cols = BEHAVIOR_NUMERIC_COLUMNS + BEHAVIOR_DERIVED_COLUMNS + [f"log1p_{col}" for col in BEHAVIOR_LOG_COLUMNS]
    df = _merge_feature_frame(df, behavior_features, id_col, behavior_cols, "是否无行为记录")
    grade_cols = GRADE_FEATURE_COLUMNS + [col for col in grade_features.columns if col != id_col and ("_count" in col or "_ratio" in col)]
    df = _merge_feature_frame(df, grade_features, id_col, grade_cols, "是否无成绩记录")
    df = _merge_feature_frame(df, live_features, id_col, LIVE_FEATURE_COLUMNS, "是否无直播记录")
    for col in TRANSFER_FEATURE_COLUMNS + DISCIPLINE_FEATURE_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    if labels_df is not None:
        labels = labels_df[[id_col, label_col]].copy()
        labels[id_col] = labels[id_col].astype(str).str.strip()
        labels[label_col] = normalize_label_series(labels[label_col], label_col)
        if label_col in df.columns:
            df = df.drop(columns=[label_col])
        df = df.merge(labels, on=id_col, how="left")
    if label_col not in df.columns:
        raise ValueError(f"未找到标签字段：{label_col}。请在学生基本信息.csv中添加该字段，或提供 data/raw/labels.csv。")

    before = len(df)
    df[label_col] = normalize_label_series(df[label_col], label_col)
    df = df.dropna(subset=[label_col]).copy()
    df[label_col] = df[label_col].astype(int)
    if before - len(df):
        print(f"删除缺失标签样本：{before - len(df)}")
    processed_dir = Path(get_config(config, "runtime.processed_dir", "data/processed"))
    ensure_dir(processed_dir)
    full_path = processed_dir / "full_features.csv"
    df.to_csv(full_path, index=False, encoding="utf-8-sig")
    print(f"保存完整建模表：{full_path}")
    return df
