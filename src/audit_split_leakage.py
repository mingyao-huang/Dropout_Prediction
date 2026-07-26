from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score


ID_COL = "学号"
LABEL_COL = "是否辍学"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="审计训练/验证/测试划分与潜在数据泄漏")
    parser.add_argument("--processed_dir", default="outputs/lightgbm_full/processed")
    parser.add_argument("--output", default="outputs/leakage_audit.txt")
    return parser.parse_args()


def load_split(processed_dir: Path, name: str) -> pd.DataFrame:
    path = processed_dir / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"未找到划分文件：{path}")
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={ID_COL: str}, low_memory=False)
    if ID_COL not in df.columns or LABEL_COL not in df.columns:
        raise KeyError(f"{path} 必须包含 {ID_COL} 和 {LABEL_COL}")
    df[ID_COL] = df[ID_COL].astype(str).str.strip()
    return df


def overlap_count(left: pd.DataFrame, right: pd.DataFrame) -> int:
    return len(set(left[ID_COL]) & set(right[ID_COL]))


def seen_rate(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> float | None:
    if any(column not in train.columns or column not in test.columns for column in columns):
        return None
    train_keys = set(map(tuple, train[columns].fillna("<NA>").astype(str).to_numpy()))
    test_keys = list(map(tuple, test[columns].fillna("<NA>").astype(str).to_numpy()))
    return sum(key in train_keys for key in test_keys) / len(test_keys) if test_keys else 0.0


def feature_hash_overlap(train: pd.DataFrame, test: pd.DataFrame) -> tuple[int, float]:
    feature_columns = [column for column in train.columns if column not in (ID_COL, LABEL_COL)]
    train_hashes = set(pd.util.hash_pandas_object(train[feature_columns], index=False).astype(str))
    test_hashes = pd.util.hash_pandas_object(test[feature_columns], index=False).astype(str)
    count = int(test_hashes.isin(train_hashes).sum())
    return count, count / len(test) if len(test) else 0.0


def format_distribution(df: pd.DataFrame) -> str:
    positive = int(df[LABEL_COL].sum())
    return f"总数={len(df)}，辍学={positive}，未辍学={len(df) - positive}，辍学率={positive / len(df):.2%}"


def main() -> None:
    args = parse_args()
    processed_dir = Path(args.processed_dir)
    train = load_split(processed_dir, "train")
    val = load_split(processed_dir, "val")
    test = load_split(processed_dir, "test")
    full = pd.concat([train, val, test], ignore_index=True)

    train_test_feature_duplicates, train_test_feature_duplicate_rate = feature_hash_overlap(train, test)
    lines = [
        "训练数据划分与潜在泄漏审计",
        "",
        "一、划分完整性",
        f"训练集：{format_distribution(train)}",
        f"验证集：{format_distribution(val)}",
        f"测试集：{format_distribution(test)}",
        f"训练集重复学号：{int(train[ID_COL].duplicated().sum())}",
        f"验证集重复学号：{int(val[ID_COL].duplicated().sum())}",
        f"测试集重复学号：{int(test[ID_COL].duplicated().sum())}",
        f"训练∩验证学号数：{overlap_count(train, val)}",
        f"训练∩测试学号数：{overlap_count(train, test)}",
        f"验证∩测试学号数：{overlap_count(val, test)}",
        f"测试集中与训练集特征完全相同的样本数：{train_test_feature_duplicates}（{train_test_feature_duplicate_rate:.2%}）",
        "",
        "二、群组信息跨集合重叠",
    ]

    for columns, label in [
        (["班级信息"], "测试学生班级在训练集出现比例"),
        (["学院代码"], "测试学生学院在训练集出现比例"),
        (["分部代码"], "测试学生分部在训练集出现比例"),
        (["学院代码", "班级信息"], "测试学生学院+班级组合在训练集出现比例"),
    ]:
        rate = seen_rate(train, test, columns)
        lines.append(f"{label}：{'字段缺失' if rate is None else f'{rate:.2%}'}")

    lines.extend(["", "三、入学年份与标签关系"])
    if "入学年份" in full.columns:
        year = pd.to_numeric(full["入学年份"], errors="coerce")
        valid = year.notna()
        if valid.any() and full.loc[valid, LABEL_COL].nunique() == 2:
            auc = roc_auc_score(full.loc[valid, LABEL_COL], year[valid])
            lines.append(f"仅使用入学年份区分标签的方向无关AUC：{max(auc, 1 - auc):.4f}")
        year_table = (
            full.assign(入学年份_numeric=year)
            .dropna(subset=["入学年份_numeric"])
            .groupby("入学年份_numeric")[LABEL_COL]
            .agg(["count", "sum", "mean"])
            .reset_index()
        )
        for year_value, count, dropout_sum, dropout_rate in year_table.itertuples(index=False, name=None):
            lines.append(
                f"{int(year_value)}年：总数={int(count)}，辍学={int(dropout_sum)}，辍学率={dropout_rate:.2%}"
            )
    else:
        lines.append("缺少入学年份字段")

    lines.extend(
        [
            "",
            "四、结论",
            "学号层面的训练/验证/测试交叉为0时，可排除同一学生直接进入多个集合的显式泄漏。",
            "但随机按学生划分会让相同班级、学院、分部和入学批次同时进入训练集与测试集。",
            "当前辍学样本主要来自单独提供的历史辍学数据，未辍学样本主要来自25秋活跃学生，来源与标签高度绑定。",
            "因此当前高指标包含明显的批次/来源混杂，不能解释为对未来新批次学生的真实泛化能力。",
        ]
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
