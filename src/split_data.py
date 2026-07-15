from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def split_train_val_test(
    df: pd.DataFrame,
    label_col: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
):
    if label_col not in df.columns:
        raise KeyError(f"未找到标签字段：{label_col}")
    total = train_ratio + val_ratio + test_ratio
    if min(train_ratio, val_ratio, test_ratio) <= 0 or abs(total - 1.0) > 1e-8:
        raise ValueError("train_ratio、val_ratio、test_ratio 必须均大于0且总和为1")

    y = df[label_col]
    distribution = y.value_counts(dropna=False).to_dict()
    if y.isna().any() or y.nunique() < 2 or y.value_counts().min() < 2:
        raise ValueError(f"无法按标签分层划分数据集，请检查标签分布：{distribution}")

    train_val, test = train_test_split(
        df,
        test_size=test_ratio,
        random_state=seed,
        shuffle=True,
        stratify=y,
    )
    relative_val_ratio = val_ratio / (train_ratio + val_ratio)
    train, val = train_test_split(
        train_val,
        test_size=relative_val_ratio,
        random_state=seed,
        shuffle=True,
        stratify=train_val[label_col],
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
