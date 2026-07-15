from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def split_train_val_test(df: pd.DataFrame, label_col: str, seed: int = 42):
    if label_col not in df.columns:
        raise KeyError(f"未找到标签字段：{label_col}")

    y = df[label_col]
    distribution = y.value_counts(dropna=False).to_dict()
    if y.isna().any() or y.nunique() < 2 or y.value_counts().min() < 2:
        raise ValueError(f"无法按标签分层划分数据集，请检查标签分布：{distribution}")

    train_val, test = train_test_split(
        df,
        test_size=0.1,
        random_state=seed,
        stratify=y,
    )

    train_val_y = train_val[label_col]
    if train_val_y.nunique() < 2 or train_val_y.value_counts().min() < 2:
        raise ValueError(f"无法从 train_val 中继续分层划分验证集，请检查标签分布：{train_val_y.value_counts().to_dict()}")
    train, val = train_test_split(
        train_val,
        test_size=1 / 9,
        random_state=seed,
        stratify=train_val_y,
    )

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )
