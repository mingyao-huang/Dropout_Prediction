from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def split_train_val_test(df: pd.DataFrame, label_col: str, seed: int = 42):
    if label_col not in df.columns:
        raise KeyError(f"未找到标签字段：{label_col}")

    y = df[label_col]
    can_stratify = y.nunique() > 1 and y.value_counts().min() >= 2
    stratify = y if can_stratify else None

    train_val, test = train_test_split(
        df,
        test_size=0.1,
        random_state=seed,
        stratify=stratify,
    )

    train_val_y = train_val[label_col]
    can_stratify_train_val = train_val_y.nunique() > 1 and train_val_y.value_counts().min() >= 2
    train, val = train_test_split(
        train_val,
        test_size=1 / 9,
        random_state=seed,
        stratify=train_val_y if can_stratify_train_val else None,
    )

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )
