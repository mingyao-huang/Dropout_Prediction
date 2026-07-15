from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from feature_engineering import (
    BEHAVIOR_DERIVED_COLUMNS,
    BEHAVIOR_LOG_COLUMNS,
    BEHAVIOR_NUMERIC_COLUMNS,
    CREDIT_FEATURE_COLUMNS,
    DISCIPLINE_FEATURE_COLUMNS,
    GRADE_FEATURE_COLUMNS,
    LIVE_FEATURE_COLUMNS,
    STATIC_CATEGORICAL_COLUMNS,
    STUDENT_BASIC_NUMERIC_COLUMNS,
    TRANSFER_FEATURE_COLUMNS,
)


STATIC_CAT_COLUMNS = STATIC_CATEGORICAL_COLUMNS
STATIC_NUMERIC_COLUMNS = (
    STUDENT_BASIC_NUMERIC_COLUMNS + CREDIT_FEATURE_COLUMNS + TRANSFER_FEATURE_COLUMNS + DISCIPLINE_FEATURE_COLUMNS
)
BEHAVIOR_FEATURE_COLUMNS = BEHAVIOR_NUMERIC_COLUMNS + BEHAVIOR_DERIVED_COLUMNS + [
    f"log1p_{col}" for col in BEHAVIOR_LOG_COLUMNS
]
GRADE_NUMERIC_COLUMNS = GRADE_FEATURE_COLUMNS
LIVE_NUMERIC_COLUMNS = LIVE_FEATURE_COLUMNS
DYNAMIC_NUMERIC_COLUMNS = BEHAVIOR_FEATURE_COLUMNS + GRADE_NUMERIC_COLUMNS + LIVE_NUMERIC_COLUMNS


def _existing(columns: list[str], df: pd.DataFrame) -> list[str]:
    return [col for col in columns if col in df.columns]


class LightGBMPreprocessor:
    def __init__(self, id_col: str = "学号", label_col: str = "是否辍学"):
        self.id_col = id_col
        self.label_col = label_col
        self.feature_columns_: list[str] = []
        self.categorical_columns_: list[str] = []
        self.numeric_columns_: list[str] = []
        self.transformer_: ColumnTransformer | None = None

    def fit(self, df: pd.DataFrame) -> "LightGBMPreprocessor":
        drop_cols = {self.id_col, self.label_col}
        self.feature_columns_ = [col for col in df.columns if col not in drop_cols]
        self.categorical_columns_ = [
            col
            for col in self.feature_columns_
            if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])
        ]
        self.numeric_columns_ = [col for col in self.feature_columns_ if col not in self.categorical_columns_]
        try:
            ordinal_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=-1,
            )
        except TypeError:
            ordinal_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

        self.transformer_ = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                    self.numeric_columns_,
                ),
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="constant", fill_value="未知")),
                            ("ordinal", ordinal_encoder),
                        ]
                    ),
                    self.categorical_columns_,
                ),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        self.transformer_.fit(df[self.feature_columns_])
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.transformer_ is None:
            raise RuntimeError("LightGBMPreprocessor has not been fitted.")
        return self.transformer_.transform(df[self.feature_columns_])

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        self.fit(df)
        return self.transform(df)

    def get_feature_names(self) -> list[str]:
        return self.numeric_columns_ + self.categorical_columns_


@dataclass
class DeepPreprocessor:
    id_col: str = "学号"
    label_col: str = "是否辍学"
    static_cat_cols: list[str] = field(default_factory=list)
    static_num_cols: list[str] = field(default_factory=list)
    dynamic_num_cols: list[str] = field(default_factory=list)
    vocabs: dict[str, dict[str, int]] = field(default_factory=dict)
    num_medians: dict[str, float] = field(default_factory=dict)
    static_scaler: StandardScaler = field(default_factory=StandardScaler)
    dynamic_scaler: StandardScaler = field(default_factory=StandardScaler)

    def _select_columns(self, train_df: pd.DataFrame) -> None:
        self.static_cat_cols = _existing(STATIC_CAT_COLUMNS, train_df)
        self.static_num_cols = _existing(STATIC_NUMERIC_COLUMNS, train_df)
        base_exclude = {self.id_col, self.label_col, *self.static_cat_cols, *self.static_num_cols}
        preferred_dynamic = _existing(DYNAMIC_NUMERIC_COLUMNS, train_df)
        dynamic = list(dict.fromkeys(preferred_dynamic))
        for col in train_df.columns:
            if col in base_exclude or col in dynamic:
                continue
            numeric = pd.to_numeric(train_df[col], errors="coerce")
            if numeric.notna().any():
                dynamic.append(col)
        self.dynamic_num_cols = dynamic

    def _fit_vocabs(self, df: pd.DataFrame) -> None:
        self.vocabs = {}
        for col in self.static_cat_cols:
            values = df[col].astype("string").fillna("<NA>").str.strip().replace({"": "<NA>"})
            vocab = {"<NA>": 0, "<UNK>": 1}
            for value in values.drop_duplicates().tolist():
                if value not in vocab:
                    vocab[value] = len(vocab)
            self.vocabs[col] = vocab

    def _numeric_matrix(self, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
        if not cols:
            return np.zeros((len(df), 0), dtype=np.float32)
        arr = df[cols].apply(pd.to_numeric, errors="coerce")
        for col in cols:
            arr[col] = arr[col].fillna(self.num_medians.get(col, 0.0))
        return arr.to_numpy(dtype=np.float32)

    def _fit_numeric(self, df: pd.DataFrame) -> None:
        for col in self.static_num_cols + self.dynamic_num_cols:
            median = pd.to_numeric(df[col], errors="coerce").median()
            self.num_medians[col] = 0.0 if pd.isna(median) else float(median)
        self.static_scaler.fit(self._numeric_matrix(df, self.static_num_cols))
        self.dynamic_scaler.fit(self._numeric_matrix(df, self.dynamic_num_cols))

    def _cat_matrix(self, df: pd.DataFrame) -> np.ndarray:
        if not self.static_cat_cols:
            return np.zeros((len(df), 0), dtype=np.int64)
        matrices = []
        for col in self.static_cat_cols:
            vocab = self.vocabs[col]
            values = df[col].astype("string").fillna("<NA>").str.strip().replace({"": "<NA>"})
            matrices.append(values.map(lambda value: vocab.get(value, vocab["<UNK>"])).to_numpy(dtype=np.int64))
        return np.stack(matrices, axis=1)

    def fit_transform(self, train_df: pd.DataFrame) -> dict[str, Any]:
        self._select_columns(train_df)
        self._fit_vocabs(train_df)
        self._fit_numeric(train_df)
        return self.transform(train_df)

    def transform(self, df: pd.DataFrame) -> dict[str, Any]:
        return {
            "static_cat": self._cat_matrix(df),
            "static_num": self.static_scaler.transform(self._numeric_matrix(df, self.static_num_cols)).astype(np.float32),
            "dynamic_num": self.dynamic_scaler.transform(self._numeric_matrix(df, self.dynamic_num_cols)).astype(np.float32),
            "label": df[self.label_col].to_numpy(dtype=np.float32) if self.label_col in df.columns else None,
            "id": df[self.id_col].astype(str).tolist(),
        }

    @property
    def cat_cardinalities(self) -> list[int]:
        return [len(self.vocabs[col]) for col in self.static_cat_cols]
