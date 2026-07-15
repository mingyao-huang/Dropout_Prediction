from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_engineering import (
    BEHAVIOR_DERIVED_COLUMNS,
    BEHAVIOR_NUMERIC_COLUMNS,
    GRADE_FEATURE_COLUMNS,
    STATIC_CATEGORICAL_COLUMNS,
)


STATIC_NUMERIC_COLUMNS = ["年龄", "入学年份", "已学习年限", "是否本科", "是否专科"]
STATIC_CAT_COLUMNS = STATIC_CATEGORICAL_COLUMNS
BEHAVIOR_FEATURE_COLUMNS = BEHAVIOR_NUMERIC_COLUMNS + BEHAVIOR_DERIVED_COLUMNS + [
    f"log1p_{col}"
    for col in [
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
]
GRADE_NUMERIC_COLUMNS = GRADE_FEATURE_COLUMNS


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
            col for col in self.feature_columns_ if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])
        ]
        self.numeric_columns_ = [col for col in self.feature_columns_ if col not in self.categorical_columns_]

        try:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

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
                            ("onehot", encoder),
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
        if self.transformer_ is None:
            return []
        try:
            return self.transformer_.get_feature_names_out().tolist()
        except Exception:
            return self.feature_columns_


@dataclass
class DeepPreprocessor:
    id_col: str = "学号"
    label_col: str = "是否辍学"
    static_cat_cols: list[str] = field(default_factory=list)
    static_num_cols: list[str] = field(default_factory=list)
    behavior_num_cols: list[str] = field(default_factory=list)
    grade_num_cols: list[str] = field(default_factory=list)
    vocabs: dict[str, dict[str, int]] = field(default_factory=dict)
    num_medians: dict[str, float] = field(default_factory=dict)
    static_scaler: StandardScaler = field(default_factory=StandardScaler)
    behavior_scaler: StandardScaler = field(default_factory=StandardScaler)
    grade_scaler: StandardScaler = field(default_factory=StandardScaler)

    def _select_columns(self, train_df: pd.DataFrame) -> None:
        self.static_cat_cols = _existing(STATIC_CAT_COLUMNS, train_df)
        self.static_num_cols = _existing(STATIC_NUMERIC_COLUMNS, train_df)
        self.behavior_num_cols = _existing(BEHAVIOR_FEATURE_COLUMNS, train_df)
        self.grade_num_cols = _existing(GRADE_NUMERIC_COLUMNS, train_df)

    def _fit_vocabs(self, df: pd.DataFrame) -> None:
        self.vocabs = {}
        for col in self.static_cat_cols:
            values = df[col].astype("string").fillna("<NA>").str.strip().replace({"": "<NA>"})
            vocab = {"<NA>": 0, "<UNK>": 1}
            for value in values.drop_duplicates().tolist():
                if value not in vocab:
                    vocab[value] = len(vocab)
            self.vocabs[col] = vocab

    def _fit_numeric(self, df: pd.DataFrame) -> None:
        all_num_cols = self.static_num_cols + self.behavior_num_cols + self.grade_num_cols
        self.num_medians = {}
        for col in all_num_cols:
            median = pd.to_numeric(df[col], errors="coerce").median()
            self.num_medians[col] = 0.0 if pd.isna(median) else float(median)

        self.static_scaler.fit(self._numeric_matrix(df, self.static_num_cols))
        self.behavior_scaler.fit(self._numeric_matrix(df, self.behavior_num_cols))
        self.grade_scaler.fit(self._numeric_matrix(df, self.grade_num_cols))

    def _numeric_matrix(self, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
        if not cols:
            return np.zeros((len(df), 0), dtype=np.float32)
        arr = df[cols].apply(pd.to_numeric, errors="coerce")
        for col in cols:
            arr[col] = arr[col].fillna(self.num_medians.get(col, 0.0))
        return arr.to_numpy(dtype=np.float32)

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
        static_num = self.static_scaler.transform(self._numeric_matrix(df, self.static_num_cols)).astype(np.float32)
        behavior_num = self.behavior_scaler.transform(self._numeric_matrix(df, self.behavior_num_cols)).astype(np.float32)
        grade_num = self.grade_scaler.transform(self._numeric_matrix(df, self.grade_num_cols)).astype(np.float32)
        labels = df[self.label_col].to_numpy(dtype=np.float32) if self.label_col in df.columns else None
        return {
            "static_cat": self._cat_matrix(df),
            "static_num": static_num,
            "behavior_num": behavior_num,
            "grade_num": grade_num,
            "label": labels,
            "id": df[self.id_col].astype(str).tolist(),
        }

    @property
    def cat_cardinalities(self) -> list[int]:
        return [len(self.vocabs[col]) for col in self.static_cat_cols]

