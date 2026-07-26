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
    BEHAVIOR_TIMESTEP_COLUMNS,
    COURSE_CONTEXT_FEATURE_COLUMNS,
    STATIC_CATEGORICAL_COLUMNS,
    STUDENT_BASIC_NUMERIC_COLUMNS,
    build_behavior_timestep_features,
)


STATIC_CAT_COLUMNS = STATIC_CATEGORICAL_COLUMNS
STATIC_NUMERIC_COLUMNS = STUDENT_BASIC_NUMERIC_COLUMNS + COURSE_CONTEXT_FEATURE_COLUMNS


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
            raise RuntimeError("LightGBMPreprocessor 尚未拟合")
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
    max_sequence_length: int = 1
    config: dict[str, Any] = field(default_factory=dict)
    static_cat_cols: list[str] = field(default_factory=list)
    static_num_cols: list[str] = field(default_factory=list)
    dynamic_num_cols: list[str] = field(default_factory=lambda: list(BEHAVIOR_TIMESTEP_COLUMNS))
    vocabs: dict[str, dict[str, int]] = field(default_factory=dict)
    static_medians: dict[str, float] = field(default_factory=dict)
    dynamic_medians: dict[str, float] = field(default_factory=dict)
    static_scaler: StandardScaler = field(default_factory=StandardScaler)
    dynamic_scaler: StandardScaler = field(default_factory=StandardScaler)
    _behavior_cache: pd.DataFrame | None = field(default=None, init=False, repr=False)

    def _select_static_columns(self, train_df: pd.DataFrame) -> None:
        self.static_cat_cols = _existing(STATIC_CAT_COLUMNS, train_df)
        self.static_num_cols = _existing(STATIC_NUMERIC_COLUMNS, train_df)

    def _fit_vocabs(self, df: pd.DataFrame) -> None:
        self.vocabs = {}
        for col in self.static_cat_cols:
            values = df[col].astype("string").fillna("<NA>").str.strip().replace({"": "<NA>"})
            vocab = {"<NA>": 0, "<UNK>": 1}
            for value in values.drop_duplicates().tolist():
                if value not in vocab:
                    vocab[value] = len(vocab)
            self.vocabs[col] = vocab

    @staticmethod
    def _fit_medians(df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
        medians: dict[str, float] = {}
        for col in cols:
            median = pd.to_numeric(df[col], errors="coerce").median()
            medians[col] = 0.0 if pd.isna(median) else float(median)
        return medians

    @staticmethod
    def _numeric_matrix(df: pd.DataFrame, cols: list[str], medians: dict[str, float]) -> np.ndarray:
        if not cols:
            return np.zeros((len(df), 0), dtype=np.float32)
        values = df[cols].apply(pd.to_numeric, errors="coerce")
        for col in cols:
            values[col] = values[col].fillna(medians.get(col, 0.0))
        return values.to_numpy(dtype=np.float32)

    def _cat_matrix(self, df: pd.DataFrame) -> np.ndarray:
        if not self.static_cat_cols:
            return np.zeros((len(df), 0), dtype=np.int64)
        matrices = []
        for col in self.static_cat_cols:
            vocab = self.vocabs[col]
            values = df[col].astype("string").fillna("<NA>").str.strip().replace({"": "<NA>"})
            matrices.append(values.map(lambda value: vocab.get(value, vocab["<UNK>"])).to_numpy(dtype=np.int64))
        return np.stack(matrices, axis=1)

    def _behavior_steps(self, behavior_df: pd.DataFrame, student_ids: set[str]) -> pd.DataFrame:
        if self._behavior_cache is None:
            self._behavior_cache = build_behavior_timestep_features(behavior_df, self.config)
        steps = self._behavior_cache
        steps = steps[steps[self.id_col].astype(str).isin(student_ids)].copy()
        return steps

    def fit_transform(self, train_df: pd.DataFrame, behavior_df: pd.DataFrame) -> dict[str, Any]:
        self.max_sequence_length = max(1, int(self.max_sequence_length))
        self._select_static_columns(train_df)
        self._fit_vocabs(train_df)
        self.static_medians = self._fit_medians(train_df, self.static_num_cols)
        static_matrix = self._numeric_matrix(train_df, self.static_num_cols, self.static_medians)
        self.static_scaler.fit(static_matrix)

        train_ids = set(train_df[self.id_col].astype(str))
        steps = self._behavior_steps(behavior_df, train_ids)
        if steps.empty:
            raise ValueError("训练集没有可用的学期行为记录")
        self.dynamic_medians = self._fit_medians(steps, self.dynamic_num_cols)
        dynamic_matrix = self._numeric_matrix(steps, self.dynamic_num_cols, self.dynamic_medians)
        self.dynamic_scaler.fit(dynamic_matrix)
        return self.transform(train_df, behavior_df)

    def _sequence_arrays(self, df: pd.DataFrame, behavior_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        ids = df[self.id_col].astype(str).tolist()
        steps = self._behavior_steps(behavior_df, set(ids))
        steps = steps.sort_values([self.id_col, "学期排序"])
        steps = steps.groupby(self.id_col, group_keys=False, sort=False).tail(self.max_sequence_length).copy()
        num_features = len(self.dynamic_num_cols)
        sequences = np.zeros((len(ids), self.max_sequence_length, num_features), dtype=np.float32)
        lengths = np.ones(len(ids), dtype=np.int64)
        if steps.empty:
            return sequences, lengths

        id_to_row = {student_id: index for index, student_id in enumerate(ids)}
        row_indices = steps[self.id_col].astype(str).map(id_to_row).to_numpy(dtype=np.int64)
        positions = steps.groupby(self.id_col, sort=False).cumcount().to_numpy(dtype=np.int64)
        matrix = self._numeric_matrix(steps, self.dynamic_num_cols, self.dynamic_medians)
        matrix = self.dynamic_scaler.transform(matrix).astype(np.float32)
        sequences[row_indices, positions] = matrix

        counts = steps.groupby(self.id_col, sort=False).size()
        lengths = pd.Series(ids).map(counts).fillna(1).clip(lower=1).to_numpy(dtype=np.int64)
        return sequences, lengths

    def transform(self, df: pd.DataFrame, behavior_df: pd.DataFrame) -> dict[str, Any]:
        static_num = self._numeric_matrix(df, self.static_num_cols, self.static_medians)
        dynamic_seq, sequence_length = self._sequence_arrays(df, behavior_df)
        return {
            "static_cat": self._cat_matrix(df),
            "static_num": self.static_scaler.transform(static_num).astype(np.float32),
            "dynamic_seq": dynamic_seq,
            "sequence_length": sequence_length,
            "label": df[self.label_col].to_numpy(dtype=np.float32) if self.label_col in df.columns else None,
            "id": df[self.id_col].astype(str).tolist(),
        }

    def clear_runtime_cache(self) -> None:
        self._behavior_cache = None

    @property
    def cat_cardinalities(self) -> list[int]:
        return [len(self.vocabs[col]) for col in self.static_cat_cols]
