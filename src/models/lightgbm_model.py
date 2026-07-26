from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import joblib
import pandas as pd

from evaluate import compute_metrics, save_predictions
from preprocessing import LightGBMPreprocessor
from utils import ensure_dir, save_json


def _params(config: dict[str, Any], seed: int) -> dict[str, Any]:
    cfg = config.get("lightgbm", {})
    return {
        "objective": "binary",
        "metric": ["auc", "binary_logloss"],
        "boosting_type": "gbdt",
        "learning_rate": cfg.get("learning_rate", 0.03),
        "num_leaves": cfg.get("num_leaves", 31),
        "max_depth": cfg.get("max_depth", -1),
        "min_child_samples": cfg.get("min_child_samples", 20),
        "subsample": cfg.get("subsample", 0.8),
        "colsample_bytree": cfg.get("colsample_bytree", 0.8),
        "reg_alpha": cfg.get("reg_alpha", 0.0),
        "reg_lambda": cfg.get("reg_lambda", 1.0),
        "n_estimators": cfg.get("n_estimators", 2000),
        "random_state": seed,
        "class_weight": cfg.get("class_weight", "balanced"),
    }


def train_lightgbm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict[str, Any],
    output_dir: str | Path,
    label_col: str = "是否辍学",
    id_col: str = "学号",
    threshold: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    import lightgbm as lgb
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    model_dir = ensure_dir(output_dir / "models")
    pred_dir = ensure_dir(output_dir / "predictions")
    log_dir = ensure_dir(output_dir / "logs")
    fig_dir = ensure_dir(output_dir / "figures")

    preprocessor = LightGBMPreprocessor(id_col=id_col, label_col=label_col)
    x_train_array = preprocessor.fit_transform(train_df)
    feature_names = preprocessor.get_feature_names()
    x_train = pd.DataFrame(x_train_array, columns=feature_names, index=train_df.index)
    x_val = pd.DataFrame(preprocessor.transform(val_df), columns=feature_names, index=val_df.index)
    x_test = pd.DataFrame(preprocessor.transform(test_df), columns=feature_names, index=test_df.index)
    y_train = train_df[label_col].astype(int).to_numpy()
    y_val = val_df[label_col].astype(int).to_numpy()
    y_test = test_df[label_col].astype(int).to_numpy()

    model = lgb.LGBMClassifier(**_params(config, seed))
    callbacks = [
        lgb.early_stopping(config.get("lightgbm", {}).get("early_stopping_rounds", 100)),
        lgb.log_evaluation(period=50),
    ]
    model.fit(
        x_train,
        y_train,
        eval_set=[(x_val, y_val)],
        eval_metric=["auc", "binary_logloss"],
        callbacks=callbacks,
    )

    val_prob = model.predict_proba(x_val)[:, 1]
    test_prob = model.predict_proba(x_test)[:, 1]
    val_metrics = compute_metrics(y_val, val_prob, threshold)
    test_metrics = compute_metrics(y_test, test_prob, threshold)

    save_predictions(val_df[id_col], y_val, val_prob, pred_dir / "lightgbm_val_predictions.csv", threshold, id_col, label_col)
    save_predictions(test_df[id_col], y_test, test_prob, pred_dir / "lightgbm_test_predictions.csv", threshold, id_col, label_col)
    joblib.dump(model, model_dir / "lightgbm_model.pkl")
    joblib.dump(preprocessor, model_dir / "lightgbm_preprocessor.pkl")

    importance = pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
    importance = importance.sort_values("importance", ascending=False)
    importance.to_csv(fig_dir / "lightgbm_feature_importance.csv", index=False, encoding="utf-8-sig")
    top = importance.head(30).sort_values("importance", ascending=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(10, 8))
    plt.barh(top["feature"], top["importance"])
    plt.tight_layout()
    plt.savefig(fig_dir / "lightgbm_feature_importance_top30.png", dpi=150)
    plt.close()

    metrics = {"model_type": "lightgbm", "val": val_metrics, "test": test_metrics}
    save_json(metrics, log_dir / "lightgbm_metrics.json")
    print(
        f"LightGBM完成：val_auc={val_metrics['roc_auc']:.4f}, "
        f"test_auc={test_metrics['roc_auc']:.4f}, test_f1={test_metrics['f1']:.4f}"
    )
    return metrics
