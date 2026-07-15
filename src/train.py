from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from data_loader import load_raw_data
from evaluate import compute_metrics, save_predictions
from feature_engineering import (
    build_dynamic_side_features,
    build_student_side_features,
    merge_all_features,
)
from split_data import split_train_val_test
from utils import ensure_dir, ensure_output_dirs, get_config, save_json, set_seed


def prepare_datasets(config: dict[str, Any], args: Any):
    data_dir = getattr(args, "data_dir", get_config(config, "runtime.data_dir", "data/raw"))
    debug_rows = getattr(args, "debug_rows", None)
    processed_dir = Path("data/processed")
    config.setdefault("runtime", {})["processed_dir"] = str(processed_dir)

    raw = load_raw_data(data_dir, config, debug_rows=debug_rows)
    student_basic, credit_features, transfer_features, discipline_features = build_student_side_features(
        raw["student_info"],
        raw["credits"],
        raw["transfer"],
        raw["discipline"],
        config,
    )
    behavior_features, grade_features, live_features = build_dynamic_side_features(
        raw["behavior"],
        raw["grades"],
        raw["live"],
        raw["courses"],
        student_basic,
        config,
    )
    full_df = merge_all_features(
        student_basic,
        credit_features,
        transfer_features,
        discipline_features,
        behavior_features,
        grade_features,
        live_features,
        raw["labels"],
        config,
    )

    label_col = get_config(config, "data.label_col", "是否辍学")
    seed = int(getattr(args, "seed", get_config(config, "split.seed", 42)))
    train_df, val_df, test_df = split_train_val_test(full_df, label_col, seed)

    ensure_dir(processed_dir)
    train_df.to_csv(processed_dir / "train.csv", index=False, encoding="utf-8-sig")
    val_df.to_csv(processed_dir / "val.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(processed_dir / "test.csv", index=False, encoding="utf-8-sig")
    print(f"数据集划分完成：train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    return train_df, val_df, test_df


def run_lightgbm_pipeline(config: dict[str, Any], args: Any) -> dict[str, Any] | None:
    from models.lightgbm_model import train_lightgbm

    output_dir = getattr(args, "output_dir", get_config(config, "runtime.output_dir", "outputs"))
    ensure_output_dirs(output_dir)
    train_df, val_df, test_df = prepare_datasets(config, args)
    if getattr(args, "skip_train", False):
        print("已启用 --skip_train：仅完成数据读取、特征工程、合并和划分。")
        return None
    label_col = get_config(config, "data.label_col", "是否辍学")
    id_col = get_config(config, "data.id_col", "学号")
    threshold = float(getattr(args, "threshold", get_config(config, "lightgbm.threshold", 0.5)))
    seed = int(getattr(args, "seed", get_config(config, "split.seed", 42)))
    return train_lightgbm(train_df, val_df, test_df, config, output_dir, label_col, id_col, threshold, seed)


def _move_to_device(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}


def _predict_deep(model: Any, loader: Any, device: Any):
    import torch

    model.eval()
    probs: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    ids: list[str] = []
    static_gates: list[np.ndarray] = []
    dynamic_gates: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            batch = _move_to_device(batch, device)
            logits, gates = model(batch)
            probs.append(torch.sigmoid(logits).detach().cpu().numpy())
            if "label" in batch:
                labels.append(batch["label"].detach().cpu().numpy())
            ids.extend(batch["id"])
            static_gates.append(gates["gate_static"].detach().cpu().numpy())
            dynamic_gates.append(gates["gate_dynamic"].detach().cpu().numpy())
    return (
        np.concatenate(probs),
        np.concatenate(labels) if labels else np.array([]),
        ids,
        {
            "gate_static": np.concatenate(static_gates, axis=0),
            "gate_dynamic": np.concatenate(dynamic_gates, axis=0),
        },
    )


def _evaluate_loss(model: Any, loader: Any, criterion: Any, device: Any) -> float:
    import torch

    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for batch in loader:
            batch = _move_to_device(batch, device)
            logits, _ = model(batch)
            loss = criterion(logits, batch["label"])
            losses.append(float(loss.detach().cpu().item()))
    return float(np.mean(losses)) if losses else 0.0


def run_deep_pipeline(config: dict[str, Any], args: Any) -> dict[str, Any] | None:
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from models.deep_model import DropoutDataset, GatedFusionModel
    from preprocessing import DeepPreprocessor

    output_dir = Path(getattr(args, "output_dir", get_config(config, "runtime.output_dir", "outputs")))
    dirs = ensure_output_dirs(output_dir)
    train_df, val_df, test_df = prepare_datasets(config, args)
    if getattr(args, "skip_train", False):
        print("已启用 --skip_train：仅完成数据读取、特征工程、合并和划分。")
        return None

    label_col = get_config(config, "data.label_col", "是否辍学")
    id_col = get_config(config, "data.id_col", "学号")
    deep_cfg = config.get("deep", {})
    seed = int(getattr(args, "seed", get_config(config, "split.seed", 42)))
    threshold = float(getattr(args, "threshold", deep_cfg.get("threshold", 0.5)))
    set_seed(seed)

    preprocessor = DeepPreprocessor(id_col=id_col, label_col=label_col)
    train_data = preprocessor.fit_transform(train_df)
    val_data = preprocessor.transform(val_df)
    test_data = preprocessor.transform(test_df)
    joblib.dump(preprocessor, dirs["models"] / "deep_preprocessor.pkl")

    batch_size = int(deep_cfg.get("batch_size", 256))
    train_loader = DataLoader(DropoutDataset(train_data), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(DropoutDataset(val_data), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(DropoutDataset(test_data), batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GatedFusionModel(
        preprocessor.cat_cardinalities,
        len(preprocessor.static_num_cols),
        len(preprocessor.dynamic_num_cols),
        embedding_dim=int(deep_cfg.get("embedding_dim", 16)),
        hidden_dim=int(deep_cfg.get("hidden_dim", 128)),
        dropout=float(deep_cfg.get("dropout", 0.2)),
    ).to(device)

    y_train = train_df[label_col].astype(int)
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    pos_weight_value = neg / pos if pos > 0 else 1.0
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_value], device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(deep_cfg.get("learning_rate", 0.001)),
        weight_decay=float(deep_cfg.get("weight_decay", 0.0001)),
    )

    best_auc = -np.inf
    best_state = None
    patience = int(deep_cfg.get("early_stopping_patience", 10))
    no_improve = 0
    rows: list[dict[str, Any]] = []

    for epoch in range(1, int(deep_cfg.get("max_epochs", 100)) + 1):
        model.train()
        losses: list[float] = []
        for batch in tqdm(train_loader, desc=f"epoch {epoch}", leave=False):
            batch = _move_to_device(batch, device)
            optimizer.zero_grad()
            logits, _ = model(batch)
            loss = criterion(logits, batch["label"])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        val_prob, val_y, _, _ = _predict_deep(model, val_loader, device)
        val_metrics = compute_metrics(val_y, val_prob, threshold)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else 0.0,
            "val_loss": _evaluate_loss(model, val_loader, criterion, device),
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
        }
        rows.append(row)

        current_auc = val_metrics["roc_auc"] if val_metrics["roc_auc"] is not None else val_metrics["f1"]
        if current_auc > best_auc:
            best_auc = current_auc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(best_state, dirs["models"] / "deep_model.pt")
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    pd.DataFrame(rows).to_csv(dirs["logs"] / "deep_training_log.csv", index=False, encoding="utf-8-sig")
    if best_state is not None:
        model.load_state_dict(best_state)

    val_prob, val_y, val_ids, _ = _predict_deep(model, val_loader, device)
    test_prob, test_y, test_ids, gates = _predict_deep(model, test_loader, device)
    val_metrics = compute_metrics(val_y, val_prob, threshold)
    test_metrics = compute_metrics(test_y, test_prob, threshold)
    save_predictions(val_ids, val_y, val_prob, dirs["predictions"] / "deep_val_predictions.csv", threshold, id_col, label_col)
    save_predictions(test_ids, test_y, test_prob, dirs["predictions"] / "deep_test_predictions.csv", threshold, id_col, label_col)

    gate_stats = {
        "mean_static_gate": float(gates["gate_static"].mean()),
        "mean_dynamic_gate": float(gates["gate_dynamic"].mean()),
        "mean_static_gate_per_dim": gates["gate_static"].mean(axis=0).tolist(),
        "mean_dynamic_gate_per_dim": gates["gate_dynamic"].mean(axis=0).tolist(),
    }
    save_json(gate_stats, dirs["logs"] / "deep_gate_statistics.json")
    metrics = {"model_type": "deep", "val": val_metrics, "test": test_metrics}
    save_json(metrics, dirs["logs"] / "deep_metrics.json")
    return metrics


def run_training(model_type: str, config: dict[str, Any], args: Any):
    seed = int(getattr(args, "seed", get_config(config, "split.seed", 42)))
    set_seed(seed)
    if model_type == "lightgbm":
        return run_lightgbm_pipeline(config, args)
    if model_type == "deep":
        return run_deep_pipeline(config, args)
    raise ValueError(f"Unsupported model_type: {model_type}")
