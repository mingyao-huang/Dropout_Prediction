from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from data_loader import load_training_data
from evaluate import compute_metrics, save_predictions
from feature_engineering import build_course_context_features, build_current_model_table
from split_data import split_train_val_test
from utils import ensure_dir, ensure_output_dirs, get_config, save_json, set_seed


def _stratified_sample(df: pd.DataFrame, label_col: str, sample_size: int, seed: int) -> pd.DataFrame:
    if sample_size <= 0 or sample_size >= len(df):
        return df
    _, sampled = train_test_split(
        df,
        test_size=sample_size,
        random_state=seed,
        stratify=df[label_col],
    )
    return sampled.reset_index(drop=True)


def prepare_datasets(config: dict[str, Any], args: Any):
    data_dir = getattr(args, "data_dir", get_config(config, "runtime.data_dir", "data/raw"))
    debug_rows = getattr(args, "debug_rows", None)
    output_dir = Path(getattr(args, "output_dir", get_config(config, "runtime.output_dir", "outputs")))
    processed_dir = output_dir / "processed"
    config.setdefault("runtime", {})["processed_dir"] = str(processed_dir)

    raw = load_training_data(data_dir, config, debug_rows=debug_rows)
    course_context = build_course_context_features(raw["course_path"], config)
    full_df = build_current_model_table(
        raw["student_info"],
        raw["behavior"],
        course_context,
        raw["labels"],
        config,
    )

    label_col = get_config(config, "data.label_col", "是否辍学")
    id_col = get_config(config, "data.id_col", "学号")
    seed = int(getattr(args, "seed", get_config(config, "split.seed", 42)))
    sample_size = int(getattr(args, "sample_size", 0) or 0)
    if sample_size:
        full_df = _stratified_sample(full_df, label_col, sample_size, seed)
        print(f"启用分层抽样：保留 {len(full_df)} 名学生")

    selected_ids = set(full_df[id_col].astype(str))
    behavior_df = raw["behavior"][raw["behavior"][id_col].astype(str).isin(selected_ids)].copy()
    split_cfg = config.get("split", {})
    train_df, val_df, test_df = split_train_val_test(
        full_df,
        label_col,
        train_ratio=float(split_cfg.get("train_ratio", 0.8)),
        val_ratio=float(split_cfg.get("val_ratio", 0.1)),
        test_ratio=float(split_cfg.get("test_ratio", 0.1)),
        seed=seed,
    )

    ensure_dir(processed_dir)
    full_df.to_csv(processed_dir / "full_features.csv", index=False, encoding="utf-8-sig")
    train_df.to_csv(processed_dir / "train.csv", index=False, encoding="utf-8-sig")
    val_df.to_csv(processed_dir / "val.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(processed_dir / "test.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "students": len(full_df),
        "behavior_rows": len(behavior_df),
        "positive": int(full_df[label_col].sum()),
        "negative": int((full_df[label_col] == 0).sum()),
        "train": len(train_df),
        "val": len(val_df),
        "test": len(test_df),
        "feature_count": len(full_df.columns) - 2,
        "temporal_max_sequence_length": int(get_config(config, "temporal.max_sequence_length", 1)),
        "absolute_term_used_as_feature": False,
    }
    save_json(manifest, processed_dir / "dataset_manifest.json")
    print(
        f"数据集准备完成：students={len(full_df)}, behavior_rows={len(behavior_df)}, "
        f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )
    return train_df, val_df, test_df, behavior_df


def run_lightgbm_pipeline(config: dict[str, Any], args: Any) -> dict[str, Any] | None:
    from models.lightgbm_model import train_lightgbm

    output_dir = getattr(args, "output_dir", get_config(config, "runtime.output_dir", "outputs"))
    ensure_output_dirs(output_dir)
    train_df, val_df, test_df, _ = prepare_datasets(config, args)
    if getattr(args, "skip_train", False):
        print("已启用 --skip_train：仅完成数据读取、特征工程和数据集划分。")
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
            losses.append(float(criterion(logits, batch["label"]).detach().cpu().item()))
    return float(np.mean(losses)) if losses else 0.0


def run_deep_pipeline(config: dict[str, Any], args: Any) -> dict[str, Any] | None:
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from models.deep_model import DropoutDataset, GatedFusionModel
    from preprocessing import DeepPreprocessor

    output_dir = Path(getattr(args, "output_dir", get_config(config, "runtime.output_dir", "outputs")))
    dirs = ensure_output_dirs(output_dir)
    train_df, val_df, test_df, behavior_df = prepare_datasets(config, args)
    if getattr(args, "skip_train", False):
        print("已启用 --skip_train：仅完成数据读取、特征工程和数据集划分。")
        return None

    label_col = get_config(config, "data.label_col", "是否辍学")
    id_col = get_config(config, "data.id_col", "学号")
    deep_cfg = config.get("deep", {})
    seed = int(getattr(args, "seed", get_config(config, "split.seed", 42)))
    threshold = float(getattr(args, "threshold", deep_cfg.get("threshold", 0.5)))
    set_seed(seed)

    preprocessor = DeepPreprocessor(
        id_col=id_col,
        label_col=label_col,
        max_sequence_length=int(get_config(config, "temporal.max_sequence_length", 1)),
        config=config,
    )
    train_data = preprocessor.fit_transform(train_df, behavior_df)
    val_data = preprocessor.transform(val_df, behavior_df)
    test_data = preprocessor.transform(test_df, behavior_df)
    preprocessor.clear_runtime_cache()
    joblib.dump(preprocessor, dirs["models"] / "deep_preprocessor.pkl")

    batch_size = int(deep_cfg.get("batch_size", 256))
    num_workers = int(deep_cfg.get("num_workers", 0))
    train_loader = DataLoader(
        DropoutDataset(train_data), batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        DropoutDataset(val_data), batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        DropoutDataset(test_data), batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    requested_device = str(deep_cfg.get("device", "auto")).lower()
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
    print(f"深度模型训练设备：{device}")
    model = GatedFusionModel(
        preprocessor.cat_cardinalities,
        len(preprocessor.static_num_cols),
        len(preprocessor.dynamic_num_cols),
        embedding_dim=int(deep_cfg.get("embedding_dim", 16)),
        hidden_dim=int(deep_cfg.get("hidden_dim", 128)),
        dropout=float(deep_cfg.get("dropout", 0.2)),
        recurrent_layers=int(deep_cfg.get("recurrent_layers", 1)),
        bidirectional=bool(deep_cfg.get("bidirectional", False)),
    ).to(device)

    y_train = train_df[label_col].astype(int)
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    pos_weight_value = neg / pos if pos > 0 else 1.0
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight_value, device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(deep_cfg.get("learning_rate", 0.001)),
        weight_decay=float(deep_cfg.get("weight_decay", 0.0001)),
    )

    best_auc = -np.inf
    best_state = None
    patience = int(deep_cfg.get("early_stopping_patience", 10))
    gradient_clip = float(deep_cfg.get("gradient_clip", 5.0))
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        val_prob, val_y, _, _ = _predict_deep(model, val_loader, device)
        val_metrics = compute_metrics(val_y, val_prob, threshold)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else 0.0,
            "val_loss": _evaluate_loss(model, val_loader, criterion, device),
            **{f"val_{key}": value for key, value in val_metrics.items() if key != "confusion_matrix"},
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
    save_predictions(
        val_ids, val_y, val_prob, dirs["predictions"] / "deep_val_predictions.csv", threshold, id_col, label_col
    )
    save_predictions(
        test_ids, test_y, test_prob, dirs["predictions"] / "deep_test_predictions.csv", threshold, id_col, label_col
    )

    gate_stats = {
        "mean_static_gate": float(gates["gate_static"].mean()),
        "mean_dynamic_gate": float(gates["gate_dynamic"].mean()),
        "mean_static_gate_per_dim": gates["gate_static"].mean(axis=0).tolist(),
        "mean_dynamic_gate_per_dim": gates["gate_dynamic"].mean(axis=0).tolist(),
    }
    save_json(gate_stats, dirs["logs"] / "deep_gate_statistics.json")
    metrics = {"model_type": "deep_gru_gated", "val": val_metrics, "test": test_metrics}
    save_json(metrics, dirs["logs"] / "deep_metrics.json")
    print(
        f"GRU门控模型完成：val_auc={val_metrics['roc_auc']:.4f}, "
        f"test_auc={test_metrics['roc_auc']:.4f}, test_f1={test_metrics['f1']:.4f}"
    )
    return metrics


def run_training(model_type: str, config: dict[str, Any], args: Any):
    seed = int(getattr(args, "seed", get_config(config, "split.seed", 42)))
    set_seed(seed)
    if model_type == "lightgbm":
        return run_lightgbm_pipeline(config, args)
    if model_type == "deep":
        return run_deep_pipeline(config, args)
    raise ValueError(f"不支持的模型类型：{model_type}")
