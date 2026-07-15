from __future__ import annotations

import argparse

from train import run_training
from utils import load_config, update_config_from_args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="国家开放大学学生辍学预测")
    parser.add_argument("--model_type", choices=["lightgbm", "deep"], default="lightgbm")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data_dir", default="data/raw")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--label_col", default="是否辍学")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--debug_rows", type=int, default=None)
    parser.add_argument("--sample_size", type=int, default=0, help="按标签分层抽取学生数，0表示使用全量")
    parser.add_argument("--sequence_length", type=int, default=None, help="每名学生最多保留的最近学期数")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--embedding_dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--recurrent_layers", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--num_leaves", type=int, default=None)
    parser.add_argument("--lgb_learning_rate", type=float, default=None)
    parser.add_argument("--n_estimators", type=int, default=None)
    parser.add_argument("--early_stopping_rounds", type=int, default=None)
    parser.add_argument("--rebuild_course_cache", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config = update_config_from_args(config, args)
    run_training(args.model_type, config, args)


if __name__ == "__main__":
    main()
