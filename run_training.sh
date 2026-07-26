#!/usr/bin/env bash
set -euo pipefail

# Python environment. Use an empty string to use the currently active Python.
CONDA_ENV_NAME="pytorch"
if [[ -n "${CONDA_ENV_NAME}" ]]; then
  PYTHON_CMD=(conda run --no-capture-output -n "${CONDA_ENV_NAME}" python)
else
  PYTHON_CMD=(python)
fi

# Common parameters
MODEL_TYPE="deep"          # deep | lightgbm
CONFIG="configs/default.yaml"
DATA_DIR="data/raw"
OUTPUT_DIR="outputs/current"
SEED="42"
THRESHOLD="0.50"
SAMPLE_SIZE="0"            # 0 = all students
SEQUENCE_LENGTH="1"        # keep 1 until control students have comparable history

# Deep GRU gated-fusion parameters
BATCH_SIZE="256"
LEARNING_RATE="0.001"
MAX_EPOCHS="100"
HIDDEN_DIM="128"
EMBEDDING_DIM="16"
DROPOUT="0.20"
RECURRENT_LAYERS="1"
NUM_WORKERS="0"
DEVICE="auto"              # auto | cpu | cuda

# LightGBM parameters
NUM_LEAVES="31"
LGB_LEARNING_RATE="0.03"
N_ESTIMATORS="2000"
EARLY_STOPPING_ROUNDS="100"
REBUILD_COURSE_CACHE="0"

EXTRA_ARGS=()
if [[ "${REBUILD_COURSE_CACHE}" == "1" ]]; then
  EXTRA_ARGS+=(--rebuild_course_cache)
fi

"${PYTHON_CMD[@]}" -u src/main.py \
  --model_type "${MODEL_TYPE}" \
  --config "${CONFIG}" \
  --data_dir "${DATA_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --seed "${SEED}" \
  --threshold "${THRESHOLD}" \
  --sample_size "${SAMPLE_SIZE}" \
  --sequence_length "${SEQUENCE_LENGTH}" \
  --batch_size "${BATCH_SIZE}" \
  --learning_rate "${LEARNING_RATE}" \
  --max_epochs "${MAX_EPOCHS}" \
  --hidden_dim "${HIDDEN_DIM}" \
  --embedding_dim "${EMBEDDING_DIM}" \
  --dropout "${DROPOUT}" \
  --recurrent_layers "${RECURRENT_LAYERS}" \
  --num_workers "${NUM_WORKERS}" \
  --device "${DEVICE}" \
  --num_leaves "${NUM_LEAVES}" \
  --lgb_learning_rate "${LGB_LEARNING_RATE}" \
  --n_estimators "${N_ESTIMATORS}" \
  --early_stopping_rounds "${EARLY_STOPPING_ROUNDS}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
