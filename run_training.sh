#!/usr/bin/env bash
set -euo pipefail

# Python environment. Set CONDA_ENV_NAME="" to use the currently active Python.
CONDA_ENV_NAME="${CONDA_ENV_NAME-pytorch}"
if [[ -n "${CONDA_ENV_NAME}" ]]; then
  PYTHON_CMD=(conda run --no-capture-output -n "${CONDA_ENV_NAME}" python)
else
  PYTHON_CMD=(python)
fi

# Common parameters
MODEL_TYPE="${MODEL_TYPE:-deep}"          # deep | lightgbm
CONFIG="${CONFIG:-configs/default.yaml}"
DATA_DIR="${DATA_DIR:-data/raw}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/current}"
SEED="${SEED:-42}"
THRESHOLD="${THRESHOLD:-0.50}"
SAMPLE_SIZE="${SAMPLE_SIZE:-0}"           # 0 = all students
SEQUENCE_LENGTH="${SEQUENCE_LENGTH:-1}"   # keep 1 until control students have comparable history

# Deep GRU gated-fusion parameters
BATCH_SIZE="${BATCH_SIZE:-256}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
MAX_EPOCHS="${MAX_EPOCHS:-100}"
HIDDEN_DIM="${HIDDEN_DIM:-128}"
EMBEDDING_DIM="${EMBEDDING_DIM:-16}"
DROPOUT="${DROPOUT:-0.20}"
RECURRENT_LAYERS="${RECURRENT_LAYERS:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
DEVICE="${DEVICE:-auto}"                  # auto | cpu | cuda

# LightGBM parameters
NUM_LEAVES="${NUM_LEAVES:-31}"
LGB_LEARNING_RATE="${LGB_LEARNING_RATE:-0.03}"
N_ESTIMATORS="${N_ESTIMATORS:-2000}"
EARLY_STOPPING_ROUNDS="${EARLY_STOPPING_ROUNDS:-100}"
REBUILD_COURSE_CACHE="${REBUILD_COURSE_CACHE:-0}"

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
