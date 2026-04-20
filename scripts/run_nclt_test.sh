#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

# 直接修改下面这些变量即可。

# -----------------------------
# Dataset / checkpoint config
# -----------------------------
DATASET_PATH="./data/NCLT/"
DATABASE_SEQ="2012-01-15"
QUERY_SEQS="2012-02-04,2012-03-17,2012-06-15,2012-09-28,2012-11-16,2013-02-23"
LOAD_FROM=""
CHECKPOINT_PATH="/mnt/data16t-A/wzb/BEVPlace2_reproduced/runs/stml_nn_20260413_174319_200186/latest.pt"
CKPT="best"
OUTPUT_JSON=""
LOG_DIR="./runs_logs"
RUN_TAG="nclt_test"
SEED="1024"

# -----------------------------
# Eval config
# -----------------------------
CACHE_BATCH_SIZE="128"
THREADS="8"
DEVICE="cuda:3"
GLOBAL_DIM="2048"
ROTATIONS="8"
DESCRIPTOR_BRANCH="global"
NORMALIZE_GLOBAL_DESCRIPTOR="1"
NORMALIZE_PROJ_DESCRIPTOR="1"
EVAL_METRIC="euclidean"
USE_PRETRAINED="0"

mkdir -p "${LOG_DIR}"
TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="${LOG_DIR}/${RUN_TAG}_${TIMESTAMP}.log"

CMD=(
  python -u nclt_test.py
  --dataset_path "${DATASET_PATH}"
  --database_seq "${DATABASE_SEQ}"
  --query_seqs "${QUERY_SEQS}"
  --load_from "${LOAD_FROM}"
  --ckpt "${CKPT}"
  --cache_batch_size "${CACHE_BATCH_SIZE}"
  --threads "${THREADS}"
  --global_dim "${GLOBAL_DIM}"
  --rotations "${ROTATIONS}"
  --descriptor_branch "${DESCRIPTOR_BRANCH}"
  --eval_metric "${EVAL_METRIC}"
  --seed "${SEED}"
)

if [[ -n "${DEVICE}" ]]; then
  CMD+=(--device "${DEVICE}")
fi

if [[ "${NORMALIZE_GLOBAL_DESCRIPTOR}" == "0" ]]; then
  CMD+=(--disable_global_descriptor_l2norm)
fi

if [[ "${NORMALIZE_PROJ_DESCRIPTOR}" == "0" ]]; then
  CMD+=(--disable_proj_descriptor_l2norm)
fi

if [[ -n "${CHECKPOINT_PATH}" ]]; then
  CMD+=(--checkpoint_path "${CHECKPOINT_PATH}")
fi

if [[ "${USE_PRETRAINED}" == "1" ]]; then
  CMD+=(--use_pretrained)
fi

if [[ -n "${OUTPUT_JSON}" ]]; then
  CMD+=(--output_json "${OUTPUT_JSON}")
fi

echo "[INFO] Working directory: ${ROOT_DIR}" | tee "${LOG_FILE}"
echo "[INFO] Log file: ${LOG_FILE}" | tee -a "${LOG_FILE}"
echo "[INFO] Command: ${CMD[*]}" | tee -a "${LOG_FILE}"

"${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
