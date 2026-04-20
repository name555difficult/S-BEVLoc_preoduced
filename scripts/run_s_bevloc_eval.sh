#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

# 直接修改下面这些变量即可。

# -----------------------------
# Dataset / checkpoint config
# -----------------------------
DATASET_PATH="./data/KITTI/"
NCLT_DATASET_PATH="./data/NCLT/"
KITTI_EVAL_SEQS="00,02,05,06,08"
KITTI_EVAL_SAMPLE_INTERVAL="1"
KITTI_EVAL_SAMPLE_INTERVAL_08="5"
NCLT_DATABASE_SEQ="2012-01-15"
NCLT_QUERY_SEQS="2012-02-04,2012-03-17,2012-06-15,2012-09-28,2012-11-16,2013-02-23"
LOAD_FROM=""
CHECKPOINT_PATH=""
CKPT="best"
OUTPUT_JSON=""
LOG_DIR="./runs_logs"
RUN_TAG="s_bevloc_eval"
SEED="1024"

# -----------------------------
# Eval config
# -----------------------------
CACHE_BATCH_SIZE="64"
NUM_WORKERS="4"
ROTATIONS="8"
NORMALIZE_GLOBAL_DESCRIPTOR="1"
EVAL_METRIC="euclidean"
DEVICE="cuda:0"
USE_PRETRAINED="0"

mkdir -p "${LOG_DIR}"
TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="${LOG_DIR}/${RUN_TAG}_${TIMESTAMP}.log"

CMD=(
  python -u s_bevloc_eval.py
  --dataset_path "${DATASET_PATH}"
  --nclt_dataset_path "${NCLT_DATASET_PATH}"
  --kitti_eval_seqs "${KITTI_EVAL_SEQS}"
  --kitti_eval_sample_interval "${KITTI_EVAL_SAMPLE_INTERVAL}"
  --kitti_eval_sample_interval_08 "${KITTI_EVAL_SAMPLE_INTERVAL_08}"
  --nclt_database_seq "${NCLT_DATABASE_SEQ}"
  --nclt_query_seqs "${NCLT_QUERY_SEQS}"
  --load_from "${LOAD_FROM}"
  --checkpoint_path "${CHECKPOINT_PATH}"
  --ckpt "${CKPT}"
  --cache_batch_size "${CACHE_BATCH_SIZE}"
  --threads "${NUM_WORKERS}"
  --rotations "${ROTATIONS}"
  --eval_metric "${EVAL_METRIC}"
  --seed "${SEED}"
)

if [[ -n "${DEVICE}" ]]; then
  CMD+=(--device "${DEVICE}")
fi

if [[ "${NORMALIZE_GLOBAL_DESCRIPTOR}" == "0" ]]; then
  CMD+=(--disable_global_descriptor_l2norm)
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
