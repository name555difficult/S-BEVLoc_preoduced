#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

# 直接修改下面这些变量即可。

# -----------------------------
# Dataset / experiment config
# -----------------------------
DATASET_PATH="./data/KITTI/"
NCLT_DATASET_PATH="./data/NCLT/"
TRAIN_SEQS="00"
EVAL_KITTI_SEQS="08"
KITTI_EVAL_SAMPLE_INTERVAL="1"
KITTI_EVAL_SAMPLE_INTERVAL_08="1"
# "00,02,05,06,08"
EVAL_NCLT_DATABASE_SEQ="2012-01-15"
EVAL_NCLT_QUERY_SEQS="2013-02-23" 
# "2012-02-04,2012-03-17,2012-06-15,2012-09-28,2012-11-16,2013-02-23"
OUTPUT_ROOT="./runs"
CACHE_PATH="./cache"
LOG_DIR="./runs_logs"
RUN_TAG="s_bevloc"
SEED="1024"

# Set SUBSET_SIZE=0 to use the full training set.
SUBSET_SIZE="0"
NUM_WORKERS="4"

# -----------------------------
# Training config
# -----------------------------
BATCH_SIZE="4"
CACHE_BATCH_SIZE="32"
EPOCHS="50"
LR="1e-4"
WEIGHT_DECAY="1e-4"
OPTIMIZER="AdamW"
PATCH_SIZE="201"
DISTANCE_THRESHOLD_M="5.0"
METERS_PER_PIXEL="0.4"
NEGATIVES_PER_QUERY="10"
TAU="0.1"
ROTATIONS="8"
NETVLAD_CLUSTERS="64"
CLUSTER_DESCRIPTORS="10000"
CLUSTER_DESCRIPTORS_PER_IMAGE="25"
NORMALIZE_GLOBAL_DESCRIPTOR="1"
EVAL_METRIC="cosine" # "cosine" or "euclidean"
FAST_THRESHOLD="20" # default is 10 in OpenCV
DEVICE="cuda:2"

SKIP_EVAL="0"
USE_PRETRAINED="0"

RESUME_FROM=""
INIT_FROM=""
CKPT="latest"

mkdir -p "${LOG_DIR}" "${OUTPUT_ROOT}" "${CACHE_PATH}"
TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="${LOG_DIR}/${RUN_TAG}_${TIMESTAMP}.log"

CMD=(
  python -u s_bevloc_train.py
  --dataset_path "${DATASET_PATH}"
  --nclt_dataset_path "${NCLT_DATASET_PATH}"
  --train_seqs "${TRAIN_SEQS}"
  --eval_kitti_seqs "${EVAL_KITTI_SEQS}"
  --kitti_eval_sample_interval "${KITTI_EVAL_SAMPLE_INTERVAL}"
  --kitti_eval_sample_interval_08 "${KITTI_EVAL_SAMPLE_INTERVAL_08}"
  --eval_nclt_database_seq "${EVAL_NCLT_DATABASE_SEQ}"
  --eval_nclt_query_seqs "${EVAL_NCLT_QUERY_SEQS}"
  --output_root "${OUTPUT_ROOT}"
  --cache_path "${CACHE_PATH}"
  --run_tag "${RUN_TAG}"
  --seed "${SEED}"
  --subset_size "${SUBSET_SIZE}"
  --batch_size "${BATCH_SIZE}"
  --cache_batch_size "${CACHE_BATCH_SIZE}"
  --epochs "${EPOCHS}"
  --lr "${LR}"
  --weight_decay "${WEIGHT_DECAY}"
  --optimizer "${OPTIMIZER}"
  --threads "${NUM_WORKERS}"
  --patch_size "${PATCH_SIZE}"
  --distance_threshold_m "${DISTANCE_THRESHOLD_M}"
  --meters_per_pixel "${METERS_PER_PIXEL}"
  --negatives_per_query "${NEGATIVES_PER_QUERY}"
  --tau "${TAU}"
  --rotations "${ROTATIONS}"
  --netvlad_clusters "${NETVLAD_CLUSTERS}"
  --cluster_descriptors "${CLUSTER_DESCRIPTORS}"
  --cluster_descriptors_per_image "${CLUSTER_DESCRIPTORS_PER_IMAGE}"
  --fast_threshold "${FAST_THRESHOLD}"
  --eval_metric "${EVAL_METRIC}"
  --ckpt "${CKPT}"
)

if [[ -n "${DEVICE}" ]]; then
  CMD+=(--device "${DEVICE}")
fi

if [[ "${NORMALIZE_GLOBAL_DESCRIPTOR}" == "0" ]]; then
  CMD+=(--disable_global_descriptor_l2norm)
fi

if [[ "${SKIP_EVAL}" == "1" ]]; then
  CMD+=(--skip_eval)
fi

if [[ "${USE_PRETRAINED}" == "1" ]]; then
  CMD+=(--use_pretrained)
fi

if [[ -n "${RESUME_FROM}" ]]; then
  CMD+=(--resume_from "${RESUME_FROM}")
fi

if [[ -n "${INIT_FROM}" ]]; then
  CMD+=(--init_from "${INIT_FROM}")
fi

echo "[INFO] Working directory: ${ROOT_DIR}" | tee "${LOG_FILE}"
echo "[INFO] Log file: ${LOG_FILE}" | tee -a "${LOG_FILE}"
echo "[INFO] Command: ${CMD[*]}" | tee -a "${LOG_FILE}"

"${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
