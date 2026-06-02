#!/usr/bin/env bash
set -eu
set -o pipefail

source /fs/nexus-scratch/gnanesh/script.sh
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/fs/nexus-scratch/gnanesh/.cache/huggingface
export WANDB_MODE=offline
export WANDB_PROJECT=docsight-vlm
ulimit -n 65535 || true

PROJECT_DIR=/fs/nexus-scratch/gnanesh/docsight-vlm
LOG_DIR=/fs/nexus-scratch/gnanesh/run_logs/docsight_full_eval
MARKER_DIR="${LOG_DIR}/markers"
mkdir -p "${LOG_DIR}" "${MARKER_DIR}"

cd "${PROJECT_DIR}"

marker="${MARKER_DIR}/base_full_eval.done"
log="${LOG_DIR}/base_full_eval.log"
if [ -f "${marker}" ]; then
  echo "[skip] base_full_eval"
  exit 0
fi

echo "[start] base_full_eval $(date)"
python3 -u src/eval/run_eval.py \
  --config configs/qwen25vl_baseline_eval.yaml \
  --output-dir artifacts/runs/qwen25vl_base_eval_full 2>&1 | tee -a "${log}"
status=${PIPESTATUS[0]}
if [ "${status}" -ne 0 ]; then
  echo "[failed] base_full_eval status=${status} $(date)" | tee -a "${log}"
  exit "${status}"
fi
touch "${marker}"
echo "[done] base_full_eval $(date)" | tee -a "${log}"
