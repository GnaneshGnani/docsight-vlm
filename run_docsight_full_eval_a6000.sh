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

run_step() {
  local name="$1"
  shift
  local marker="${MARKER_DIR}/${name}.done"
  local log="${LOG_DIR}/${name}.log"
  if [ -f "${marker}" ]; then
    echo "[skip] ${name}"
    return 0
  fi
  echo "[start] ${name} $(date)"
  "$@" 2>&1 | tee -a "${log}"
  local status=${PIPESTATUS[0]}
  if [ "${status}" -ne 0 ]; then
    echo "[failed] ${name} status=${status} $(date)" | tee -a "${log}"
    return "${status}"
  fi
  touch "${marker}"
  echo "[done] ${name} $(date)" | tee -a "${log}"
}

cd "${PROJECT_DIR}"

run_step base_full_eval \
  python3 -u src/eval/run_eval.py \
    --config configs/qwen25vl_baseline_eval.yaml \
    --output-dir artifacts/runs/qwen25vl_base_eval_full

run_step lora_full_eval \
  python3 -u src/eval/run_eval.py \
    --config configs/qwen25vl_baseline_eval.yaml \
    --adapter-path artifacts/runs/qwen25vl_doc_chart_lora/adapter \
    --output-dir artifacts/runs/qwen25vl_doc_chart_lora_eval_full

run_step final_report \
  python3 -u src/reporting/reports.py \
    --base-run artifacts/runs/qwen25vl_base_eval_full \
    --lora-run artifacts/runs/qwen25vl_doc_chart_lora_eval_full \
    --output-dir reports/qwen25vl_doc_chart_full

echo "[complete] DocSight full evaluation $(date)"
