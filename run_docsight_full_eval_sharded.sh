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
LOG_DIR=/fs/nexus-scratch/gnanesh/run_logs/docsight_full_eval_sharded
MARKER_DIR="${LOG_DIR}/markers"
CONFIG_PATH=configs/qwen25vl_baseline_eval.yaml
ADAPTER_PATH=artifacts/runs/qwen25vl_doc_chart_lora/adapter
BASE_RUN=artifacts/runs/qwen25vl_base_eval_full
SHARDS_ROOT=artifacts/runs/qwen25vl_doc_chart_lora_eval_full_shards
LORA_RUN=artifacts/runs/qwen25vl_doc_chart_lora_eval_full
REPORT_DIR=reports/qwen25vl_doc_chart_full
NUM_SHARDS=${DOCSIGHT_NUM_EVAL_SHARDS:-3}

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

launch_shard() {
  local shard_index="$1"
  local account="$2"
  local partition="$3"
  local qos="$4"
  local gres="$5"
  local mem="$6"
  local marker="${MARKER_DIR}/lora_eval_shard_${shard_index}.done"
  local log="${LOG_DIR}/lora_eval_shard_${shard_index}.log"
  if [ -f "${marker}" ]; then
    echo "[skip] lora_eval_shard_${shard_index}"
    return 0
  fi
  echo "[start] lora_eval_shard_${shard_index} account=${account} partition=${partition} gres=${gres} $(date)"
  srun \
    --account "${account}" \
    --partition "${partition}" \
    --qos "${qos}" \
    --time 12:00:00 \
    --nodes 1 \
    --ntasks 1 \
    --cpus-per-task 16 \
    --mem "${mem}" \
    --gres "${gres}" \
    bash -lc "cd ${PROJECT_DIR} && source /fs/nexus-scratch/gnanesh/script.sh && export TOKENIZERS_PARALLELISM=false HF_HOME=/fs/nexus-scratch/gnanesh/.cache/huggingface WANDB_MODE=offline WANDB_PROJECT=docsight-vlm && python3 -u src/eval/run_eval.py --config ${CONFIG_PATH} --adapter-path ${ADAPTER_PATH} --output-dir ${SHARDS_ROOT}/shard_$(printf '%02d' "${shard_index}") --num-shards ${NUM_SHARDS} --shard-index ${shard_index}" \
    > "${log}" 2>&1 &
  PIDS+=("$!")
  PID_NAMES+=("lora_eval_shard_${shard_index}")
  PID_MARKERS+=("${marker}")
  PID_LOGS+=("${log}")
}

wait_for_shards() {
  local failed=0
  local index=0
  while [ "${index}" -lt "${#PIDS[@]}" ]; do
    local pid="${PIDS[${index}]}"
    local name="${PID_NAMES[${index}]}"
    local marker="${PID_MARKERS[${index}]}"
    local log="${PID_LOGS[${index}]}"
    if wait "${pid}"; then
      touch "${marker}"
      echo "[done] ${name} $(date)" | tee -a "${log}"
    else
      failed=1
      echo "[failed] ${name} $(date)" | tee -a "${log}"
    fi
    index=$((index + 1))
  done
  return "${failed}"
}

cd "${PROJECT_DIR}"

if [ ! -f "${ADAPTER_PATH}/adapter_config.json" ]; then
  echo "[error] missing final adapter at ${ADAPTER_PATH}" >&2
  exit 1
fi

if [ ! -f "${BASE_RUN}/metrics.json" ]; then
  run_step base_full_eval \
    python3 -u src/eval/run_eval.py \
      --config "${CONFIG_PATH}" \
      --output-dir "${BASE_RUN}"
else
  touch "${MARKER_DIR}/base_full_eval.done"
  echo "[skip] base_full_eval metrics already exist"
fi

PIDS=()
PID_NAMES=()
PID_MARKERS=()
PID_LOGS=()

if [ "${NUM_SHARDS}" -ne 3 ]; then
  echo "[error] this runner currently expects DOCSIGHT_NUM_EVAL_SHARDS=3" >&2
  exit 1
fi

launch_shard 0 gamma gamma high gpu:l40s:4 120G
launch_shard 1 scavenger scavenger scavenger gpu:l40s:4 128G
launch_shard 2 scavenger scavenger scavenger gpu:rtxa6000:4 128G
wait_for_shards

run_step merge_lora_eval \
  python3 -u src/eval/merge_shards.py \
    --config "${CONFIG_PATH}" \
    --shards-root "${SHARDS_ROOT}" \
    --num-shards "${NUM_SHARDS}" \
    --output-dir "${LORA_RUN}"

run_step final_report \
  python3 -u src/reporting/reports.py \
    --base-run "${BASE_RUN}" \
    --lora-run "${LORA_RUN}" \
    --output-dir "${REPORT_DIR}"

echo "[complete] DocSight sharded full evaluation $(date)"
