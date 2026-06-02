# DocSight-VLM

Document and chart VLM fine-tuning project using `Qwen/Qwen2.5-VL-7B-Instruct`, DocumentVQA, ChartQA, and LoRA.

## What Is Implemented

- Dataset download and local image/manifest materialization.
- Base full evaluation on DocumentVQA and ChartQA.
- Resumable LoRA training with checkpoints.
- Resumable full evaluation that skips completed predictions.
- Comparison report generation.
- Bootstrap confidence intervals, task breakdowns, and qualitative examples.

## Current Status

- Base full eval is complete on `9769` rows.
- LoRA training is complete on `9769` eval rows.
- Full LoRA eval is complete on the same manifest set.
- Final comparison report is complete.

## Base Full Eval Metrics

| metric | value |
| --- | --- |
| exact match | 43.73% |
| ANLS | 49.54% |
| DocumentQA ANLS | 24.58% |
| ChartQA relaxed | 83.71% |

## LoRA Full Eval Metrics

| metric | value |
| --- | --- |
| exact match | 84.44% |
| ANLS | 89.54% |
| DocumentQA ANLS | 94.66% |
| ChartQA relaxed | 86.86% |

## Reports

- Base full eval: `artifacts/runs/qwen25vl_base_eval_full`
- LoRA run: `artifacts/runs/qwen25vl_doc_chart_lora`
- LoRA full eval shards: `artifacts/runs/qwen25vl_doc_chart_lora_eval_full_shards`
- LoRA full eval target: `artifacts/runs/qwen25vl_doc_chart_lora_eval_full`
- Final report: `reports/qwen25vl_doc_chart_full/final_report.md`
- Depth report: `reports/qwen25vl_doc_chart_full/depth_report.md`
- Qualitative examples: `reports/qwen25vl_doc_chart_full/qualitative_examples.jsonl`
- Manual qualitative review: `reports/qwen25vl_doc_chart_full/manual_review.md`

## Run Environment

```bash
source /fs/nexus-scratch/gnanesh/script.sh
cd /fs/nexus-scratch/gnanesh/docsight-vlm
export PYTHONPATH=/fs/nexus-scratch/gnanesh/docsight-vlm
export WANDB_MODE=offline
```

## Key Runners

```bash
bash /fs/nexus-scratch/gnanesh/run_logs/docsight/run_docsight_a6000.sh
bash /fs/nexus-scratch/gnanesh/run_logs/docsight/watch_and_run_full_eval_gamma.sh
bash /fs/nexus-scratch/gnanesh/docsight-vlm/run_docsight_full_eval_sharded.sh
```

Training and eval status are tracked under `/fs/nexus-scratch/gnanesh/run_logs/docsight*`.
