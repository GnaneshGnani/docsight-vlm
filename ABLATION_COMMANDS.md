# Ablation Commands

Run inside an interactive allocation:

```bash
cd /fs/nexus-scratch/gnanesh/docsight-vlm
module load Python3/3.11.11
export PYTHONPATH=/fs/nexus-scratch/gnanesh/docsight-vlm/src
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_TOKEN="<your_huggingface_token>"
```

## Data

```bash
python3 scripts/download_datasets.py \
  --config configs/data_docvqa_chartqa.yaml

python3 scripts/preprocess_manifests.py \
  --config configs/data_docvqa_chartqa.yaml
```

For a smoke run:

```bash
python3 scripts/download_datasets.py \
  --config configs/data_docvqa_chartqa.yaml \
  --max-rows-per-split 64

python3 scripts/preprocess_manifests.py \
  --config configs/data_docvqa_chartqa.yaml
```

## Baseline

```bash
python3 scripts/eval_baseline.py \
  --config configs/qwen25vl_baseline_eval.yaml \
  --output-dir artifacts/runs/base_eval
```

## LoRA Rank Ablation

```bash
python3 scripts/train_lora.py \
  --config configs/qwen25vl_docvqa_chartqa_lora.yaml \
  --override run_dir='"artifacts/runs/lora_r8"' \
  --override lora.r=8 \
  --override lora.lora_alpha=16

python3 scripts/train_lora.py \
  --config configs/qwen25vl_docvqa_chartqa_lora.yaml \
  --override run_dir='"artifacts/runs/lora_r16"' \
  --override lora.r=16 \
  --override lora.lora_alpha=32
```

## Evaluate Adapters

```bash
python3 scripts/evaluate_checkpoint.py \
  --config configs/qwen25vl_baseline_eval.yaml \
  --adapter-path artifacts/runs/lora_r8/adapter \
  --output-dir artifacts/runs/lora_r8/eval

python3 scripts/evaluate_checkpoint.py \
  --config configs/qwen25vl_baseline_eval.yaml \
  --adapter-path artifacts/runs/lora_r16/adapter \
  --output-dir artifacts/runs/lora_r16/eval
```

## OCR Baseline

```bash
python3 scripts/run_ocr_baseline.py \
  --manifest-path data/manifests/test.jsonl \
  --output-dir artifacts/runs/ocr_baseline
```

## Compare

```bash
python3 scripts/compare_runs.py \
  --base-run artifacts/runs/base_eval \
  --lora-run artifacts/runs/lora_r16/eval \
  --output-dir reports
```
