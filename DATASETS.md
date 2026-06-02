# Datasets

Core datasets:

- `HuggingFaceM4/DocumentVQA`
- `HuggingFaceM4/ChartQA`

The downloader stores JPEG images under `data/images/<dataset>/<split>/` and
raw JSONL metadata under `data/raw/<dataset>/<split>.jsonl`. The preprocessor
normalizes both datasets into:

```json
{
  "id": "docvqa-train-123",
  "dataset": "docvqa",
  "split": "train",
  "image_path": "data/images/docvqa/train/123.jpg",
  "question": "What is the invoice date?",
  "answers": ["June 12, 2024"],
  "task": "document_qa"
}
```

The common manifests are written to:

- `data/manifests/train.jsonl`
- `data/manifests/validation.jsonl`
- `data/manifests/test.jsonl`

