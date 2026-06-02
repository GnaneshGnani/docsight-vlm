import argparse
import json
from pathlib import Path
import sys


SRC_DIR = next(parent for parent in Path(__file__).resolve().parents if parent.name == "src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from config import load_config, project_path, save_json
from data.normalize import iter_jsonl, write_jsonl
from eval.anls import anls
from eval.chartqa import relaxed_accuracy
from eval.exact_match import exact_match
from eval.latency import latency_summary


def score_prediction(row):
    prediction = row.get("prediction", "")
    answers = row.get("answers", [])
    task = row.get("task", "document_qa")
    scores = row.get("scores")
    if scores is not None:
        return scores
    scores = {
        "exact_match": exact_match(prediction, answers),
        "anls": anls(prediction, answers),
        "chartqa_relaxed": 0.0,
    }
    if task == "chart_qa":
        scores["chartqa_relaxed"] = relaxed_accuracy(prediction, answers)
    return scores


def aggregate_predictions(rows):
    metrics = {
        "rows": len(rows),
        "exact_match": 0.0,
        "anls": 0.0,
        "chartqa_relaxed": 0.0,
        "document_qa_anls": 0.0,
        "chart_qa_relaxed": 0.0,
    }
    if not rows:
        return metrics
    for row in rows:
        row["scores"] = score_prediction(row)
    for key in ["exact_match", "anls", "chartqa_relaxed"]:
        metrics[key] = sum(row["scores"][key] for row in rows) / len(rows)
    doc_rows = [row for row in rows if row.get("task") == "document_qa"]
    chart_rows = [row for row in rows if row.get("task") == "chart_qa"]
    if doc_rows:
        metrics["document_qa_anls"] = sum(row["scores"]["anls"] for row in doc_rows) / len(doc_rows)
    if chart_rows:
        metrics["chart_qa_relaxed"] = sum(row["scores"]["chartqa_relaxed"] for row in chart_rows) / len(chart_rows)
    return metrics


def load_rows(paths, max_rows = None):
    rows = []
    for path in paths:
        for row in iter_jsonl(project_path(path)):
            rows.append(row)
            if max_rows is not None and len(rows) >= max_rows:
                return rows
    return rows


def row_key(row):
    return "%s:%s:%s" % (
        row.get("dataset", ""),
        row.get("split", ""),
        row.get("id", ""),
    )


def shard_dir(root, index):
    return root / ("shard_%02d" % index)


def load_shard_predictions(shards_root, num_shards, wanted_keys):
    predictions_by_key = {}
    duplicate_keys = []
    for index in range(num_shards):
        predictions_path = shard_dir(shards_root, index) / "predictions.jsonl"
        for row in iter_jsonl(predictions_path):
            key = row_key(row)
            if key not in wanted_keys:
                continue
            if key in predictions_by_key:
                duplicate_keys.append(key)
            predictions_by_key[key] = row
    return predictions_by_key, duplicate_keys


def merge_shards(config, shards_root, num_shards, output_dir):
    shards_root = project_path(shards_root)
    output_dir = project_path(output_dir)
    output_dir.mkdir(parents = True, exist_ok = True)
    manifest_paths = config.get("manifest_paths", [config.get("manifest_path", "data/manifests/validation.jsonl")])
    rows = load_rows(manifest_paths, max_rows = config.get("max_rows"))
    keys = [row_key(row) for row in rows]
    wanted_keys = set(keys)
    predictions_by_key, duplicate_keys = load_shard_predictions(shards_root, num_shards, wanted_keys)
    missing_keys = [key for key in keys if key not in predictions_by_key]
    if missing_keys:
        raise RuntimeError("Missing %d predictions before merge" % len(missing_keys))
    predictions = [predictions_by_key[key] for key in keys]
    latencies = [row["latency_seconds"] for row in predictions]
    metrics = aggregate_predictions(predictions)
    latency = latency_summary(latencies)
    write_jsonl(predictions, output_dir / "predictions.jsonl")
    save_json(metrics, output_dir / "metrics.json")
    save_json(latency, output_dir / "latency.json")
    summary = {
        "duplicate_keys": duplicate_keys[:20],
        "duplicate_key_count": len(duplicate_keys),
        "metrics": metrics,
        "num_shards": num_shards,
        "output_dir": str(output_dir),
        "rows": len(predictions),
        "shards_root": str(shards_root),
    }
    save_json(summary, output_dir / "merge_summary.json")
    return summary


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default = "configs/qwen25vl_baseline_eval.yaml")
    parser.add_argument("--shards-root", required = True)
    parser.add_argument("--num-shards", type = int, required = True)
    parser.add_argument("--output-dir", required = True)
    parser.add_argument("--manifest-path", action = "append", default = None)
    parser.add_argument("--max-rows", type = int, default = None)
    parser.add_argument("--override", action = "append", default = [])
    return parser


def main():
    args = build_arg_parser().parse_args()
    config = load_config(args.config, args.override)
    if args.manifest_path is not None:
        config["manifest_paths"] = args.manifest_path
    if args.max_rows is not None:
        config["max_rows"] = args.max_rows
    result = merge_shards(
        config,
        shards_root = args.shards_root,
        num_shards = args.num_shards,
        output_dir = args.output_dir,
    )
    print(json.dumps(result, indent = 2, sort_keys = True))


if __name__ == "__main__":
    main()
