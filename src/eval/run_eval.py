import argparse
import json
from pathlib import Path
import sys

from tqdm import tqdm


SRC_DIR = next(parent for parent in Path(__file__).resolve().parents if parent.name == "src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from config import load_config, project_path, save_json
from data.normalize import iter_jsonl, write_jsonl
from eval.anls import anls
from eval.chartqa import relaxed_accuracy
from eval.exact_match import exact_match
from eval.failure_tags import tag_failure
from eval.latency import latency_summary
from models.qwen_vl import generate_answer, load_adapter_model, load_model_and_processor


def score_prediction(row, prediction):
    answers = row.get("answers", [])
    task = row.get("task", "document_qa")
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


def select_shard(rows, num_shards = 1, shard_index = None):
    if num_shards <= 1:
        return rows
    if shard_index is None:
        raise ValueError("shard_index is required when num_shards > 1")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")
    return [row for index, row in enumerate(rows) if index % num_shards == shard_index]


def row_key(row):
    return "%s:%s:%s" % (
        row.get("dataset", ""),
        row.get("split", ""),
        row.get("id", ""),
    )


def load_completed_predictions(path, wanted_keys):
    if not path.exists():
        return {}
    completed = {}
    for row in iter_jsonl(path):
        key = row_key(row)
        if key in wanted_keys:
            completed[key] = row
    return completed


def evaluate(config, adapter_path = None, output_dir = None, num_shards = 1, shard_index = None):
    output_dir = project_path(output_dir or config.get("output_dir", "artifacts/runs/qwen25vl_eval"))
    output_dir.mkdir(parents = True, exist_ok = True)
    if adapter_path:
        model, processor = load_adapter_model(config, project_path(adapter_path))
    else:
        model, processor = load_model_and_processor(config)
    manifest_paths = config.get("manifest_paths", [config.get("manifest_path", "data/manifests/validation.jsonl")])
    rows = load_rows(manifest_paths, max_rows = config.get("max_rows"))
    rows = select_shard(rows, num_shards = num_shards, shard_index = shard_index)
    keys = [row_key(row) for row in rows]
    wanted_keys = set(keys)
    predictions_path = output_dir / "predictions.jsonl"
    predictions_by_key = load_completed_predictions(predictions_path, wanted_keys)
    with predictions_path.open("a", encoding = "utf-8") as handle:
        with tqdm(total = len(rows), initial = len(predictions_by_key), desc = "Evaluating", unit = "row") as progress:
            for row, key in zip(rows, keys):
                if key in predictions_by_key:
                    continue
                prediction, latency = generate_answer(
                    model,
                    processor,
                    row,
                    max_new_tokens = config.get("max_new_tokens", 64),
                )
                scores = score_prediction(row, prediction)
                item = dict(row)
                item["prediction"] = prediction
                item["scores"] = scores
                item["latency_seconds"] = latency
                item["failure_tag"] = tag_failure(prediction, row.get("answers", []), row.get("task", "document_qa"))
                predictions_by_key[key] = item
                handle.write(json.dumps(item, ensure_ascii = False) + "\n")
                handle.flush()
                progress.update(1)
    predictions = [predictions_by_key[key] for key in keys if key in predictions_by_key]
    latencies = [row["latency_seconds"] for row in predictions]
    metrics = aggregate_predictions(predictions)
    latency = latency_summary(latencies)
    write_jsonl(predictions, predictions_path)
    save_json(metrics, output_dir / "metrics.json")
    save_json(latency, output_dir / "latency.json")
    return {
        "metrics": metrics,
        "latency": latency,
        "num_shards": num_shards,
        "output_dir": str(output_dir),
        "shard_index": shard_index,
    }


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default = "configs/qwen25vl_baseline_eval.yaml")
    parser.add_argument("--adapter-path", default = None)
    parser.add_argument("--output-dir", default = None)
    parser.add_argument("--manifest-path", action = "append", default = None)
    parser.add_argument("--max-rows", type = int, default = None)
    parser.add_argument("--num-shards", type = int, default = 1)
    parser.add_argument("--shard-index", type = int, default = None)
    parser.add_argument("--override", action = "append", default = [])
    return parser


def main():
    args = build_arg_parser().parse_args()
    config = load_config(args.config, args.override)
    if args.manifest_path is not None:
        config["manifest_paths"] = args.manifest_path
    if args.max_rows is not None:
        config["max_rows"] = args.max_rows
    result = evaluate(
        config,
        adapter_path = args.adapter_path,
        output_dir = args.output_dir,
        num_shards = args.num_shards,
        shard_index = args.shard_index,
    )
    print(json.dumps(result, indent = 2, sort_keys = True))


if __name__ == "__main__":
    main()
