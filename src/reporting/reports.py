import argparse
import json
from pathlib import Path
import sys


SRC_DIR = next(parent for parent in Path(__file__).resolve().parents if parent.name == "src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from config import project_path


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding = "utf-8"))


def metric_value(metrics, key):
    value = metrics.get(key, 0.0)
    return "%.4f" % value


def compare_runs(base_run, lora_run, output_dir):
    base_run = project_path(base_run)
    lora_run = project_path(lora_run)
    output_dir = project_path(output_dir)
    output_dir.mkdir(parents = True, exist_ok = True)
    base_metrics = read_json(base_run / "metrics.json")
    lora_metrics = read_json(lora_run / "metrics.json")
    lines = [
        "# VLM Document And Chart QA Comparison",
        "",
        "| run | rows | EM | ANLS | ChartQA relaxed |",
        "| --- | ---: | ---: | ---: | ---: |",
        "| base | %d | %s | %s | %s |" % (
            base_metrics.get("rows", 0),
            metric_value(base_metrics, "exact_match"),
            metric_value(base_metrics, "anls"),
            metric_value(base_metrics, "chart_qa_relaxed"),
        ),
        "| lora | %d | %s | %s | %s |" % (
            lora_metrics.get("rows", 0),
            metric_value(lora_metrics, "exact_match"),
            metric_value(lora_metrics, "anls"),
            metric_value(lora_metrics, "chart_qa_relaxed"),
        ),
        "",
    ]
    path = output_dir / "final_report.md"
    path.write_text("\n".join(lines), encoding = "utf-8")
    table_path = output_dir / "ablation_table.md"
    table_path.write_text("\n".join(lines[2:6]) + "\n", encoding = "utf-8")
    return {
        "report_path": str(path),
        "table_path": str(table_path),
    }


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-run", required = True)
    parser.add_argument("--lora-run", required = True)
    parser.add_argument("--output-dir", default = "reports")
    return parser


def main():
    args = build_arg_parser().parse_args()
    result = compare_runs(args.base_run, args.lora_run, args.output_dir)
    print(json.dumps(result, indent = 2, sort_keys = True))


if __name__ == "__main__":
    main()

