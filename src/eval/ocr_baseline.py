import argparse
import json
import re
from pathlib import Path
import sys

import pytesseract
from PIL import Image
from tqdm import tqdm


SRC_DIR = next(parent for parent in Path(__file__).resolve().parents if parent.name == "src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from config import project_path, save_json
from data.normalize import iter_jsonl, write_jsonl
from eval.run_eval import aggregate_predictions, score_prediction


def answer_from_ocr(question, ocr_text):
    question_terms = set(re.findall(r"[A-Za-z0-9]+", question.lower()))
    lines = [line.strip() for line in ocr_text.splitlines() if line.strip()]
    best_line = ""
    best_score = -1
    for line in lines:
        terms = set(re.findall(r"[A-Za-z0-9]+", line.lower()))
        score = len(question_terms & terms)
        if score > best_score:
            best_line = line
            best_score = score
    return best_line


def run_ocr_baseline(manifest_path, output_dir, max_rows = None):
    output_dir = project_path(output_dir)
    output_dir.mkdir(parents = True, exist_ok = True)
    predictions = []
    for index, row in enumerate(tqdm(iter_jsonl(project_path(manifest_path)), desc = "OCR baseline", unit = "row")):
        if max_rows is not None and index >= max_rows:
            break
        image = Image.open(project_path(row["image_path"])).convert("RGB")
        ocr_text = pytesseract.image_to_string(image)
        prediction = answer_from_ocr(row["question"], ocr_text)
        item = dict(row)
        item["ocr_text"] = ocr_text
        item["prediction"] = prediction
        item["scores"] = score_prediction(row, prediction)
        predictions.append(item)
    metrics = aggregate_predictions(predictions)
    write_jsonl(predictions, output_dir / "ocr_outputs.jsonl")
    save_json(metrics, output_dir / "metrics_ocr.json")
    return metrics


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-path", default = "data/manifests/test.jsonl")
    parser.add_argument("--output-dir", default = "artifacts/runs/ocr_baseline")
    parser.add_argument("--max-rows", type = int, default = None)
    return parser


def main():
    args = build_arg_parser().parse_args()
    metrics = run_ocr_baseline(args.manifest_path, args.output_dir, max_rows = args.max_rows)
    print(json.dumps(metrics, indent = 2, sort_keys = True))


if __name__ == "__main__":
    main()

