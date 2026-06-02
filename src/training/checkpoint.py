import json
from pathlib import Path

import torch


def gpu_memory_report():
    if not torch.cuda.is_available():
        return {}
    report = {}
    for index in range(torch.cuda.device_count()):
        peak = torch.cuda.max_memory_allocated(index)
        reserved = torch.cuda.max_memory_reserved(index)
        report["cuda:%d" % index] = {
            "peak_allocated_gb": peak / (1024 ** 3),
            "peak_reserved_gb": reserved / (1024 ** 3),
        }
    return report


def write_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(value, indent = 2, sort_keys = True), encoding = "utf-8")

