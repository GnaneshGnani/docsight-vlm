import copy
import json
from pathlib import Path

import yaml


PROJECT_DIR = Path(__file__).resolve().parent.parent


def project_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def load_raw_config(path):
    path = Path(path)
    text = path.read_text(encoding = "utf-8")
    if path.suffix in {".yaml", ".yml"}:
        return yaml.safe_load(text)
    return json.loads(text)


def deep_update(base, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path = None, overrides = None):
    config = {}
    if path is not None:
        config = load_raw_config(path)
    config = copy.deepcopy(config)
    for override in overrides or []:
        apply_override(config, override)
    return config


def apply_override(config, override):
    if "=" not in override:
        raise ValueError("Override must contain one key/value separator: %s" % override)
    dotted_key, raw_value = override.split("=", 1)
    value = parse_value(raw_value)
    target = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value


def parse_value(raw_value):
    try:
        return json.loads(raw_value)
    except ValueError:
        return raw_value


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(value, indent = 2, sort_keys = True), encoding = "utf-8")


def save_yaml(value, path):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(yaml.safe_dump(value, sort_keys = False), encoding = "utf-8")
