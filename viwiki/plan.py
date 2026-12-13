"""Schema for explicit validation candidates. No model has a default configuration."""

import json
import sys
from pathlib import Path

KNN = {"n", "days"}
BPR = {"dim", "epochs", "lr", "reg", "batch_size"}
PARAMETERS = {
    "ItemKNN": KNN,
    "ContentKNN": KNN,
    "LinearSVM": {"C", "neg_ratio"},
    "BPR-MF": BPR,
    "LightGCN": BPR | {"layers"},
}


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)


def check_plan(plan: dict) -> None:
    if not isinstance(plan, dict) or plan.keys() != {"seed", "models"}:
        raise ValueError("A plan must contain seed and models")
    if type(plan["seed"]) is not int or not 0 <= plan["seed"] < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    models = plan["models"]
    if not isinstance(models, dict) or not models:
        raise ValueError("models must be a nonempty object")
    for name, candidates in models.items():
        if name not in PARAMETERS:
            raise ValueError(f"Unknown model: {name}")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"{name} needs a nonempty list of configurations")
        for i, params in enumerate(candidates):
            label = f"{name} candidate {i + 1}"
            if not isinstance(params, dict) or params.keys() != PARAMETERS[name]:
                raise ValueError(f"{label} requires exactly {sorted(PARAMETERS[name])}")
            for key, value in params.items():
                if key in {"C", "lr", "reg"}:
                    valid = type(value) in (int, float) and 0 <= value <= sys.float_info.max
                else:
                    valid = type(value) is int
                if not valid or value < 0 or (value == 0 and key not in {"reg", "days"}):
                    raise ValueError(f"{label}: invalid {key}={value!r}")
            if params in candidates[:i]:
                raise ValueError(f"Duplicate configuration: {label}")
