"""Run validation candidates, compare them, lock the selection, then evaluate test."""

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .api import Recommender, TrainData
from .data import ROOT, load_train
from .evaluation import evaluate
from .models import MODELS
from .plan import check_plan, read_json
from .targets import Targets, load_targets

METRICS = ("ndcg10", "recall10", "ndcg20", "recall20")
PRIMARY = "ndcg10"


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(obj) -> str:
    # A JSON boolean or float must not compare equal to an integer parameter.
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)


def save(path: Path, obj: dict):
    encoded = encode(obj)
    with path.open("x", encoding="utf-8") as f:
        f.write(encoded + "\n")


def context() -> dict:
    manifest = ROOT / "SHA256SUMS"
    for line in manifest.read_text().splitlines():
        expected, filename = line.split()
        if digest(ROOT / filename) != expected:
            raise ValueError(f"Dataset checksum mismatch: {filename}")
    return {
        "protocol": "xml-warm-frozen-v2",
        "dataset": digest(manifest),
        "source": {
            str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / "viwiki").rglob("*.py"))
        },
        "requirements": digest(ROOT / "requirements.txt"),
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("numpy", "scipy", "pandas", "scikit-learn", "sparse-dot-topn", "torch")
        },
    }


def benchmark(model: Recommender, data: TrainData, targets: Targets) -> dict:
    return evaluate(
        model=model,
        users=np.flatnonzero(np.diff(targets.truth.indptr)),
        ground_truth=targets.truth,
        candidate_mask=targets.exclude,
        item_ids=data.items,
        batch_size=16,
        topks=(10, 20),
    )


def _trial(folder: Path, trial: dict, data: TrainData):
    """Publish a trial only after fit, evaluation and all writes succeed."""
    start = time.monotonic()
    model = MODELS[trial["model"]]().fit(data, trial["config"].copy())
    fitted = time.monotonic()
    targets = load_targets(data, final=trial["split"] == "test")
    result = benchmark(model, data, targets)
    summary = {
        **trial,
        **result["metrics"],
        "n_labels": targets.truth.nnz,
        "total_pairs": targets.total_pairs,
        "fit_seconds": fitted - start,
        "evaluation_seconds": time.monotonic() - fitted,
    }
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        path = Path(temp)
        result["per_user"].to_csv(path / "by_editor.csv.gz", index=False)
        result["topk"].to_csv(path / "rankings.csv.gz", index=False)
        np.savez_compressed(path / "maps.npz", users=data.users, items=data.items)
        if trial["model"] in {"BPR-MF", "LightGCN"}:
            shape = (sum(data.train.shape), trial["config"]["dim"])
            if (
                model.emb.shape != shape
                or model.emb.dtype != np.float32
                or not np.isfinite(model.emb).all()
            ):
                raise ValueError(f"Expected finite float32 embeddings of shape {shape}")
            np.save(path / "weights.npy", model.emb, allow_pickle=False)
        save(path / "summary.json", summary)
        save(path / "checksums.json", {p.name: digest(p) for p in path.iterdir()})
        path.rename(folder)
    return summary


def _verified(folder: Path, trial: dict) -> dict:
    files = {"summary.json", "by_editor.csv.gz", "rankings.csv.gz", "maps.npz"}
    if trial["model"] in {"BPR-MF", "LightGCN"}:
        files.add("weights.npy")
    if read_json(folder / "checksums.json") != {f: digest(folder / f) for f in files}:
        raise ValueError(f"Changed trial files in {folder}")
    row = read_json(folder / "summary.json")
    if encode({k: row.get(k) for k in trial}) != encode(trial):
        raise ValueError(f"Trial does not match the plan: {folder}")
    for key in METRICS:
        if not math.isfinite(row[key]) or not 0 <= row[key] <= 1 + 1e-12:
            raise ValueError(f"Invalid {key} in {folder}")
    return {**row, "evidence": digest(folder / "checksums.json")}


def _validation_trials(output: Path, plan: dict):
    study = digest(output / "study.json")
    for name in sorted(plan["models"]):
        for index, params in enumerate(plan["models"][name], start=1):
            yield (
                output / "validation" / name / str(index),
                {
                    "study": study,
                    "model": name,
                    "candidate": index,
                    "config": {**params, "seed": plan["seed"]},
                    "k": 3,
                    "split": "validation",
                },
            )


def _run_trials(trials):
    data = None
    for folder, trial in trials:
        if folder.exists():
            _verified(folder, trial)
            print(f"Already complete: {folder}")
            continue
        if data is None:
            data = load_train(trial["k"])
        row = _trial(folder, trial, data)
        print(folder, {key: row[key] for key in METRICS}, flush=True)


def validate(output: Path, plan: dict, model: str | None = None):
    check_plan(plan)
    if model is not None and model not in plan["models"]:
        raise ValueError(f"Model not in plan: {model}")
    if (output / "selection.json").exists() or (output / "test").exists():
        raise ValueError("Study already closed to validation")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "study.json"
    study = {"plan": plan, "context": context()}
    if path.exists():
        if encode(read_json(path)) != encode(study):
            raise ValueError("Plan, code, data or environment changed. Use a new output directory")
    else:
        save(path, study)
    _run_trials(
        (folder, trial)
        for folder, trial in _validation_trials(output, plan)
        if model is None or trial["model"] == model
    )


def _validation_rows(output: Path, *, complete: bool):
    study = read_json(output / "study.json")
    if study["context"] != context():
        raise ValueError("Code, data or environment changed since validation")
    plan = study["plan"]
    check_plan(plan)
    if complete and plan["models"].keys() != MODELS.keys():
        raise ValueError("Selection requires all five models")
    rows = []
    for folder, trial in _validation_trials(output, plan):
        if not folder.exists():
            if complete:
                raise ValueError(f"Missing validation trial: {folder}")
            print(f"Pending: {folder}", file=sys.stderr)
            continue
        rows.append(_verified(folder, trial))
    if not rows:
        raise ValueError("No completed validation trials")
    return sorted(rows, key=lambda r: (r["model"], -r[PRIMARY], r["candidate"]))


def compare(output: Path):
    """Write a spreadsheet-friendly table. Selection never reads this export."""
    rows = _validation_rows(output, complete=False)
    fields = [
        "model",
        "candidate",
        "config",
        *METRICS,
        "n_users",
        "n_labels",
        "total_pairs",
        "fit_seconds",
        "evaluation_seconds",
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({**row, "config": json.dumps(row["config"], sort_keys=True)})


def _selection(output: Path) -> dict:
    rows = _validation_rows(output, complete=True)
    winners = {}
    for row in rows:
        winners.setdefault(
            row["model"],
            {
                "candidate": row["candidate"],
                "config": row["config"],
                PRIMARY: row[PRIMARY],
            },
        )
    return {
        "study": digest(output / "study.json"),
        "validation": hashlib.sha256(encode(rows).encode()).hexdigest(),
        "metric": PRIMARY,
        "winners": winners,
    }


def select(output: Path):
    if (output / "test").exists():
        raise ValueError("Test already started")
    lock = _selection(output)
    save(output / "selection.json", lock)
    print(json.dumps(lock["winners"], indent=2))


def evaluate_test(output: Path, k: int = 3):
    if k not in (3, 5):
        raise ValueError("Only k=3 and k=5 are defined")
    path = output / "selection.json"
    if not path.is_file():
        raise ValueError("Run select before test")
    lock = _selection(output)
    if encode(lock) != encode(read_json(path)):
        raise ValueError("Selection does not match the completed validation trials")
    selection = digest(path)
    _run_trials(
        (
            output / "test" / f"k{k}" / name,
            {
                "model": name,
                "candidate": winner["candidate"],
                "config": winner["config"],
                "k": k,
                "split": "test",
                "selection": selection,
            },
        )
        for name, winner in lock["winners"].items()
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, help_text in [
        ("check", "Check a JSON plan without training"),
        ("validate", "Run or resume validation on k=3"),
        ("compare", "Print completed validation trials as CSV"),
        ("select", "Lock the highest validation NDCG@10 per model"),
        ("test", "Evaluate only the locked configurations"),
    ]:
        cmd = commands.add_parser(action, help=help_text, allow_abbrev=False)
        if action in {"check", "validate"}:
            cmd.add_argument("plan", type=Path)
        if action != "check":
            cmd.add_argument("--output", type=Path, default=ROOT / "results")
        if action == "validate":
            cmd.add_argument("--model", choices=MODELS)
        if action == "test":
            cmd.add_argument("--k", type=int, choices=(3, 5), default=3)
    args = parser.parse_args(argv)
    try:
        if args.action == "check":
            plan = read_json(args.plan)
            check_plan(plan)
            print({name: len(values) for name, values in plan["models"].items()})
        elif args.action == "validate":
            validate(args.output, read_json(args.plan), args.model)
        elif args.action == "test":
            evaluate_test(args.output, args.k)
        elif args.action == "compare":
            compare(args.output)
        else:
            select(args.output)
    except NotImplementedError as exc:
        parser.exit(2, f"Chưa triển khai {exc}. Xem TASKS.md.\n")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
