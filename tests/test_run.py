"""Exercise validation, selection and test with a stub model and synthetic history."""

import csv
import gzip
import inspect
import json
from dataclasses import fields

import numpy as np
import pytest

from viwiki import run
from viwiki.api import Recommender, TrainData
from viwiki.data import CUTOFF, START, VALID_END, load_train
from viwiki.plan import PARAMETERS, check_plan, read_json
from viwiki.targets import load_targets


def test_registry_and_api():
    assert (
        run.MODELS.keys()
        == PARAMETERS.keys()
        == {
            "ItemKNN",
            "ContentKNN",
            "LinearSVM",
            "BPR-MF",
            "LightGCN",
        }
    )
    for cls in run.MODELS.values():
        model = cls()
        for method in ("fit", "score"):
            expected = inspect.signature(getattr(Recommender, method))
            assert tuple(inspect.signature(getattr(cls, method)).parameters) == tuple(
                expected.parameters
            )
            assert callable(getattr(model, method))


@pytest.fixture
def plan():
    factors = {"dim": 4, "epochs": 2, "lr": 0.02, "batch_size": 7, "reg": 0}
    return {
        "seed": 17,
        "models": {
            "ItemKNN": [{"n": x, "days": 0} for x in (1, 3, 2)],
            "ContentKNN": [{"n": 2, "days": 7}],
            "BPR-MF": [factors],
            "LightGCN": [{**factors, "layers": 1}],
            "LinearSVM": [{"C": 2, "neg_ratio": 1}],
        },
    }


@pytest.fixture
def study(tmp_path, monkeypatch, documents):
    # A 6-regular bipartite graph survives both cores. Editor 0 has one
    # new article per period, column 6 in validation and column 7 in test.
    pairs = [[u + 1, (u + i) % 9 + 1, START, u * 6 + i + 1] for u in range(9) for i in range(6)]
    pairs.extend([[1, 7, CUTOFF, 55], [1, 8, VALID_END, 56]])
    np.savez(tmp_path / "history.npz", pairs=pairs, last_train=[START] * 54 + [0, 0])
    documents(pairs)
    events = []

    class Stub:
        def fit(self, data, config):
            assert {f.name for f in fields(data)} == {
                "users",
                "items",
                "train",
                "last",
                "known",
                "historical",
                "candidates",
            }
            assert isinstance(data, TrainData) and data.train.nnz == 54
            assert config["seed"] == 17
            events.append(("fit", config.copy()))
            self.emb = np.zeros((18, config.get("dim", 1)), dtype=np.float32)
            self.first = config.get("n") == 1
            return self

        def score(self, user_indices):
            assert user_indices.tolist() == [0]
            # The first candidate wins on test but loses on validation.
            tail = [0, 2, 1] if self.first else [2, 0, 1]
            return np.array([[5] * 6 + tail], dtype=float)

    def targets(data, *, final):
        assert events[-1][0] == "fit"
        events.append(("labels", final))
        return load_targets(data, final=final, directory=tmp_path)

    for name in run.MODELS:
        monkeypatch.setitem(run.MODELS, name, Stub)
    monkeypatch.setattr(run, "load_train", lambda k: load_train(k, tmp_path))
    monkeypatch.setattr(run, "load_targets", targets)
    return tmp_path / "results", events


def test_validation_compare_lock_and_test(study, plan, tmp_path, capsys):
    out, events = study
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    args = ["--output", str(out)]
    run.main(["check", str(path)])
    assert not events and not out.exists()
    run.main(["validate", str(path), *args, "--model", "ItemKNN"])
    assert len(events) == 6
    with pytest.raises(ValueError, match="Missing validation"):
        run.select(out)
    run.main(["validate", str(path), *args])
    assert len(events) == 14  # resuming skipped the three completed trials
    capsys.readouterr()
    run.main(["compare", *args])
    table = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert len(table) == 7
    item_rows = [r for r in table if r["model"] == "ItemKNN"]
    assert [r["candidate"] for r in item_rows] == ["2", "3", "1"]
    assert float(item_rows[0]["ndcg10"]) == 1.0
    assert float(item_rows[-1]["ndcg10"]) == pytest.approx(1 / np.log2(4))
    run.main(["select", *args])
    lock = read_json(out / "selection.json")
    winner = lock["winners"]["ItemKNN"]
    assert winner["candidate"] == 2  # tie resolved by plan order, not parameter value
    assert winner["config"] == {"seed": 17, "n": 3, "days": 0}
    assert ("labels", True) not in events
    with pytest.raises(FileExistsError):
        run.select(out)
    with pytest.raises(ValueError, match="closed"):
        run.validate(out, plan)
    for k in (3, 5):
        events.clear()
        run.main(["test", *args, "--k", str(k)])
        assert events[::2] == [("fit", w["config"]) for w in lock["winners"].values()]
        assert events[1::2] == [("labels", True)] * 5
        base = out / "test" / f"k{k}"
        row = read_json(base / "ItemKNN" / "summary.json")
        assert row["split"] == "test" and row["k"] == k
        assert row["config"] == winner["config"]
        assert row["ndcg10"] == pytest.approx(1 / np.log2(3))
        assert row["n_labels"] == row["total_pairs"] == 1
        assert np.load(base / "LightGCN" / "weights.npy").shape == (18, 4)
        with gzip.open(base / "ItemKNN" / "rankings.csv.gz", "rt") as f:
            assert [r["item_idx"] for r in csv.DictReader(f)] == ["8", "7"]
        events.clear()
        run.evaluate_test(out, k)
        assert not events  # cannot overwrite or silently rerun completed test
    assert lock == read_json(out / "selection.json")


def test_test_requires_real_validation_and_no_overrides(study, plan):
    out, events = study
    with pytest.raises(ValueError, match="select"):
        run.evaluate_test(out)
    with pytest.raises(SystemExit):
        run.main(["test", "--output", str(out), "--model", "ItemKNN"])
    run.validate(out, {"seed": 17, "models": {"ItemKNN": plan["models"]["ItemKNN"]}})
    with pytest.raises(ValueError, match="all five"):
        run.select(out)
    with pytest.raises(ValueError, match="changed"):
        run.validate(out, plan)
    assert ("labels", True) not in events


@pytest.mark.parametrize("edit", ["lock", "bool", "summary", "scores", "rehashed", "code", "plan"])
def test_tampering_rejected_before_test_labels(study, plan, edit, monkeypatch):
    out, events = study
    run.validate(out, plan)
    run.select(out)
    events.clear()
    trial = out / "validation" / "ItemKNN" / "1"
    if edit in {"lock", "bool"}:
        path = out / "selection.json"
        obj = read_json(path)
        if edit == "bool":
            obj["winners"]["LightGCN"]["config"]["layers"] = True
        else:
            obj["winners"]["ItemKNN"]["config"]["n"] = 1
        path.write_text(json.dumps(obj))
    elif edit == "summary":
        (trial / "summary.json").write_text("{}")
    elif edit in {"scores", "rehashed"}:
        (trial / "rankings.csv.gz").write_bytes(b"corrupt")
        if edit == "rehashed":
            path = trial / "checksums.json"
            hashes = read_json(path)
            hashes["rankings.csv.gz"] = run.digest(trial / "rankings.csv.gz")
            path.write_text(json.dumps(hashes))
    elif edit == "code":
        monkeypatch.setattr(run, "context", lambda: {"source": "changed"})
    else:
        path = out / "study.json"
        obj = read_json(path)
        obj["plan"]["models"]["ItemKNN"].pop()
        path.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        run.evaluate_test(out)
    assert not events and not (out / "test").exists()


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"seed": 8, "models": {}},
        {"seed": 8, "models": {"Extra": [{}]}},
        {"seed": 8, "models": {"ItemKNN": []}},
        {"seed": 8, "models": {"ItemKNN": [{"n": 1, "days": 0}] * 2}},
    ],
)
def test_invalid_plans(bad):
    with pytest.raises(ValueError):
        check_plan(bad)


@pytest.mark.parametrize(
    "model,key,value",
    [
        ("ItemKNN", "n", 1.5),
        ("ContentKNN", "days", -1),
        ("ItemKNN", "n", False),
        ("LinearSVM", "C", float("nan")),
        ("LinearSVM", "C", 10**400),
        ("LinearSVM", "neg_ratio", 0),
        ("BPR-MF", "batch_size", 0),
        ("BPR-MF", "reg", -1),
        ("BPR-MF", "lr", float("inf")),
        ("LightGCN", "layers", 0),
        ("LightGCN", "epochs", 0),
        ("LinearSVM", "test", True),
    ],
)
def test_bad_parameters_fail_before_fit(plan, study, model, key, value):
    out, events = study
    plan["models"][model][0][key] = value
    with pytest.raises(ValueError):
        run.validate(out, plan)
    assert not events and not out.exists()


@pytest.mark.parametrize("seed", [True, 1.0, -1, 2**32])
def test_seed_must_be_uint32(plan, seed):
    plan["seed"] = seed
    with pytest.raises(ValueError, match="seed"):
        check_plan(plan)


def test_duplicate_json_key(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text('{"seed": 1, "seed": 2}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        read_json(path)


def test_failed_trial_is_not_published(study, plan, monkeypatch):
    out, events = study

    class BadWeights(run.MODELS["BPR-MF"]):
        def fit(self, data, config):
            super().fit(data, config)
            self.emb = self.emb.astype(np.float64)
            return self

    monkeypatch.setitem(run.MODELS, "BPR-MF", BadWeights)
    with pytest.raises(ValueError, match="float32"):
        run.validate(out, plan, "BPR-MF")
    assert not (out / "validation" / "BPR-MF" / "1").exists()
    assert ("labels", True) not in events
