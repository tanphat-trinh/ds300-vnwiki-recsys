import bz2
import gzip
import json
from dataclasses import fields

import numpy as np
import pytest

from scripts.history_data import parse
from viwiki.api import TrainData
from viwiki.data import CUTOFF, END, START, VALID_END, load_train, matrix, peel
from viwiki.targets import load_targets


def test_history_event_filters_and_utc(tmp_path):
    def event(**overrides):
        row = [""] * 78
        for idx, val in {
            0: "viwiki",
            2: "revision",
            3: "create",
            4: "2025-12-01 00:00:00",
            6: "12",
            21: "true",
            28: "34",
            31: "0",
            60: "56",
        }.items():
            row[idx] = val
        for key, value in overrides.items():
            row[int(key)] = value
        return "\t".join(row)

    rows = [event(**{"15": "group"}), event(**{"2": "page", "3": "move", "28": "55"})]
    for field, bad in [
        (14, "name"),
        (19, "true"),
        (20, "true"),
        (21, "false"),
        (31, "1"),
        (75, "true"),
        (77, "x,mw-undo"),
        (77, "mw-manual-revert"),
        (77, "mw-rollback"),
        (60, "0"),
        (4, "2026-12-01 00:00:00"),
    ]:
        rows.append(event(**{str(field): bad}))
    file = tmp_path / "sample.tsv.bz2"
    file.write_bytes(bz2.compress("\n".join(rows).encode()))
    valid, changed, counts = parse(file)
    assert counts["rows"] == len(rows)
    assert changed == {55}
    assert valid.tolist() == [[12, 34, 1764547200, 56]]


def test_iterative_peel_and_unknown_ids():
    # (3,3) and (3,2) disappear in successive rounds.
    u, i = peel([1, 1, 2, 2, 3, 3], [1, 2, 1, 2, 2, 3], 2)
    assert u.tolist() == i.tolist() == [1, 2]
    assert matrix(np.array([[0, 1], [1, 0], [3, 2], [1, 2]]), u, i).nnz == 1
    with pytest.raises(ValueError, match="Duplicate"):
        matrix(np.array([[1, 1], [1, 1]]), u, i)


def test_boundaries_and_future_invariance(tmp_path):
    assert {f.name for f in fields(TrainData)} == {"users", "items", "train", "last", "docs"}
    with gzip.open(tmp_path / "articles.jsonl.gz", "wt") as f:
        for i in range(1, 6):
            f.write(json.dumps([i, "title", "lead", "url"]) + "\n")
    train = [[u, i, START, 10 * u + i] for u in range(1, 5) for i in range(1, 5) if u != i]

    def snapshot(extra):
        pairs = np.array(train + extra)
        np.savez(
            tmp_path / "history.npz",
            pairs=pairs,
            last_train=np.where(pairs[:, 2] < CUTOFF, CUTOFF - 1, 0),
        )
        return load_train(3, tmp_path)

    original = snapshot([])
    updated = snapshot(
        [[1, 1, CUTOFF, 1], [2, 2, VALID_END - 1, 2], [3, 3, VALID_END, 3], [4, 4, END - 1, 4]]
        + [[u, 5, CUTOFF, 10 + u] for u in range(1, 5)]
    )
    assert (original.train != updated.train).nnz == (original.last != updated.last).nnz == 0
    assert original.docs == updated.docs
    assert updated.items.tolist() == [1, 2, 3, 4]
    val = load_targets(updated, directory=tmp_path)
    final = load_targets(updated, final=True, directory=tmp_path)
    assert val.truth.diagonal().tolist() == [1, 1, 0, 0]
    assert final.truth.diagonal().tolist() == [0, 0, 1, 1]
    assert val.total_pairs == 6 and final.total_pairs == 2
    assert val.exclude.nnz == 12 and final.exclude.nnz == 14
    # Validation items are masked for test, without extending the training history.
    assert final.exclude.diagonal().tolist() == [1, 1, 0, 0]
    assert updated.train.diagonal().tolist() == [0, 0, 0, 0]
    with pytest.raises(ValueError, match="timestamps"):
        snapshot([[1, 5, START - 1, 1]])


def test_parquet_extraction(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts.harvest import harvest

    monkeypatch.chdir(tmp_path)
    out = tmp_path / "rebuild/dataset"
    out.mkdir(parents=True)
    pairs = np.array([[u, i, START, 10 * u + i] for u in range(1, 4) for i in range(1, 7)])
    np.savez(out / "history.npz", pairs=pairs, december_changes=[2])
    text = "Việt Nam " * 130
    short = "a " * 9
    minimum = "b " * 10
    table = pa.table(
        {
            "id": [1, 2, 3, 4, 5, 6, 7],
            "title": ["Một", "Hai", "Ba", "Bốn", "Năm", "Sáu", "Bảy"],
            "text": [text, text, "#ĐỔI " + text, "#Redirect " + text, short, minimum, text],
            "url": ["url"] * 7,
        }
    )
    pq.write_table(table, tmp_path / "sample.parquet")
    pq.write_table(table.slice(0, 0), tmp_path / "empty.parquet")
    sources = [{"path": "sample.parquet"}] + [{"path": "empty.parquet"}] * 259
    (out / "corpus-source.json").write_text(json.dumps(sources))
    (out / "corpus-dates.json").write_text(
        json.dumps([{"lastCommit": {"date": "2025-12-03"}}] * 260)
    )
    harvest(tmp_path)
    with gzip.open(out / "articles.jsonl.gz", "rt", encoding="utf-8") as f:
        assert list(map(json.loads, f)) == [
            [1, "Một", " ".join(text.split()[:240]), "url"],
            [6, "Sáu", minimum.strip(), "url"],
        ]
