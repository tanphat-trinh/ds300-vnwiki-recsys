"""Offline data integrity checks. No model fitting or evaluation."""

import hashlib
import json

import numpy as np
import pytest

from viwiki.data import CUTOFF, DATASET, END, START, load_train
from viwiki.targets import load_targets


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(a.tobytes())
    return h.hexdigest()


def test_history_and_lookback_alignment():
    with np.load(DATASET / "history.npz") as archive:
        pairs, last = archive["pairs"], archive["last_train"]
        changes = archive["december_changes"]
    assert pairs.shape == (768461, 4) and last.shape == (len(pairs),)
    assert changes.shape == (2527174,) and np.all(np.diff(changes) > 0)
    assert pairs.dtype == last.dtype == changes.dtype == np.int64
    first = pairs[:, 2]
    train = first < CUTOFF
    assert np.all((START <= first) & (first < END))
    assert np.all((first[train] <= last[train]) & (last[train] < CUTOFF))
    assert not np.any(last[~train])
    assert len(np.unique(pairs[:, :2], axis=0)) == len(pairs)

    with np.load(DATASET / "lookback-mask.npz") as audit:
        assert str(audit["history_sha256"]) == digest(DATASET / "history.npz")
        flags = audit["flags"]
        assert flags.shape == last.shape and flags.dtype == np.uint8
        assert np.all(flags <= 3)


def test_text_inventory_before_cutoff():
    sources = json.loads((DATASET / "corpus-source.json").read_text())
    dates = json.loads((DATASET / "corpus-dates.json").read_text())
    proof = json.loads((DATASET / "corpus-archive-evidence.json").read_text())
    assert len(dates) == len(sources) == proof["shard_count"] == 260
    assert len({s["path"] for s in sources}) == len(sources)
    assert sum(s["size"] for s in sources) == proof["total_bytes"]
    assert digest(DATASET / "corpus-source.json") == proof["inventory_manifest_sha256"]
    assert {s["path"]: s["oid"] for s in sources} == {d["path"]: d["oid"] for d in dates}
    latest = max((d["lastCommit"]["date"], d["lastCommit"]["id"]) for d in dates)
    assert latest == (proof["last_contributing_change_utc"], proof["snapshot_before_cutoff_commit"])
    assert latest[0] < "2026-01-01"
    assert proof["identical_inventory_before_cutoff"] and proof["all_local_payload_sha256_verified"]


@pytest.mark.parametrize("k", [3, 5])
def test_split_fingerprints_and_masks(k):
    split = json.loads((DATASET / "splits.json").read_text())[str(k)]
    counts, hashes = split["counts"], split["sha256"]
    data = load_train(k)
    r, t = data.train, data.last
    assert r.shape == t.shape == (counts["users"], counts["items"])
    assert r.nnz == counts["train"] and r.dtype == np.float32 and t.dtype == np.int64
    assert np.all(r.data == 1) and not r.data.flags.writeable and not t.data.flags.writeable
    assert np.array_equal(r.indptr, t.indptr) and np.array_equal(r.indices, t.indices)
    assert np.diff(r.indptr).min() >= k and np.diff(r.tocsc().indptr).min() >= k
    assert np.all(np.diff(data.users) > 0) and np.all(np.diff(data.items) > 0)
    assert [doc[0] for doc in data.docs] == data.items.tolist()
    assert all(title and 10 <= len(lead.split()) <= 240 and url for _, title, lead, url in data.docs)
    assert hashes["users"] == fingerprint(data.users) and hashes["items"] == fingerprint(data.items)

    val = load_targets(data)
    final = load_targets(data, final=True)
    assert val.total_pairs == counts["total_validation"]
    assert final.total_pairs == counts["total_test"]
    for phase, target, key in [("val", val, "validation_editors"), ("test", final, "test_editors")]:
        assert target.truth.nnz == counts[phase]
        assert np.count_nonzero(np.diff(target.truth.indptr)) == counts[key]
        assert target.truth.multiply(target.exclude).nnz == 0
    assert (val.exclude != r).nnz == (final.exclude != (r + val.truth)).nnz == 0
    for name, mat in [("train", r), ("last", t), ("val", val.truth), ("test", final.truth)]:
        assert hashes[name] == fingerprint(mat.indptr, mat.indices, mat.data)
