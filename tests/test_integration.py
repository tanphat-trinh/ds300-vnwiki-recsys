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
        assert set(archive.files) == {"pairs", "last_train"}
    assert pairs.shape == (700613, 4) and last.shape == (len(pairs),)
    assert np.array_equal(np.lexsort((pairs[:, 1], pairs[:, 0])), np.arange(len(pairs)))
    assert pairs.dtype == last.dtype == np.int64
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
    shards = json.loads((DATASET / "xml.json").read_text())
    assert len(shards) == 46 and sum(x["size"] for x in shards.values()) == 4487946767
    assert all(len(x["sha256"]) == 64 for x in shards.values())
    import gzip

    with np.load(DATASET / "history.npz") as archive:
        first = {r: (p, t) for u, p, t, r in archive["pairs"] if t < CUTOFF}
    leads = []
    for i in (0, 1):
        with gzip.open(DATASET / f"leads-{i}.jsonl.gz") as f:
            leads.extend(map(json.loads, f))
    assert leads == sorted(set(leads))
    assert all(10 <= len(s.split()) <= 240 for s in leads)
    seen = {}
    with gzip.open(DATASET / "revisions.jsonl.gz") as f:
        for role, p, r, t, title, j in map(json.loads, f):
            assert title and START <= t < CUTOFF and 0 <= j < len(leads)
            assert seen.setdefault(r, (p, t, j)) == (p, t, j)
            if role == "hist":
                assert first[r] == (p, t)
            else:
                assert role == "cand"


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
    assert [doc[0] for doc in data.candidates] == data.items.tolist()
    assert all(doc.url.endswith(str(doc.revision_id)) for doc in data.candidates)
    assert len(data.historical) == r.nnz
    assert np.array_equal([doc.page_id for doc in data.historical], data.items[r.indices])
    assert np.all([doc.timestamp for doc in data.historical] <= t.data)
    assert data.known.nnz == counts["known"] > r.nnz
    assert (r.multiply(data.known) != r).nnz == 0
    from viwiki.data import matrix

    with np.load(DATASET / "history.npz") as f:
        pairs = f["pairs"]
        train = pairs[pairs[:, 2] < CUTOFF]
        assert (matrix(train, data.users, data.items) != data.known).nnz == 0
    assert hashes["users"] == fingerprint(data.users) and hashes["items"] == fingerprint(data.items)

    val = load_targets(data)
    final = load_targets(data, final=True)
    assert val.total_pairs == counts["total_validation"]
    assert final.total_pairs == counts["total_test"]
    for phase, target, key in [("val", val, "validation_editors"), ("test", final, "test_editors")]:
        assert target.truth.nnz == counts[phase]
        assert np.count_nonzero(np.diff(target.truth.indptr)) == counts[key]
        assert target.truth.multiply(target.exclude).nnz == 0
    assert (val.exclude != data.known).nnz == (final.exclude != (data.known + val.truth)).nnz == 0
    for name, mat in [
        ("known", data.known),
        ("train", r),
        ("last", t),
        ("val", val.truth),
        ("test", final.truth),
    ]:
        assert hashes[name] == fingerprint(mat.indptr, mat.indices, mat.data)
