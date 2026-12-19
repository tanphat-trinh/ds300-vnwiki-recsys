"""Record counts and structural fingerprints without running any model."""

import hashlib
import json
from pathlib import Path

import numpy as np

from viwiki.data import load_train
from viwiki.targets import load_targets


def fingerprint(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(a.tobytes())
    return h.hexdigest()


def summary(directory, k):
    data = load_train(k, directory)
    val = load_targets(data, directory=directory)
    test = load_targets(data, directory=directory, final=True)
    matrices = dict(
        train=data.train, last=data.last, known=data.known, val=val.truth, test=test.truth
    )
    counts = dict(
        users=len(data.users),
        items=len(data.items),
        train=data.train.nnz,
        known=data.known.nnz,
        val=val.truth.nnz,
        test=test.truth.nnz,
        validation_editors=int(np.count_nonzero(np.diff(val.truth.indptr))),
        test_editors=int(np.count_nonzero(np.diff(test.truth.indptr))),
        total_validation=val.total_pairs,
        total_test=test.total_pairs,
    )
    hashes = dict(users=fingerprint(data.users), items=fingerprint(data.items))
    for name, m in matrices.items():
        hashes[name] = fingerprint(m.indptr, m.indices, m.data)
    return dict(counts=counts, sha256=hashes)


if __name__ == "__main__":
    directory = Path("rebuild/dataset")
    splits = {k: summary(directory, k) for k in (3, 5)}
    (directory / "splits.json").write_text(json.dumps(splits, indent=2) + "\n")
