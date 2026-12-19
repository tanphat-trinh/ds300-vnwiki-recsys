"""Build the catalog and read-only CSR matrices from training interactions."""

import gzip
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .api import Article, TrainData

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
START = 1640995200  # 2022-01-01 UTC
CUTOFF = 1767225600  # 2026-01-01 UTC
VALID_END = 1780272000  # 2026-06-01 UTC
END = 1796083200  # 2026-12-01 UTC


def peel(rows, cols, k):
    """Simultaneously prune both sides to a fixed point on unique edges."""
    users, u = np.unique(rows, return_inverse=True)
    items, i = np.unique(cols, return_inverse=True)
    live = np.ones(len(u), dtype=bool)
    while True:
        ud = np.bincount(u[live], minlength=len(users))
        idg = np.bincount(i[live], minlength=len(items))
        following = live & (ud[u] >= k) & (idg[i] >= k)
        if np.array_equal(live, following):
            return users[ud >= k], items[idg >= k]
        live = following


def matrix(pairs, users, items, values=None):
    """Project existing raw IDs only, then translate to zero-based indices."""
    u, i = pairs[:, :2].T
    keep = np.isin(u, users) & np.isin(i, items)
    data = np.ones(keep.sum(), dtype=np.float32) if values is None else values[keep]
    indices = np.searchsorted(users, u[keep]), np.searchsorted(items, i[keep])
    result = csr_matrix((data, indices), shape=(len(users), len(items)))
    if result.nnz != len(data):
        raise ValueError("Duplicate editor-page pair")
    return result


def load_train(k: int = 3, directory: Path = DATASET) -> TrainData:
    if k not in (3, 5):
        raise ValueError("Only cores 3 and 5 are defined")
    with np.load(directory / "history.npz") as archive:
        pairs = archive["pairs"]
        old = pairs[:, 2] < CUTOFF
        pairs = pairs[old]
        last = archive["last_train"][old]
    if np.any(pairs[:, 2] < START) or np.any(last < pairs[:, 2]) or np.any(last >= CUTOFF):
        raise ValueError("Invalid training timestamps")
    candidates, historical = read_documents(directory)
    if len(np.unique(pairs[:, 3])) != len(pairs):
        raise ValueError("Duplicate first revision")
    usable = np.isin(pairs[:, 1], list(candidates)) & np.isin(pairs[:, 3], list(historical))
    edges = pairs[usable]
    users, items = peel(edges[:, 0], edges[:, 1], k)
    if not len(items):
        raise ValueError("Empty training catalog")
    train = matrix(edges, users, items)
    times = matrix(edges, users, items, last[usable])
    known = matrix(pairs, users, items)
    # Align documents with CSR offsets, even if the archive was shuffled.
    ids = matrix(edges, users, items, edges[:, 3]).data
    first = matrix(edges, users, items, edges[:, 2]).data
    history = tuple(historical[r] for r in ids)
    for doc, page, t in zip(history, items[train.indices], first, strict=True):
        if doc.page_id != page or doc.timestamp != t:
            raise ValueError("Historical revision mismatch")
    for arr in (users, items):
        arr.flags.writeable = False
    for mat in (train, times, known):
        for arr in (mat.indptr, mat.indices, mat.data):
            arr.flags.writeable = False
    return TrainData(
        users, items, train, times, known, history, tuple(candidates[p] for p in items)
    )


def read_documents(directory):
    leads = []
    for i in (0, 1):
        with gzip.open(directory / f"leads-{i}.jsonl.gz") as stream:
            leads.extend(map(json.loads, stream))
    candidates, historical = {}, {}
    with gzip.open(directory / "revisions.jsonl.gz") as stream:
        for role, p, r, t, title, j in map(json.loads, stream):
            if not (
                role in ("cand", "hist")
                and p > 0
                and r > 0
                and START <= t < CUTOFF
                and title
                and 0 <= j < len(leads)
            ):
                raise ValueError("Invalid revision metadata")
            dest, key = (candidates, p) if role == "cand" else (historical, r)
            if key in dest:
                raise ValueError("Duplicate revision mapping")
            dest[key] = Article(p, r, t, title, leads[j])
    return candidates, historical
