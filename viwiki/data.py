"""Build the catalog and read-only CSR matrices from training interactions."""

import gzip
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .api import TrainData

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
    with gzip.open(directory / "articles.jsonl.gz", "rt", encoding="utf-8") as handle:
        docs = {row[0]: tuple(row) for row in map(json.loads, handle)}
    edges = pairs[np.isin(pairs[:, 1], list(docs))]
    users, items = peel(edges[:, 0], edges[:, 1], k)
    if not len(items):
        raise ValueError("Empty training catalog")
    train = matrix(pairs, users, items)
    times = matrix(pairs, users, items, last)
    for array in (
        users,
        items,
        train.indptr,
        train.indices,
        train.data,
        times.indptr,
        times.indices,
        times.data,
    ):
        array.flags.writeable = False
    return TrainData(users, items, train, times, tuple(docs[i] for i in items))
