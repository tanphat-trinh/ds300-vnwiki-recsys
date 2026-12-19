"""Negative sampling excludes all observed training pairs, even without usable text."""

import numpy as np
from scipy.sparse import csr_matrix


def bpr_negatives(rng: np.random.Generator, users: np.ndarray, known: csr_matrix) -> np.ndarray:
    """Draw one local item per positive with the trainer RNG."""
    n = known.shape[1]
    if np.any(np.diff(known.indptr)[users] == n):
        raise ValueError("No unseen items")
    result = np.empty(len(users), dtype=np.int64)
    pending = np.arange(len(users))
    while pending.size:
        result[pending] = rng.integers(n, size=pending.size)
        seen = np.asarray(known[users[pending], result[pending]]).ravel().astype(bool)
        pending = pending[seen]
    return result


def svm_negatives(
    train: csr_matrix, known: csr_matrix, user_idx: int, *, neg_ratio: int, seed: int
) -> np.ndarray:
    """Size by train degree, draw without replacement outside known."""
    lo, hi = known.indptr[user_idx : user_idx + 2]
    other = np.setdiff1d(np.arange(known.shape[1]), known.indices[lo:hi], assume_unique=True)
    if not other.size:
        raise ValueError("No unseen items")
    degree = train.indptr[user_idx + 1] - train.indptr[user_idx]
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(user_idx)]))
    return rng.choice(other, size=min(len(other), max(16, neg_ratio * int(degree))), replace=False)
