"""Full-catalog ranking and macro-averaged metrics for Wikipedia editors.

A nonzero mask entry excludes an article for that editor. Every column,
including column zero, represents a real article.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import sparse


def _positive_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value > 0


def _cutoffs(topks):
    ks = tuple(topks)
    if not ks or not all(_positive_int(k) for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("topks must contain distinct positive integers")
    return ks


def ranking_metrics(relevance, n_relevant: int, topks=(10, 20)) -> dict:
    """Compute binary Recall/NDCG for one editor. Missing ranks count as misses."""
    relevance = np.asarray(relevance, dtype=np.float64)
    if relevance.ndim != 1 or not np.isin(relevance, (0, 1)).all():
        raise ValueError("relevance must be a one-dimensional binary sequence")
    if not _positive_int(n_relevant):
        raise ValueError("Metrics require a positive ground-truth count")
    if relevance.sum() > n_relevant:
        raise ValueError("More hits than ground-truth items")
    result = {}
    for k in _cutoffs(topks):
        hits = relevance[:k]
        discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))
        idcg = (1.0 / np.log2(np.arange(2, min(k, n_relevant) + 2))).sum()
        result[f"recall{k}"] = float(hits.sum() / n_relevant)
        result[f"ndcg{k}"] = float(np.dot(hits, discounts) / idcg)
    return result


def _checked_csr(matrix, name):
    if not sparse.issparse(matrix) or matrix.ndim != 2:
        raise TypeError(f"{name} must be a sparse editor-by-article matrix")
    result = matrix.tocsr(copy=True)
    result.sum_duplicates()
    result.eliminate_zeros()
    if not np.isfinite(result.data).all() or (result.data < 0).any():
        raise ValueError(f"{name} contains invalid entries")
    return result


def _checked_users(users, n_users):
    result = np.asarray(users)
    if result.ndim != 1 or not np.issubdtype(result.dtype, np.integer):
        raise ValueError("users must be a one-dimensional integer sequence")
    if (result < 0).any() or (result >= n_users).any():
        raise ValueError("Editor index outside the training set")
    if len(np.unique(result)) != len(result):
        raise ValueError("Each evaluated editor must occur exactly once")
    return result.astype(np.int64, copy=False)


def _checked_item_ids(item_ids, n_items):
    if item_ids is None:
        return np.arange(n_items, dtype=np.int64)
    item_ids = np.asarray(item_ids)
    if (
        item_ids.shape != (n_items,)
        or not np.issubdtype(item_ids.dtype, np.integer)
        or len(np.unique(item_ids)) != n_items
    ):
        raise ValueError("item_ids must contain unique numeric page IDs in column order")
    return item_ids


def _check_scores(scores):
    if scores.dtype.kind not in "iuf":
        raise ValueError("Scores must be real numbers")
    if not np.isfinite(scores).all():
        raise ValueError("Model scores contain NaN/Inf before candidate masking")


def _topk(scores, known_items, item_ids, k):
    available = np.ones(len(scores), dtype=bool)
    available[known_items] = False
    candidates = np.flatnonzero(available)
    if len(candidates) > k:
        # Partition locates the score cutoff. All articles tied at it compete by page ID.
        values = scores[candidates]
        cutoff = np.partition(values, len(values) - k)[len(values) - k]
        above = candidates[values > cutoff]
        tied = candidates[values == cutoff]
        remaining = k - len(above)
        if len(tied) > remaining:
            tied = tied[np.argpartition(item_ids[tied], remaining - 1)[:remaining]]
        candidates = np.concatenate((above, tied))
    values = scores[candidates]
    # Integer negation can overflow for unsigned scores and the smallest signed integer.
    descending = -values if values.dtype.kind == "f" else ~values
    return candidates[np.lexsort((item_ids[candidates], descending))]


def rank_scores(scores, known_items, item_ids, k):
    """Return unmasked column indices by descending score, then ascending page ID."""
    scores = np.asarray(scores)
    if scores.ndim != 1:
        raise ValueError("Expected one score per article")
    _check_scores(scores)
    item_ids = _checked_item_ids(item_ids, len(scores))
    if not _positive_int(k):
        raise ValueError("K must be a positive integer")
    known_items = np.asarray(known_items)
    if known_items.ndim != 1 or (known_items.size and known_items.dtype.kind not in "iu"):
        raise ValueError("Expected a vector of known article indices")
    if (known_items < 0).any() or (known_items >= len(scores)).any():
        raise ValueError("Known article outside the catalog")
    return _topk(scores, known_items.astype(np.int64, copy=False), item_ids, k)


def _rankings(model, users, known, item_ids, k, batch_size):
    """Share ranking and output formatting between evaluation and the demo."""
    if not _positive_int(batch_size) or not _positive_int(k):
        raise ValueError("batch_size and k must be positive integers")
    n_items = known.shape[1]
    item_ids = _checked_item_ids(item_ids, n_items)
    records = []
    for start in range(0, len(users), batch_size):
        batch = users[start : start + batch_size]
        scores = np.asarray(model.score(batch))
        if scores.shape != (len(batch), n_items):
            raise ValueError(f"Model score shape {scores.shape}, expected {(len(batch), n_items)}")
        _check_scores(scores)
        for row, user in enumerate(batch):
            seen = known.indices[known.indptr[user] : known.indptr[user + 1]]
            ranking = _topk(scores[row], seen, item_ids, k)
            records.extend(
                (int(user), int(item), rank, float(scores[row, item]))
                for rank, item in enumerate(ranking, 1)
            )
    return pd.DataFrame(records, columns=["user_idx", "item_idx", "rank", "score"])


def recommend(model, user_indices, known, item_ids=None, k=10, batch_size=128):
    """Rank articles using the phase-specific exclusion mask, without labels."""
    known = _checked_csr(known, "known")
    users = _checked_users(user_indices, known.shape[0])
    return _rankings(model, users, known, item_ids, k, batch_size)


def evaluate(
    model,
    users,
    ground_truth,
    candidate_mask,
    topks: Sequence[int] = (10, 20),
    batch_size=128,
    item_ids=None,
):
    """Average metrics equally over the supplied editors with at least one label."""
    known = _checked_csr(candidate_mask, "candidate_mask")
    truth = _checked_csr(ground_truth, "ground_truth")
    if known.shape != truth.shape:
        raise ValueError("Ground truth and candidate mask must have the same shape")
    users = _checked_users(users, known.shape[0])
    users = users[np.diff(truth.indptr)[users] > 0]
    if len(users) == 0:
        raise ValueError("No eligible editors with nonempty ground truth")
    if known[users].multiply(truth[users]).nnz:
        raise ValueError("Ground truth overlaps known positives")
    topks = _cutoffs(topks)
    topk = _rankings(model, users, known, item_ids, max(topks), batch_size)

    # Every eligible editor has an unmasked label, hence at least one ranked article.
    rows = []
    for user, group in topk.groupby("user_idx", sort=False):
        actual = truth.indices[truth.indptr[user] : truth.indptr[user + 1]]
        relevance = np.isin(group["item_idx"].to_numpy(), actual, assume_unique=True)
        rows.append({"user_idx": user, **ranking_metrics(relevance, len(actual), topks)})
    per_user = pd.DataFrame(rows)
    metrics = per_user.drop(columns="user_idx").mean().to_dict()
    metrics.update(n_users=len(per_user), n_items_catalog=known.shape[1])
    return {"metrics": metrics, "per_user": per_user, "topk": topk}
