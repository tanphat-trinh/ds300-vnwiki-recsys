"""S3 verification tests for negative sampling outside known."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from viwiki.shared.sampling import bpr_negatives, svm_negatives


def _readonly(mat: csr_matrix) -> csr_matrix:
    for arr in (mat.indptr, mat.indices, mat.data):
        arr.flags.writeable = False
    return mat


def test_svm_negatives_known_only_exclusion_and_sample_counts():
    # 40 articles.
    # Editor 0: 3 train edges, plus 2 known-only edges (total |K_0| = 5, 35 unseen).
    # Editor 1: 3 train edges, plus 27 known-only edges (total |K_1| = 30, 10 unseen < 16).
    n_items = 40
    train_mat = np.zeros((2, n_items), dtype=np.float32)
    train_mat[0, [0, 2, 5]] = 1.0
    train_mat[1, [1, 3, 4]] = 1.0

    known_mat = train_mat.copy()
    known_only_u0 = [10, 20]
    known_mat[0, known_only_u0] = 1.0
    known_mat[1, 5:32] = 1.0

    train = _readonly(csr_matrix(train_mat))
    known = _readonly(csr_matrix(known_mat))

    # Regime 1 (floor 16): neg_ratio * m_+ = 2 * 3 = 6 < 16 -> 16 samples.
    # Even though |K_0| = 5, count uses train degree (3), and excludes known_only_u0.
    neg_floor = svm_negatives(train, known, 0, neg_ratio=2, seed=7)
    assert len(neg_floor) == 16
    assert len(set(neg_floor.tolist())) == 16
    assert not known[0, neg_floor].nnz
    assert set(known_only_u0).isdisjoint(neg_floor.tolist())

    # Regime 2 (above floor): neg_ratio * m_+ = 8 * 3 = 24 > 16 -> 24 samples.
    # If known degree (5) were mistakenly used, 8 * 5 = 40 would be capped at 35 instead of 24.
    neg_scaled = svm_negatives(train, known, 0, neg_ratio=8, seed=7)
    assert len(neg_scaled) == 24
    assert len(set(neg_scaled.tolist())) == 24
    assert not known[0, neg_scaled].nnz

    # Regime 3 (capped by unseen count): I - |K_1| = 10 < 16 -> takes all 10 unseen items.
    neg_capped = svm_negatives(train, known, 1, neg_ratio=2, seed=7)
    expected_unseen_u1 = sorted(set(range(n_items)) - set(known[1].indices.tolist()))
    assert len(neg_capped) == 10
    assert sorted(neg_capped.tolist()) == expected_unseen_u1


def test_svm_negatives_reproducibility_and_exact_seed_sequence():
    n_items = 30
    train_mat = np.zeros((2, n_items), dtype=np.float32)
    train_mat[0, [0, 4, 9]] = 1.0
    train_mat[1, [2, 6, 11]] = 1.0
    known_mat = train_mat.copy()
    known_mat[0, 15] = 1.0

    train = _readonly(csr_matrix(train_mat))
    known = _readonly(csr_matrix(known_mat))

    u = 0
    seed = 17
    actual = svm_negatives(train, known, u, neg_ratio=8, seed=seed)
    other = np.setdiff1d(np.arange(n_items), known[u].indices, assume_unique=True)
    expected = np.random.default_rng(np.random.SeedSequence([seed, u])).choice(
        other, size=24, replace=False
    )
    np.testing.assert_array_equal(actual, expected)

    # Independent of call order across editors and repeatable with same seed.
    u1_first = svm_negatives(train, known, 1, neg_ratio=2, seed=seed)
    u0_after = svm_negatives(train, known, 0, neg_ratio=8, seed=seed)
    u1_second = svm_negatives(train, known, 1, neg_ratio=2, seed=seed)
    np.testing.assert_array_equal(u0_after, actual)
    np.testing.assert_array_equal(u1_first, u1_second)


def test_svm_negatives_raises_when_all_items_known():
    train = _readonly(csr_matrix([[1.0, 1.0, 0.0]], dtype=np.float32))
    known = _readonly(csr_matrix([[1.0, 1.0, 1.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="No unseen items"):
        svm_negatives(train, known, 0, neg_ratio=2, seed=7)


def test_bpr_negatives_known_only_reproducibility_and_exhaustion():
    # Editor 0 has only item 3 unseen (item 2 is known-only).
    # Editor 1 has items 0 and 2 unseen.
    known = _readonly(
        csr_matrix(
            [
                [1.0, 1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    )
    users = np.array([0, 1, 0, 1, 1, 0], dtype=np.int64)
    first = bpr_negatives(np.random.default_rng(7), users, known)
    second = bpr_negatives(np.random.default_rng(7), users, known)
    assert first.dtype == np.int64
    assert first.shape == users.shape
    np.testing.assert_array_equal(first, second)
    assert np.all(first[users == 0] == 3)
    assert set(first[users == 1].tolist()).issubset({0, 2})
    assert not np.any(np.asarray(known[users, first]).ravel().astype(bool))

    exhausted = _readonly(csr_matrix([[1.0, 1.0], [1.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="No unseen items"):
        bpr_negatives(np.random.default_rng(7), np.array([1, 0], dtype=np.int64), exhausted)
