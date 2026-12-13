"""Exact full-sort equivalence for partitioned selection, including cutoff ties."""

import numpy as np
import pytest

from viwiki.evaluation import rank_scores


def _full_reference(scores, known, raw_ids, k):
    permitted = np.setdiff1d(np.arange(len(scores)), np.asarray(known, dtype=np.int64))
    return permitted[np.lexsort((raw_ids[permitted], -scores[permitted]))[:k]]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["continuous", "integer_ties", "all_tied", "near_ties"])
def test_partition_selection_matches_full_lexsort_many_random_cases(dtype, mode):
    rng = np.random.default_rng(2026)
    for n_items in (1, 2, 3, 10, 21, 100, 4225):
        raw_ids = rng.permutation(n_items).astype(np.int64) * 100003 + 7
        raw_ids[0] = 0  # A real raw zero is eligible, with shuffled map order.
        for trial in range(12):
            if mode == "continuous":
                scores = rng.normal(size=n_items).astype(dtype)
            elif mode == "integer_ties":
                scores = rng.integers(-2, 3, size=n_items).astype(dtype)
            elif mode == "all_tied":
                scores = np.full(n_items, trial - 6, dtype=dtype)
            else:
                scores = np.ones(n_items, dtype=dtype)
                scores[::3] = np.nextafter(dtype(1), dtype(2))
                scores[1::3] = np.nextafter(dtype(1), dtype(0))
            known = rng.choice(n_items, size=trial % (n_items + 1), replace=False)
            for k in (1, 2, 10, 20, n_items, n_items + 3):
                actual = rank_scores(scores, known, raw_ids, k)
                expected = _full_reference(scores, known, raw_ids, k)
                np.testing.assert_array_equal(actual, expected)
                assert len(actual) == min(k, n_items - len(known))
                assert len(np.unique(actual)) == len(actual)
                assert not np.isin(actual, known).any()


def test_cutoff_tie_uses_raw_ids_beyond_arbitrary_partition_subset():
    scores = np.array([10.0, 5.0, 5.0, 5.0, 5.0, 5.0, 0.0])
    raw_ids = np.array([200, 900, 800, 700, 0, 100, 600])
    np.testing.assert_array_equal(rank_scores(scores, [], raw_ids, 3), [0, 4, 5])
    np.testing.assert_array_equal(rank_scores(scores, [0, 4], raw_ids, 3), [5, 3, 2])


def test_extreme_scores_signed_zeros_and_large_raw_ids_are_not_rounded():
    scores = np.array([-1e300, -0.0, 0.0, 1e300, np.nextafter(1.0, 2.0), 1.0])
    raw_ids = np.array([2**62, 2**62 + 3, 0, 2**62 + 7, 2**62 + 8, 2**62 + 9], dtype=np.int64)
    for k in range(1, 8):
        np.testing.assert_array_equal(
            rank_scores(scores, [], raw_ids, k), _full_reference(scores, [], raw_ids, k)
        )


@pytest.mark.parametrize("known", [[], [0], [0, 0, 2], [0, 1, 2, 3]])
def test_no_or_short_candidate_lists_match_full_reference(known):
    scores = np.array([2.0, 2.0, -1.0, 5.0])
    raw_ids = np.array([50, 0, 70, 30])
    np.testing.assert_array_equal(
        rank_scores(scores, known, raw_ids, 10), _full_reference(scores, known, raw_ids, 10)
    )


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_integer_scores_are_sorted_without_overflow(dtype):
    limits = np.iinfo(dtype)
    scores = np.array([limits.min, 1, limits.max, 1], dtype=dtype)
    page_ids = np.array([10, 40, 20, 30])
    np.testing.assert_array_equal(rank_scores(scores, [], page_ids, 4), [2, 3, 1, 0])
