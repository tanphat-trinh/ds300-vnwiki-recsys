"""M4 tests for LinearSVM using hand-crafted TF-IDF fixtures."""

from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import csr_matrix, vstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC

from viwiki.api import Article, TrainData
from viwiki.evaluation import rank_scores
from viwiki.models.linear_svm import LinearSVM
from viwiki.shared import sampling, text


def _readonly_csr(mat: csr_matrix) -> csr_matrix:
    for arr in (mat.indptr, mat.indices, mat.data):
        arr.flags.writeable = False
    return mat


def _normalize_rows(dense: np.ndarray) -> csr_matrix:
    norms = np.linalg.norm(dense, axis=1, keepdims=True)
    safe = np.where(norms > 0, norms, 1.0)
    return _readonly_csr(csr_matrix((dense / safe).astype(np.float32)))


def _svm_fixture():
    """Small read-only TrainData plus distinct candidate X and historical Y matrices."""
    n_users, n_items, n_features = 3, 25, 6
    train_dense = np.zeros((n_users, n_items), dtype=np.float32)
    train_dense[0, [0, 1, 2]] = 1.0
    train_dense[1, [3, 4, 5, 6]] = 1.0
    train_dense[2, [7, 8, 9]] = 1.0

    known_dense = train_dense.copy()
    # Known-only pairs (not in train, must still be excluded from negatives).
    known_dense[0, [10, 11]] = 1.0
    known_dense[2, 12:22] = 1.0  # leaves 12 unseen (< floor 16)

    train = _readonly_csr(csr_matrix(train_dense))
    known = _readonly_csr(csr_matrix(known_dense))
    last = _readonly_csr(train.astype(np.int64) * 100)

    users = np.array([101, 202, 303], dtype=np.int64)
    items = np.arange(1000, 1000 + n_items, dtype=np.int64)
    users.flags.writeable = False
    items.flags.writeable = False
    candidates = tuple(Article(int(p), int(p + 100), 10, "t", "l") for p in items)
    historical = tuple(candidates[i] for i in train.indices)
    data = TrainData(users, items, train, last, known, historical, candidates)

    rng = np.random.default_rng(123)
    x_dense = rng.uniform(0.0, 1.0, size=(n_items, n_features)).astype(np.float32)
    # Give distinct topic structure so classifiers have clear nonzero weights and intercepts.
    x_dense[:3, 0] += 3.0
    x_dense[3:7, 1] += 3.0
    x_dense[7:10, 2] += 3.0
    x_dense[10:, 3] += 1.5
    X = _normalize_rows(x_dense)

    # Make historical Y deliberately different from X[train.indices].
    y_dense = x_dense[train.indices].copy()
    y_dense[:, 4] += 2.5
    y_dense[:, 0] *= 0.5
    Y = _normalize_rows(y_dense)
    return data, X, Y


def _direct_linear_svc(data: TrainData, X: csr_matrix, Y: csr_matrix, u: int, config: dict):
    lo, hi = int(data.train.indptr[u]), int(data.train.indptr[u + 1])
    neg = sampling.svm_negatives(
        data.train,
        data.known,
        u,
        neg_ratio=int(config["neg_ratio"]),
        seed=int(config["seed"]),
    )
    features = vstack((Y[lo:hi], X[neg]), format="csr")
    labels = np.concatenate((np.ones(hi - lo, dtype=np.int8), np.zeros(len(neg), dtype=np.int8)))
    clf = LinearSVC(
        C=float(config["C"]),
        penalty="l2",
        loss="squared_hinge",
        dual=True,
        fit_intercept=True,
        intercept_scaling=1,
        class_weight="balanced",
        random_state=int(config["seed"]),
        tol=1e-3,
        max_iter=1500,
    )
    clf.fit(features, labels)
    return clf, features, labels, neg


def test_fit_and_score_match_direct_linear_svc_and_keep_inputs_readonly():
    data, X, Y = _svm_fixture()
    config = {"C": 1, "neg_ratio": 2, "seed": 7}
    original_config = config.copy()

    with patch.object(text, "tfidf", autospec=True, return_value=(X, Y)) as mock_tfidf:
        model = LinearSVM()
        assert model.fit(data, config) is model
        mock_tfidf.assert_called_once_with(data)

    assert config == original_config

    batch = np.array([0, 1, 2], dtype=np.int64)
    scores = model.score(batch)
    assert scores.shape == (3, len(data.items))
    assert scores.dtype == np.float32
    assert np.isfinite(scores).all()

    for row, u in enumerate(batch):
        clf, _, _, neg = _direct_linear_svc(data, X, Y, int(u), config)
        expected = X @ clf.coef_[0].astype(np.float32)
        assert expected.dtype == np.float32
        np.testing.assert_array_equal(scores[row], expected)
        # Verify negative sample count matches spec for each editor.
        m_pos = int(data.train.indptr[u + 1] - data.train.indptr[u])
        unseen = data.known.shape[1] - int(data.known.indptr[u + 1] - data.known.indptr[u])
        assert len(neg) == min(unseen, max(16, config["neg_ratio"] * m_pos))

    # Editor 0's column 0 (a real article in train) and known-only column 10 are still scored (pre-mask).
    assert np.isfinite(scores[0, 0]) and np.isfinite(scores[0, 10])


def test_uses_historical_y_for_positives_and_candidate_x_for_negatives_and_scoring():
    data, X, Y = _svm_fixture()
    config = {"C": 1.0, "neg_ratio": 2, "seed": 7}

    # Verify exact arguments and feature matrices handed to LinearSVC.
    recorded = []
    real_cls = LinearSVC

    def spy_svc(**kwargs):
        clf = real_cls(**kwargs)
        orig_fit = clf.fit

        def spy_fit(features, labels):
            recorded.append((kwargs, features.copy(), labels.copy()))
            return orig_fit(features, labels)

        clf.fit = spy_fit
        return clf

    with (
        patch.object(text, "tfidf", autospec=True, return_value=(X, Y)),
        patch("viwiki.models.linear_svm.LinearSVC", side_effect=spy_svc),
    ):
        model = LinearSVM().fit(data, config)
        scores_with_y = model.score(np.array([0], dtype=np.int64))

    assert len(recorded) == 1
    kwargs, features, labels = recorded[0]
    assert kwargs == {
        "C": 1.0,
        "penalty": "l2",
        "loss": "squared_hinge",
        "dual": True,
        "fit_intercept": True,
        "intercept_scaling": 1,
        "class_weight": "balanced",
        "random_state": 7,
        "tol": 1e-3,
        "max_iter": 1500,
    }
    lo, hi = int(data.train.indptr[0]), int(data.train.indptr[1])
    neg = sampling.svm_negatives(data.train, data.known, 0, neg_ratio=2, seed=7)
    n_pos = hi - lo
    np.testing.assert_array_equal(labels[:n_pos], np.ones(n_pos, dtype=np.int8))
    np.testing.assert_array_equal(labels[n_pos:], np.zeros(len(neg), dtype=np.int8))
    np.testing.assert_array_equal(features[:n_pos].toarray(), Y[lo:hi].toarray())
    np.testing.assert_array_equal(features[n_pos:].toarray(), X[neg].toarray())

    # If candidate features X[train.indices] were mistakenly used instead of Y, scores would differ.
    wrong_y = _readonly_csr(X[data.train.indices])
    with patch.object(text, "tfidf", autospec=True, return_value=(X, wrong_y)):
        scores_with_x_pos = LinearSVM().fit(data, config).score(np.array([0], dtype=np.int64))
    assert not np.allclose(scores_with_y, scores_with_x_pos)


def test_class_weight_balanced_and_float32_coef_and_intercept_dropped():
    data, X, Y = _svm_fixture()
    config = {"C": 1.0, "neg_ratio": 2, "seed": 7}

    with patch.object(text, "tfidf", autospec=True, return_value=(X, Y)):
        model = LinearSVM().fit(data, config)
        scores = model.score(np.array([0], dtype=np.int64))

    clf_balanced, features, labels, _ = _direct_linear_svc(data, X, Y, 0, config)
    clf_unbalanced = LinearSVC(
        C=1.0,
        penalty="l2",
        loss="squared_hinge",
        dual=True,
        fit_intercept=True,
        intercept_scaling=1,
        class_weight=None,
        random_state=7,
        tol=1e-3,
        max_iter=1500,
    ).fit(features, labels)

    # Imbalanced sample count (3 vs 16) makes balanced weighting materially different from None.
    assert not np.allclose(clf_balanced.coef_, clf_unbalanced.coef_)
    assert abs(float(clf_balanced.intercept_[0])) > 1e-4

    # Scores drop intercept and cast coef_[0] to float32.
    w32 = clf_balanced.coef_[0].astype(np.float32)
    np.testing.assert_array_equal(scores[0], X @ w32)
    decision = clf_balanced.decision_function(X)
    assert not np.allclose(scores[0], decision)

    # Dropping the constant intercept preserves exact ranking order on distinct scores.
    known_items = data.known[0].indices
    n_unmasked = len(data.items) - len(known_items)
    rank_no_b = rank_scores(scores[0], known_items, data.items, n_unmasked)
    rank_with_b = rank_scores(decision.astype(np.float32), known_items, data.items, n_unmasked)
    np.testing.assert_array_equal(rank_no_b, rank_with_b)


def test_seed_reproducibility_batch_invariance_and_empty_batch():
    data, X, Y = _svm_fixture()
    config = {"C": 0.1, "neg_ratio": 8, "seed": 17}

    with patch.object(text, "tfidf", autospec=True, return_value=(X, Y)):
        first = LinearSVM().fit(data, config)
        second = LinearSVM().fit(data, config)

    all_scores = first.score(np.array([0, 1, 2], dtype=np.int64))
    again = second.score(np.array([0, 1, 2], dtype=np.int64))
    np.testing.assert_array_equal(all_scores, again)

    reordered = first.score(np.array([2, 0, 1], dtype=np.int64))
    np.testing.assert_array_equal(reordered, all_scores[[2, 0, 1]])

    repeated = first.score(np.array([1, 0, 1], dtype=np.int64))
    np.testing.assert_array_equal(repeated, all_scores[[1, 0, 1]])

    for u in range(3):
        single = first.score(np.array([u], dtype=np.int64))
        np.testing.assert_array_equal(single, all_scores[u : u + 1])

    empty = first.score(np.array([], dtype=np.int64))
    assert empty.shape == (0, len(data.items))
    assert empty.dtype == np.float32


def test_missing_positive_or_negative_class_raises():
    # Editor 0 has 0 positives in train; editor 1 has all items in known (0 unseen negatives).
    n_items = 4
    train = _readonly_csr(
        csr_matrix(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    known = _readonly_csr(
        csr_matrix(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0],
            ],
            dtype=np.float32,
        )
    )
    items = np.arange(n_items, dtype=np.int64)
    candidates = tuple(Article(int(i), int(i + 10), 10, "t", "l") for i in items)
    data = TrainData(
        users=np.array([1, 2], dtype=np.int64),
        items=items,
        train=train,
        last=train.astype(np.int64),
        known=known,
        historical=tuple(candidates[i] for i in train.indices),
        candidates=candidates,
    )
    X = _readonly_csr(csr_matrix(np.eye(n_items, dtype=np.float32)))
    Y = _readonly_csr(X[train.indices])

    with patch.object(text, "tfidf", autospec=True, return_value=(X, Y)):
        model = LinearSVM().fit(data, {"C": 1.0, "neg_ratio": 2, "seed": 7})

    with pytest.raises(ValueError, match="positive"):
        model.score(np.array([0], dtype=np.int64))
    with pytest.raises(ValueError, match="No unseen items"):
        model.score(np.array([1], dtype=np.int64))


def test_convergence_warning_propagates():
    # Construct identical opposing feature vectors with huge C so LIBLINEAR hits max_iter=1500.
    n_items = 20
    train_dense = np.zeros((1, n_items), dtype=np.float32)
    train_dense[0, [0, 1, 2]] = 1.0
    train = _readonly_csr(csr_matrix(train_dense))
    known = train
    items = np.arange(n_items, dtype=np.int64)
    candidates = tuple(Article(int(i), int(i + 10), 10, "t", "l") for i in items)
    data = TrainData(
        users=np.array([1], dtype=np.int64),
        items=items,
        train=train,
        last=train.astype(np.int64),
        known=known,
        historical=tuple(candidates[i] for i in train.indices),
        candidates=candidates,
    )
    rng = np.random.default_rng(99)
    x_dense = rng.normal(0.0, 1.0, size=(n_items, 4)).astype(np.float32)
    X = _normalize_rows(x_dense)
    # Overlap positives directly with candidate vectors to force non-convergence at high C.
    Y = _readonly_csr(X[3:6])

    with patch.object(text, "tfidf", autospec=True, return_value=(X, Y)):
        model = LinearSVM().fit(data, {"C": 1e8, "neg_ratio": 2, "seed": 7})

    with pytest.warns(ConvergenceWarning):
        scores = model.score(np.array([0], dtype=np.int64))
    assert scores.shape == (1, n_items) and np.isfinite(scores).all()
