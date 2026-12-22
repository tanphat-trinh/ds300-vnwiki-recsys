"""Integrate M4/S3 with the actual S1 vectorizer, not a mock."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix, vstack
from sklearn.svm import LinearSVC

from viwiki.api import Article, TrainData
from viwiki.models.linear_svm import LinearSVM
from viwiki.shared.text import tfidf
from viwiki.evaluation import rank_scores

def fixture():
    topics = ("lịch sử", "sinh học", "âm nhạc", "địa lý")
    items = np.arange(1000, 1080, dtype=np.int64)
    candidates = tuple(
        Article(int(p), 100 + j, 1700000000, topics[j // 20],
                topics[j // 20] + (" học thuật" if j % 2 == 0 else " tài liệu"))
        for j, p in enumerate(items)
    )
    rows = [[0, 1, 2], [20, 21, 22, 23], [40, 41, 42, 43, 44]]
    train_arr = np.zeros((3, 80), np.float32)
    for u, idx in enumerate(rows):
        train_arr[u, idx] = 1
    train = csr_matrix(train_arr)
    known_arr = train_arr.copy()
    known_arr[0, 3] = 1
    known_arr[1, 24] = 1
    known_arr[2, 45] = 1
    known = csr_matrix(known_arr)
    historical = tuple(
        Article(int(items[j]), 500 + e, 1660000000,
                topics[j // 20], topics[j // 20] + " tài liệu lịch sử")
        for e, j in enumerate(train.indices)
    )
    last = train.astype(np.int64) * 1700000000
    for a in (train, known, last):
        for v in (a.data, a.indices, a.indptr):
            v.flags.writeable = False
    return TrainData(np.array([11, 21, 31]), items, train, last, known, historical, candidates)

@pytest.mark.parametrize("C", [0.1, 1, 10])
@pytest.mark.parametrize("ratio", [2, 8, 16])
def test_real_tfidf_and_svm(C, ratio):
    data = fixture()
    cfg = {"C": C, "neg_ratio": ratio, "seed": 7}
    X, Y = tfidf(data)
    assert X.shape[0] == 80 and Y.shape[0] == 12
    assert (X[data.train.indices] != Y).nnz > 0
    model = LinearSVM().fit(data, cfg)
    scores = model.score(np.arange(3))
    assert scores.shape == (3, 80)
    assert scores.dtype == np.float32 and np.isfinite(scores).all()
    assert np.count_nonzero(scores) > 0
    for u in range(3):
        lo, hi = data.train.indptr[u:u+2]
        seen = set(data.known[u].indices.tolist())
        unseen = np.array([i for i in range(80) if i not in seen])
        neg = np.random.default_rng(np.random.SeedSequence([7, u])).choice(
            unseen, size=min(len(unseen), max(16, ratio*int(hi-lo))), replace=False)
        assert not seen.intersection(neg)
        clf = LinearSVC(C=C, penalty="l2", loss="squared_hinge", dual=True,
                        fit_intercept=True, intercept_scaling=1,
                        class_weight="balanced", random_state=7, tol=1e-3, max_iter=1500)
        clf.fit(vstack((Y[lo:hi], X[neg]), format="csr"),
                np.r_[np.ones(hi-lo, dtype=np.int8), np.zeros(len(neg), dtype=np.int8)])
        expected = X @ clf.coef_[0].astype(np.float32)
        np.testing.assert_array_equal(scores[u], expected)
        np.testing.assert_array_equal(model.score(np.array([u]))[0], expected)
        ranked = rank_scores(scores[u], data.known[u].indices, data.items, 20)
        assert len(ranked) == 20 and len(set(ranked)) == 20
        # rank_scores returns local indices, not raw page IDs.
        assert not seen.intersection(ranked.tolist())
    np.testing.assert_array_equal(model.score(np.array([2,0,1,2])), scores[[2,0,1,2]])
    assert model.score(np.array([], dtype=np.int64)).shape == (0,80)
    np.testing.assert_array_equal(LinearSVM().fit(data, cfg).score(np.arange(3)), scores)
