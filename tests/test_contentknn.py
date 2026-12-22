import numpy as np
import pytest
from scipy.sparse import csr_matrix

from viwiki.api import Article, TrainData
from viwiki.data import CUTOFF
from viwiki.models.contentknn import ContentKNN
from viwiki.shared import similarity


@pytest.mark.parametrize("use_stub", [True, False], ids=["isolated", "real-s1-s2"])
@pytest.mark.parametrize("days, first, second", [(0, 1.0, 1.0), (180, 0.5, 0.25)])
def test_revision_scores_before_mask(monkeypatch, days, first, second, use_stub):
    items = np.arange(10, 16)
    leads = ("mây", "sông", "mây", "sông", "đất", "lửa")
    candidates = tuple(Article(i, i, 10, "", t) for i, t in zip(items, leads))
    historical = (
        Article(10, 1, 1, "", "sông"),
        Article(11, 2, 2, "", "sông mây"),
        Article(10, 3, 3, "", "mây"),
        Article(14, 4, 4, "", "đất"),
    )
    train = csr_matrix(
        [[1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0]], dtype=np.float32
    )
    last = train.astype(np.int64)
    last.data[:] = CUTOFF - np.array([180, 360, 180, 180]) * 86400
    # An extra known-only pair must not shift the historical offsets.
    known = train.maximum(csr_matrix(([1.0], ([0], [3])), shape=train.shape, dtype=np.float32))
    data = TrainData(np.arange(3), items, train, last, known, historical, candidates)
    half = 1 / np.sqrt(2)

    # Fixed S2 outputs for this tiny corpus. Only "mây" and "sông" survive DF.
    def neighbors(source, target, source_items, n, *, block_size):
        assert n == 3 and block_size > 0
        np.testing.assert_array_equal(source_items, [0, 1, 0, 4])
        np.testing.assert_allclose(
            source.toarray(), [[0, 1], [half, half], [1, 0], [0, 0]], rtol=1e-6
        )
        np.testing.assert_array_equal(
            target.toarray(), [[1, 0], [0, 1], [1, 0], [0, 1], [0, 0], [0, 0]]
        )
        return csr_matrix([
            [0, 1, 0, 1, 0, 0],
            [half, 0, half, half, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ], dtype=np.float32)

    def history_weights(received, horizon):
        assert received is data and horizon == days
        h = train.copy()
        h.data[:] = [first, second, first, first]
        return h

    if use_stub:
        monkeypatch.setattr(similarity, "neighbors", neighbors)
        monkeypatch.setattr(similarity, "history_weights", history_weights)
    config = {"n": 3, "days": days, "seed": 7}
    model = ContentKNN().fit(data, config)
    s = second * half
    # The third editor has no surviving terms and must receive finite zeros.
    expected = np.array([[s, first, s, first + s, 0, 0], [0, 0, first, 0, 0, 0], [0] * 6])
    for users in (data.users, np.array([1, 2, 0, 1]), np.array([0]), np.array([], dtype=int)):
        scores = model.score(users)
        assert np.isfinite(scores).all()
        np.testing.assert_allclose(scores, expected[users], rtol=1e-6)
    again = ContentKNN().fit(data, config)
    np.testing.assert_array_equal(again.score(data.users), model.score(data.users))
    np.testing.assert_array_equal(train.data, [1, 1, 1, 1])
