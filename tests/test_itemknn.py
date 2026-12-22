"""M1 with the real similarity and history modules."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from viwiki.data import CUTOFF
from viwiki.models.itemknn import ItemKNN, _l2_normalize_rows


@pytest.fixture
def data():
    # Five editors with histories AB, AC, AC, BD, CE. Article degrees: 3, 2, 3, 1, 1.
    train = csr_matrix(
        [[1, 1, 0, 0, 0], [1, 0, 1, 0, 0], [1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 1, 0, 1]],
        dtype=np.float32,
    )
    last = train.astype(np.int64)
    last.data[:] = CUTOFF - 180 * 86400
    last.data[1] -= 180 * 86400
    for matrix in (train, last):
        for array in (matrix.indptr, matrix.indices, matrix.data):
            array.flags.writeable = False
    return SimpleNamespace(train=train, last=last, users=np.arange(5), items=np.arange(10, 15))


def test_itemknn_fit_score_order_and_batch_invariance(data):
    config = {"n": 1, "days": 0, "seed": 7}
    model = ItemKNN()
    assert model.fit(data, config) is model

    # One neighbor per source. E chooses C but C chooses A, so S != S.T.
    a, b, c = 2 / 3, 1 / np.sqrt(2), 1 / np.sqrt(3)
    expected = np.array(
        [
            [0, 0, a, b, 0],
            [a, 0, a, 0, 0],
            [a, 0, a, 0, 0],
            [0, b, 0, b, 0],
            [a, 0, c, 0, 0],
        ]
    )
    for batch in ([1, 0], [1], [0], [4, 3, 0, 2, 4], []):
        users = np.array(batch, dtype=np.int64)
        scores = model.score(users)
        assert scores.shape == (len(batch), 5) and scores.dtype == np.float32
        assert np.isfinite(scores).all()
        np.testing.assert_allclose(scores, expected[users], rtol=1e-6)
    again = ItemKNN().fit(data, config)
    np.testing.assert_array_equal(again.score(data.users), model.score(data.users))


def test_decay_reverses_order_of_unseen_articles(data):
    users = np.array([0])
    uniform = ItemKNN().fit(data, {"n": 1, "days": 0, "seed": 7}).score(users)[0]
    decayed = ItemKNN().fit(data, {"n": 1, "days": 180, "seed": 7}).score(users)[0]
    # A contributes to C after one half-life, B to D after two.
    assert uniform[3] > uniform[2] and decayed[2] > decayed[3]
    np.testing.assert_allclose(decayed, [0, 0, 1 / 3, 0.25 / np.sqrt(2), 0], rtol=1e-6)


def test_normalization_preserves_csr_order_and_empty_rows():
    raw = csr_matrix([[1, 0, 1], [0, 0, 0]], dtype=np.float32)
    v = _l2_normalize_rows(raw)
    np.testing.assert_array_equal(v.indices, [0, 2])
    np.testing.assert_array_equal(raw.data, [1, 1])
    np.testing.assert_allclose(v.toarray(), raw.toarray() / np.sqrt(2), rtol=1e-6)
