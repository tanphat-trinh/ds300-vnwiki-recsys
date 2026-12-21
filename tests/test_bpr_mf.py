"""Tests for the BPR-MF model fit and scoring."""

import numpy as np
from scipy.sparse import csr_matrix

from viwiki.api import TrainData
from viwiki.models.bpr_mf import BPRMF
from viwiki.shared.bpr import train_bpr


def _fit_fixture():
    U, I = 3, 5
    train = csr_matrix(
        (np.ones(5, dtype=np.float32), ([0, 0, 1, 2, 2], [0, 1, 2, 3, 4])),
        shape=(U, I),
    )
    known = csr_matrix(
        (
            np.ones(7, dtype=np.float32),
            ([0, 0, 0, 1, 1, 2, 2], [0, 1, 2, 2, 4, 3, 4]),
        ),
        shape=(U, I),
    )
    data = TrainData(
        users=np.arange(U, dtype=np.int64),
        items=np.arange(I, dtype=np.int64),
        train=train,
        last=csr_matrix((U, I), dtype=np.float32),
        known=known,
        historical=(),
        candidates=(),
    )
    config = {
        "dim": 3,
        "epochs": 2,
        "batch_size": 2,
        "lr": 0.01,
        "reg": 0.001,
        "seed": 17,
    }
    return U, I, data, config


def test_fit_uses_identity_trainer_and_saves_float32_embedding():
    U, I, data, config = _fit_fixture()
    model = BPRMF()

    assert model.fit(data, config) is model
    assert model.emb.shape == (U + I, 3)
    assert model.emb.dtype == np.float32
    assert model._n_users == U

    expected = train_bpr(
        data.train,
        data.known,
        lambda ego: ego,
        dim=config["dim"],
        epochs=config["epochs"],
        batch_size=config["batch_size"],
        lr=config["lr"],
        reg=config["reg"],
        seed=config["seed"],
    )
    np.testing.assert_array_equal(model.emb, expected)


def test_fit_leaves_train_and_known_unchanged():
    _, _, data, config = _fit_fixture()
    train_before = data.train.copy()
    known_before = data.known.copy()

    BPRMF().fit(data, config)

    for matrix, expected in (
        (data.train, train_before),
        (data.known, known_before),
    ):
        assert matrix.shape == expected.shape
        assert matrix.nnz == expected.nnz
        np.testing.assert_array_equal(matrix.data, expected.data)
        np.testing.assert_array_equal(matrix.indices, expected.indices)
        np.testing.assert_array_equal(matrix.indptr, expected.indptr)


def test_score_uses_item_offset_and_preserves_user_order():
    U, I, data, config = _fit_fixture()
    model = BPRMF().fit(data, config)

    users = np.array([1, 0, 1], dtype=np.int64)
    expected = model.emb[users] @ model.emb[U:].T
    scores = model.score(users)
    assert scores.shape == (3, I)
    assert scores.dtype == np.float32
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(scores, expected, rtol=0, atol=0)

    base = model.score(np.array([0, 1], dtype=np.int64))
    reversed_users = model.score(np.array([1, 0], dtype=np.int64))
    np.testing.assert_array_equal(reversed_users, base[::-1])
    np.testing.assert_array_equal(scores[0], scores[2])
    np.testing.assert_allclose(
        model.score(np.array([1], dtype=np.int64)),
        base[1:2],
        rtol=1e-6,
        atol=1e-7,
    )

    empty = model.score(np.array([], dtype=np.int64))
    assert empty.shape == (0, I)
