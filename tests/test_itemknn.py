from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

from viwiki.models.itemknn import ItemKNN
from viwiki.shared.similarity import T0_TRAIN_END


def _make_toy_data(days: float = 0.0):
    R = sp.csr_matrix(
        np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]], dtype=np.float32)
    )
    dt = int(days * 86_400)
    T = sp.csr_matrix(
        np.array(
            [[T0_TRAIN_END - dt, T0_TRAIN_END, 0], [0, T0_TRAIN_END - dt, T0_TRAIN_END]],
            dtype=np.int64,
        )
    )
    T.data = np.array(
        [T0_TRAIN_END - dt, T0_TRAIN_END, T0_TRAIN_END - dt, T0_TRAIN_END],
        dtype=np.int64,
    )
    return SimpleNamespace(
        users=np.array([100, 200], dtype=np.int64),
        items=np.array([10, 20, 30], dtype=np.int64),
        train=R,
        last=T,
        known=R.copy(),
    )


def test_itemknn_fit_score_order_and_batch_invariance():
    data = _make_toy_data(days=0.0)
    model = ItemKNN().fit(data, {"n": 2, "days": 0, "seed": 7})

    s_both = model.score(np.array([1, 0], dtype=np.int64))
    s_1 = model.score(np.array([1], dtype=np.int64))
    s_0 = model.score(np.array([0], dtype=np.int64))

    assert s_both.shape == (2, 3)
    assert s_both.dtype == np.float32
    assert np.all(np.isfinite(s_both))
    assert np.allclose(s_both[0], s_1[0])
    assert np.allclose(s_both[1], s_0[0])