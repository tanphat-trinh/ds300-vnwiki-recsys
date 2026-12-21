from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

from viwiki.shared.similarity import T0_TRAIN_END, history_weights, neighbors


def _make_toy_data(days: float = 0.0):
    # U=2, I=3: u0 sửa (0, 1), u1 sửa (1, 2)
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


def test_history_weights_decay_and_structure():
    data = _make_toy_data(days=180.0)
    H = history_weights(data, days=180)
    assert H.shape == data.train.shape
    assert np.array_equal(H.indptr, data.train.indptr)
    assert np.array_equal(H.indices, data.train.indices)
    assert np.allclose(H.data, [0.5, 1.0, 0.5, 1.0], atol=1e-6)


def test_neighbors_self_exclusion_and_last_block():
    src = sp.csr_matrix(
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    )
    source_items = np.array([0, 1, 2], dtype=np.int64)
    full = neighbors(src, src, source_items, n=1, block_size=10)
    by_blocks = neighbors(src, src, source_items, n=1, block_size=2)

    assert full.nnz == 0
    assert np.array_equal(full.indptr, by_blocks.indptr)
    assert np.array_equal(full.indices, by_blocks.indices)
    assert np.allclose(full.data, by_blocks.data)