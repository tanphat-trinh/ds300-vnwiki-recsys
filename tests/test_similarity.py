from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

from viwiki.data import CUTOFF
from viwiki.shared.similarity import history_weights, neighbors


def _make_toy_data(days: float = 0.0):
    # U=2, I=3: u0 sửa (0, 1), u1 sửa (1, 2)
    R = sp.csr_matrix(np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]], dtype=np.float32))
    dt = int(days * 86_400)
    T = R.astype(np.int64)
    T.data = np.array(
        [CUTOFF - dt, CUTOFF, CUTOFF - dt, CUTOFF],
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


@pytest.mark.parametrize("n", [1, 2, 8])
@pytest.mark.parametrize("block_size", [1, 2, 10])
def test_neighbors_against_dense_cosine(n, block_size):
    # Distinct scores, repeated source article, empty block, and a nonempty last row.
    source = sp.csr_matrix([[1, 0], [0, 1], [0, 0], [0, 0], [0.6, 0.8]], dtype=np.float32)
    target = sp.csr_matrix([[0, 1], [0.8, 0.6], [1, 0], [0, 0]], dtype=np.float32)
    source_items = np.array([0, 0, 1, 2, 3])
    result = neighbors(source, target, source_items, n, block_size=block_size)
    cosine = source.toarray() @ target.toarray().T
    assert isinstance(result, sp.csr_matrix) and result.dtype == np.float32
    assert result.shape == (5, 4)
    for row, scores in enumerate(cosine):
        expected = [j for j in np.argsort(-scores) if j != source_items[row] and scores[j] > 0][:n]
        lo, hi = result.indptr[row : row + 2]
        np.testing.assert_array_equal(result.indices[lo:hi], expected)
        np.testing.assert_allclose(result.data[lo:hi], scores[expected], rtol=1e-6)


def test_ties_after_exclusion_and_absent_source():
    # All three equal vectors fit in the n+1 buffer. Row 1's source is not in that buffer.
    source = sp.csr_matrix([[1, 0], [1, 0]], dtype=np.float32)
    target = sp.csr_matrix([[1, 0], [0, 1], [1, 0], [1, 0]], dtype=np.float32)
    result = neighbors(source, target, np.array([0, 1]), n=2, block_size=1)
    np.testing.assert_array_equal(result.indptr, [0, 2, 4])
    np.testing.assert_array_equal(result.indices, [2, 3, 0, 2])
    np.testing.assert_array_equal(result.data, [1, 1, 1, 1])


def test_history_weights_copy_and_fractional_age():
    data = _make_toy_data()
    data.last.data[:] = CUTOFF - np.array([90, 180, 360, 720]) * 86400
    for matrix in (data.train, data.last):
        for buf in (matrix.data, matrix.indices, matrix.indptr):
            buf.flags.writeable = False
    for days, expected in [(0, [1] * 4), (180, [1 / np.sqrt(2), 0.5, 0.25, 1 / 16])]:
        h = history_weights(data, days)
        assert h.dtype == np.float32
        np.testing.assert_allclose(h.data, expected, rtol=1e-6)
        for name in ("indptr", "indices", "data"):
            assert not np.shares_memory(getattr(h, name), getattr(data.train, name))
    # Even if the weights underflow, edge offsets must still index historical texts.
    tiny = history_weights(data, 1)
    assert tiny.data[-1] == 0 and tiny.nnz == data.train.nnz
    np.testing.assert_array_equal(tiny.indices, data.train.indices)
    np.testing.assert_array_equal(tiny.indptr, data.train.indptr)
    np.testing.assert_array_equal(data.train.data, [1] * 4)


def test_invalid_history_alignment_and_horizon():
    data = _make_toy_data()
    data.last.indices[0] = 2
    with pytest.raises(ValueError, match="indices"):
        history_weights(data, 180)
    with pytest.raises(ValueError, match="days"):
        history_weights(data, -1)


def test_invalid_neighbor_inputs():
    v = sp.eye(2, dtype=np.float32, format="csr")
    for mapping in ([0], [-1, 0], [1, 2], [0, 1.5]):
        with pytest.raises(ValueError, match="source_items"):
            neighbors(v, v, np.array(mapping), 1, block_size=1)
    with pytest.raises(ValueError, match="feature"):
        neighbors(v, v[:, :1], np.arange(2), 1, block_size=1)
    with pytest.raises(ValueError, match="block_size"):
        neighbors(v, v, np.arange(2), 1, block_size=0)
    with pytest.raises(ValueError, match="positive"):
        neighbors(v, v, np.arange(2), 0, block_size=1)


def test_ties_beyond_top_n_buffer_are_stable_across_blocks():
    # The library selects a subset at the cutoff. Only that subset is sorted by ID.
    target = sp.csr_matrix(np.ones((6, 1), dtype=np.float32))
    sources = np.array([1, 3, 5])
    full = neighbors(target[:3], target, sources, 2, block_size=3)
    split = neighbors(target[:3], target, sources, 2, block_size=2)
    np.testing.assert_array_equal(full.indptr, [0, 2, 4, 6])
    np.testing.assert_array_equal(full.indices, split.indices)
    np.testing.assert_array_equal(full.data, np.ones(6))
    for row, excluded in enumerate(sources):
        cols = full[row].indices
        assert excluded not in cols and cols[0] < cols[1]
