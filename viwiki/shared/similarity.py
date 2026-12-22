"""S2 – shared source-to-target graph and recency for both KNNs."""

import numpy as np
from scipy.sparse import csr_matrix
from sparse_dot_topn import sp_matmul_topn

from ..api import TrainData

T0_TRAIN_END = 1_767_225_600
SECONDS_PER_DAY = 86_400.0


def _clean_row(
    cols: np.ndarray, vals: np.ndarray, exclude_col: int, n: int
) -> tuple[np.ndarray, np.ndarray]:
    mask = (cols != exclude_col) & (vals > 0.0)
    cols = cols[mask]
    vals = vals[mask]
    if cols.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    # Cosine giảm dần, hòa thì chỉ số cột tăng dần
    order = np.lexsort((cols, -vals))[:n]
    return cols[order].astype(np.int32, copy=False), vals[order].astype(np.float32, copy=False)


def neighbors(
    source: csr_matrix, target: csr_matrix, source_items: np.ndarray, n: int, *, block_size: int
) -> csr_matrix:
    """Block cosine on normalized rows. Drop source_items per row before top-n."""
    src = source.tocsr()
    tgt = target.tocsr()
    n_src, _ = src.shape
    n_tgt, _ = tgt.shape
    source_items = np.asarray(source_items)

    if src.shape[1] != tgt.shape[1]:
        raise ValueError("source and target must have the same feature dimension")
    if source_items.shape != (n_src,):
        raise ValueError(f"source_items shape {source_items.shape} != ({n_src},)")
    if n_src and (
        source_items.dtype.kind not in "iu" or source_items.min() < 0 or source_items.max() >= n_tgt
    ):
        raise ValueError("source_items must contain valid target column indices")
    if type(n) is not int or n <= 0:
        raise ValueError("n must be a positive integer")
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be a positive integer")

    right = tgt.T.tocsr()
    top_n = min(n + 1, n_tgt)

    out_indptr = np.zeros(n_src + 1, dtype=np.int64)
    out_indices_blocks: list[np.ndarray] = []
    out_data_blocks: list[np.ndarray] = []

    for start in range(0, n_src, block_size):
        end = min(start + block_size, n_src)
        block = src[start:end]

        if block.nnz == 0 or right.nnz == 0:
            out_indptr[start + 1 : end + 1] = out_indptr[start]
            continue

        prod = sp_matmul_topn(
            block,
            right,
            top_n=top_n,
            sort=True,
            n_threads=1,
        ).tocsr()

        cur = out_indptr[start]
        for local_r in range(end - start):
            global_a = start + local_r
            a_start, a_end = prod.indptr[local_r], prod.indptr[local_r + 1]
            cols, vals = _clean_row(
                prod.indices[a_start:a_end],
                prod.data[a_start:a_end],
                exclude_col=int(source_items[global_a]),
                n=n,
            )
            if cols.size:
                out_indices_blocks.append(cols)
                out_data_blocks.append(vals)
                cur += cols.size
            out_indptr[global_a + 1] = cur

    indices = (
        np.concatenate(out_indices_blocks) if out_indices_blocks else np.empty(0, dtype=np.int32)
    )
    data = np.concatenate(out_data_blocks) if out_data_blocks else np.empty(0, dtype=np.float32)
    return csr_matrix((data, indices, out_indptr), shape=(n_src, n_tgt))


def history_weights(data: TrainData, days: int) -> csr_matrix:
    """Return a weighted copy of train. Zero days means uniform."""
    if type(days) is not int or days < 0:
        raise ValueError("days must be a nonnegative integer")
    R = data.train.tocsr()
    H_data = np.array(R.data, dtype=np.float32, copy=True)

    if days > 0:
        T = data.last.tocsr()
        if not (np.array_equal(R.indptr, T.indptr) and np.array_equal(R.indices, T.indices)):
            raise ValueError("data.last must share CSR indptr and indices with data.train")
        delta_days = (T.data.astype(np.float64) - float(T0_TRAIN_END)) / (
            SECONDS_PER_DAY * float(days)
        )
        H_data = np.power(2.0, delta_days, dtype=np.float64).astype(np.float32)

    return csr_matrix((H_data, R.indices.copy(), R.indptr.copy()), shape=R.shape)
