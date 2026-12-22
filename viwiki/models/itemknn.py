"""M1: article neighbors from shared editors."""

from typing import Self

import numpy as np
import scipy.sparse as sp

from ..api import Config, TrainData
from ..shared.similarity import history_weights, neighbors


def _l2_normalize_rows(mat: sp.csr_matrix) -> sp.csr_matrix:
    csr = mat.tocsr().astype(np.float32)
    sq_sums = np.asarray(csr.power(2).sum(axis=1)).ravel()
    norms = np.sqrt(sq_sums, dtype=np.float32)
    inv_norms = np.zeros_like(norms, dtype=np.float32)
    nz = norms > 0.0
    inv_norms[nz] = 1.0 / norms[nz]
    # Scale the copy in CSR order. A diagonal sparse product can reverse the indices.
    csr.data *= np.repeat(inv_norms, np.diff(csr.indptr))
    return csr


class ItemKNN:
    def __init__(self) -> None:
        self.H: sp.csr_matrix | None = None
        self.S: sp.csr_matrix | None = None

    def fit(self, data: TrainData, config: Config) -> Self:
        h = history_weights(data, config["days"])
        V = _l2_normalize_rows(data.train.T.tocsr())
        self.S = neighbors(V, V, np.arange(V.shape[0]), config["n"], block_size=1024)
        self.H = h
        return self

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        if self.H is None or self.S is None:
            raise RuntimeError("ItemKNN must be fitted before calling score().")
        idx = np.asarray(user_indices, dtype=np.int64)
        scores = (self.H[idx] @ self.S).toarray().astype(np.float32, copy=False)
        if not np.all(np.isfinite(scores)):
            raise FloatingPointError("Non-finite values produced in ItemKNN.score().")
        return scores
