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
    diag_inv = sp.diags(inv_norms, format="csr", dtype=np.float32)
    return (diag_inv @ csr).tocsr()


class ItemKNN:
    def __init__(self) -> None:
        self.n: int = 0
        self.days: float = 0.0
        self.H: sp.csr_matrix | None = None
        self.S: sp.csr_matrix | None = None
        self.n_items: int = 0

    def fit(self, data: TrainData, config: Config) -> Self:
        self.n = int(config["n"])
        self.days = float(config.get("days", 0.0))
        _, n_items = data.train.shape
        self.n_items = n_items

        self.H = history_weights(data, self.days)
        V = _l2_normalize_rows(data.train.T.tocsr())
        self.S = neighbors(V, V, np.arange(n_items, dtype=np.int64), n=self.n)
        return self

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        if self.H is None or self.S is None:
            raise RuntimeError("ItemKNN must be fitted before calling score().")
        idx = np.asarray(user_indices, dtype=np.int64)
        scores = (self.H[idx] @ self.S).toarray().astype(np.float32, copy=False)
        if not np.all(np.isfinite(scores)):
            raise FloatingPointError("Non-finite values produced in ItemKNN.score().")
        return scores