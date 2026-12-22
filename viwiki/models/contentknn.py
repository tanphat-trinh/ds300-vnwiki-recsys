"""M2: aggregate historical-to-candidate neighbors using CSR edge weights."""

from typing import Self

import numpy as np
from scipy.sparse import csr_matrix

from ..api import Config, TrainData
from ..shared import similarity
from ..shared.text import tfidf


class ContentKNN:
    def fit(self, data: TrainData, config: Config) -> Self:
        x, y = tfidf(data)
        self._neighbors = similarity.neighbors(
            y, x, data.train.indices, config["n"], block_size=1024
        )
        h = similarity.history_weights(data, config["days"])
        # Column e selects the revision for this editor-item edge, not the item.
        self._editor_edges = csr_matrix(
            (h.data, np.arange(h.nnz, dtype=h.indices.dtype), h.indptr),
            shape=(h.shape[0], h.nnz),
        )
        return self

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        return (self._editor_edges[user_indices] @ self._neighbors).toarray()
