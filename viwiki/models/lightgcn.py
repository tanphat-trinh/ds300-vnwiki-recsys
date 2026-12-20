"""LightGCN on the bipartite graph of training interactions."""

from functools import partial
from typing import Self

import numpy as np
import torch
from scipy.sparse import bmat, csr_matrix

from ..api import Config, TrainData
from ..shared import bpr


def _normalized_graph(train: csr_matrix) -> torch.Tensor:
    """Build D^(-1/2) A D^(-1/2) with editors first, then articles."""
    adjacency = bmat([[None, train], [train.T, None]], format="coo", dtype=np.float32)
    adjacency.eliminate_zeros()
    # R is binary. Only edge endpoints are indexed, so isolated nodes stay empty.
    degree = np.bincount(adjacency.row, minlength=adjacency.shape[0])
    adjacency.data[:] = 1.0 / np.sqrt(degree[adjacency.row] * degree[adjacency.col])
    graph = adjacency.tocsr()
    return torch.sparse_csr_tensor(
        torch.as_tensor(graph.indptr, dtype=torch.int64),
        torch.as_tensor(graph.indices, dtype=torch.int64),
        torch.from_numpy(graph.data),
        size=graph.shape,
        check_invariants=True,
    )


def _propagate(graph: torch.Tensor, layers: int, ego: torch.Tensor) -> torch.Tensor:
    """Average layers 0..L without stacking them or modifying the trainable tensor."""
    current = total = ego
    for _ in range(layers):
        current = torch.sparse.mm(graph, current)
        total = total + current
    return total / (layers + 1)


class LightGCN:
    emb: np.ndarray  # Final Z saved in weights.npy

    def fit(self, data: TrainData, config: Config) -> Self:
        params = config.copy()
        layers = params.pop("layers")
        if type(layers) is not int or layers < 1:
            raise ValueError("layers must be a positive integer")
        propagate = partial(_propagate, _normalized_graph(data.train), layers)
        self.emb = bpr.train_bpr(data.train, data.known, propagate, **params)
        self._n_users = data.train.shape[0]
        return self

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        return self.emb[user_indices] @ self.emb[self._n_users :].T
