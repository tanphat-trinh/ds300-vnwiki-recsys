"""S4 – shared optimizer. The caller supplies the symmetric map P."""

from collections.abc import Callable

import numpy as np
from scipy.sparse import csr_matrix

Propagate = Callable[[np.ndarray], np.ndarray]


def loss_grad(
    ego: np.ndarray, propagate: Propagate, u: np.ndarray, i: np.ndarray, j: np.ndarray, reg: float
) -> tuple[float, np.ndarray]:
    """i and j already include +U. Return batch loss and d(loss)/d(ego)."""
    raise NotImplementedError("S4: loss_grad")


def train_bpr(
    train: csr_matrix,
    known: csr_matrix,
    propagate: Propagate,
    *,
    dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    reg: float,
    seed: int,
) -> np.ndarray:
    """Use one RNG for initialization, shuffling and sampling. Return the final Z [U+I, dim]."""
    raise NotImplementedError("S4: train_bpr")
