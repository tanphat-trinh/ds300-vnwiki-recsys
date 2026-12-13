"""S3 – separate sampling policies, both using only R."""

import numpy as np
from scipy.sparse import csr_matrix


def bpr_negatives(rng: np.random.Generator, users: np.ndarray, train: csr_matrix) -> np.ndarray:
    """One local item per positive, reusing the trainer RNG."""
    raise NotImplementedError("S3: bpr_negatives")


def svm_negatives(train: csr_matrix, user_idx: int, *, neg_ratio: int, seed: int) -> np.ndarray:
    """Sample distinct unseen items per editor, up to the available complement."""
    raise NotImplementedError("S3: svm_negatives")
