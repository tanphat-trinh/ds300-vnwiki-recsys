"""S2 – shared source-to-target graph and recency for both KNNs."""

import numpy as np
from scipy.sparse import csr_matrix

from ..api import TrainData


def neighbors(
    source: csr_matrix, target: csr_matrix, source_items: np.ndarray, n: int, *, block_size: int
) -> csr_matrix:
    """Block cosine on normalized rows. Drop source_items per row before top-n."""
    raise NotImplementedError("S2: neighbors")


def history_weights(data: TrainData, days: int) -> csr_matrix:
    """Return a weighted copy of train. Zero days means uniform."""
    raise NotImplementedError("S2: history_weights")
