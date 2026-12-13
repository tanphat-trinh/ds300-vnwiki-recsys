"""S2 – shared source-to-target graph and recency for both KNNs."""

from scipy.sparse import csr_matrix

from ..api import TrainData


def neighbors(vectors: csr_matrix, n: int) -> csr_matrix:
    """Input rows are L2-normalized. Output is [I,I], no self, at most n per row."""
    raise NotImplementedError("S2: neighbors")


def history_weights(data: TrainData, days: int) -> csr_matrix:
    """Return a weighted copy of train. Zero days means uniform."""
    raise NotImplementedError("S2: history_weights")
