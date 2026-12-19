"""S1 – fit once on candidates, transform historical documents with frozen IDF."""

from scipy.sparse import csr_matrix

from ..api import TrainData


def tfidf(data: TrainData) -> tuple[csr_matrix, csr_matrix]:
    """Return (candidate [I,D], historical [R.nnz,D]) in item and CSR edge order."""
    raise NotImplementedError("S1: tfidf")
