"""S1 – one document representation for ContentKNN and SVM."""

from scipy.sparse import csr_matrix

from ..api import Article


def tfidf(docs: tuple[Article, ...]) -> csr_matrix:
    """Return sorted, L2-normalized float32 CSR in catalog order."""
    raise NotImplementedError("S1: tfidf")
