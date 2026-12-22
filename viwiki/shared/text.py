"""S1 – fit once on candidates, transform historical documents with frozen IDF."""

import numpy as np
from scipy.sparse import csr_matrix, vstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from ..api import Article, TrainData


def _documents(articles: tuple[Article, ...]):
    for article in articles:
        yield f"{article.title} {article.title} {article.lead}"


def tfidf(data: TrainData) -> tuple[csr_matrix, csr_matrix]:
    """Return (candidate [I,D], historical [R.nnz,D]) in item and CSR edge order."""
    counts = CountVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.45, max_features=90_000, dtype=np.float32
    )
    weights = TfidfTransformer(sublinear_tf=True, use_idf=True, smooth_idf=True, norm="l2")
    # Count each candidate once, independent of how many editors revised it.
    x = csr_matrix(weights.fit_transform(counts.fit_transform(_documents(data.candidates))))
    blocks = []
    block_size = 8192
    for start in range(0, len(data.historical), block_size):
        history = counts.transform(_documents(data.historical[start : start + block_size]))
        blocks.append(weights.transform(history, copy=False))
    y = vstack(blocks, format="csr") if blocks else csr_matrix((0, x.shape[1]), dtype=np.float32)
    x.sort_indices()
    y.sort_indices()
    return x, y
