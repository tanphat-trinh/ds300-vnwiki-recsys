"""Article neighbors for a synthetic profile. No editor data goes to the browser."""

from dataclasses import replace

import numpy as np

from viwiki.shared.similarity import neighbors
from viwiki.shared.text import tfidf


def links(matrix, ids):
    """Export sparse rows as alternating page IDs and float32-round-trippable weights."""
    rows = []
    for start, stop in zip(matrix.indptr[:-1], matrix.indptr[1:], strict=True):
        row = []
        for i, weight in zip(
            matrix.indices[start:stop], matrix.data[start:stop], strict=True
        ):
            row.extend((int(ids[i]), float(f"{weight:.9g}")))
        rows.append(row)
    return rows


def neighborhoods(train, item_graph, content_n, size=2500):
    # The input picker is bounded to keep the static page small. Targets use the full catalog.
    degree = np.asarray(train.train.sum(axis=0)).ravel()
    sources = np.argsort(-degree, kind="stable")[:size]
    candidates, _ = tfidf(replace(train, historical=()))
    content_graph = neighbors(
        candidates[sources], candidates, sources, content_n, block_size=1024
    )
    return {
        "seeds": train.items[sources].tolist(),
        "ContentKNN": links(content_graph, train.items),
        "ItemKNN": links(item_graph[sources], train.items),
    }
