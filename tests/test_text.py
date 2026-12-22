from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from viwiki.api import Article, TrainData
from viwiki.shared.text import tfidf


def sample(history):
    # "chung" occurs in 4/7 documents, "đỏ" in 3/7 and "sen" in 2/7.
    candidates = tuple(
        Article(i, 100 + i, 10, title, lead)
        for i, (title, lead) in enumerate([
            ("Sen", "đỏ hiếm chung"), ("SEN", "đỏ riêng chung"),
            ("", "đỏ khác chung"), ("", "chung"), ("", ""), ("", "lá"), ("", "hoa"),
        ])
    )
    users = np.arange(len(history))
    train = csr_matrix((np.ones(len(users), np.float32), (users, users * 0)), shape=(len(users), 7))
    revisions = tuple(Article(0, i, 1, "", lead) for i, lead in enumerate(history))
    return TrainData(users, np.arange(7), train, train, train, revisions, candidates)


def test_tfidf_by_hand_and_frozen_vocabulary():
    data = sample(["đỏ", "sen", "hiếm", ""])
    x, y = tfidf(data)
    for matrix in (x, y):
        assert isinstance(matrix, csr_matrix)
        assert matrix.dtype == np.float32
        assert matrix.has_sorted_indices
    # Lexicographic order: sen, sen sen, sen đỏ, đỏ.
    rare, red = 1 + np.log(8 / 3), 1 + np.log(8 / 4)
    row = np.array([(1 + np.log(2)) * rare, rare, rare, red])
    expected = np.zeros((7, 4))
    expected[:2] = row / np.linalg.norm(row)
    expected[2, 3] = 1
    np.testing.assert_allclose(x.toarray(), expected, rtol=1e-6)
    np.testing.assert_array_equal(y.toarray(), [
        [0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0],
    ])
    extra_x, extra_y = tfidf(sample(["đỏ", "sen", "hiếm", "", "hiếm", "sen đỏ"]))
    np.testing.assert_array_equal(extra_x.toarray(), x.toarray())
    np.testing.assert_array_equal(extra_y[:4].toarray(), y.toarray())
    mixed = np.array([rare, 0, rare, red])
    np.testing.assert_allclose(extra_y.toarray()[-1], mixed / np.linalg.norm(mixed), rtol=1e-6)


def test_no_history_and_empty_vocabulary():
    data = sample([])
    x, y = tfidf(data)
    assert y.shape == (0, x.shape[1])
    with pytest.raises(ValueError, match="empty vocabulary"):
        tfidf(replace(data, candidates=tuple(a._replace(title="", lead="") for a in data.candidates)))


def test_edge_order_across_history_blocks():
    data = sample(["sen"] * 8192 + ["đỏ"])
    _, y = tfidf(data)
    assert y.shape == (8193, 4)
    np.testing.assert_array_equal(y[-2:].toarray(), [[1, 0, 0, 0], [0, 0, 0, 1]])


def test_df_cutoff_includes_exactly_45_percent():
    # Keep "sen" (9/20), drop "đỏ" (10/20) and the singleton "lá".
    leads = ["sen"] * 9 + ["đỏ"] * 10 + ["lá"]
    candidates = tuple(Article(i, 100 + i, 10, "", lead) for i, lead in enumerate(leads))
    train = csr_matrix(([1.0], ([0], [0])), shape=(1, 20), dtype=np.float32)
    data = TrainData(np.arange(1), np.arange(20), train, train, train,
                     (Article(0, 1, 1, "", "đỏ lá"),), candidates)
    x, y = tfidf(data)
    assert x.shape == (20, 1)
    np.testing.assert_array_equal(x.toarray().ravel(), np.arange(20) < 9)
    assert y.shape == (1, 1) and y.nnz == 0


def test_historical_title_uses_the_same_tokenization_and_tf_as_candidate():
    data = sample(["", ""])
    # A repeated title crosses the title/lead boundary. Unaccented text is distinct.
    history = (
        data.historical[0]._replace(title="SEN", lead="ĐỎ"),
        data.historical[1]._replace(lead="do"),
    )
    x, y = tfidf(replace(data, historical=history))
    np.testing.assert_allclose(y[0].toarray(), x[0].toarray(), rtol=1e-6)
    assert y[1].nnz == 0


def test_no_terms_survive_document_frequency_filter():
    data = sample(["sen"])
    common = tuple(a._replace(title="", lead="sen") for a in data.candidates)
    with pytest.raises(ValueError, match="no terms remain"):
        tfidf(replace(data, candidates=common))
