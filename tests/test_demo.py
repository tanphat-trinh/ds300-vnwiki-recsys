"""D2 export checks on a small ranking, without loading the study."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from demo.build import check_rankings, load_photos, render


def ranking():
    return pd.DataFrame(
        {
            "user_idx": [1] * 20,
            "item_idx": np.arange(20),
            "rank": np.arange(1, 21),
            "score": np.zeros(20),
        }
    )


def test_keeps_column_zero_and_maps_ascending_page_ids():
    items = np.arange(20) * 2 + 42
    pages = check_rankings(ranking(), [1], csr_matrix((2, 20)), items)
    np.testing.assert_array_equal(pages, items[None, :])


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("user_idx", 0),
        ("rank", 2),
        ("item_idx", 1),
        ("item_idx", -1),
        ("item_idx", 20),
        ("score", float("nan")),
        ("score", -0.5),
    ],
)
def test_rejects_invalid_rankings(column, value):
    frame = ranking()
    frame.loc[0, column] = value
    with pytest.raises(ValueError):
        check_rankings(frame, [1], csr_matrix((2, 20)), np.arange(20))


def test_rejects_tie_break_and_mask_violations():
    mask = csr_matrix(([1], ([1], [0])), shape=(2, 20))
    with pytest.raises(ValueError, match="Previously edited"):
        check_rankings(ranking(), [1], mask, np.arange(20))
    with pytest.raises(ValueError, match="tie-break"):
        check_rankings(ranking(), [1], csr_matrix(mask.shape), np.arange(20)[::-1])


def test_offline_html_contains_data_without_executable_article_text():
    payload = {"articles": {"1": ["</script><script>bad()", "Tiếng Việt", 12]}}
    html = render(payload)
    assert "<script src=" not in html and 'href="style.css"' not in html
    assert "data:image/png;base64," in html
    assert "<script>bad()" not in html
    raw = html.split('id="payload">')[1].split("</script>")[0]
    assert json.loads(raw) == payload


def test_photo_credit_requires_https(tmp_path):
    info = {"1": {"credit": "Example", "source": "javascript:void(0)"}}
    (tmp_path / "credits.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="photo credit"):
        load_photos(tmp_path, {1: []})
