import numpy as np
import pytest

from viwiki.evaluation import ranking_metrics


def test_protocol_hand_calculated_multi_positive():
    metrics = ranking_metrics([1, 0, 1], n_relevant=2, topks=(2, 3))
    idcg = 1 + 1 / np.log2(3)
    assert metrics["recall2"] == 0.5
    assert metrics["ndcg2"] == pytest.approx(1 / idcg, abs=1e-12)
    assert metrics["recall3"] == 1
    assert metrics["ndcg3"] == pytest.approx(1.5 / idcg, abs=1e-12)
    assert metrics["ndcg2"] == pytest.approx(0.6131471927654584)
    assert metrics["ndcg3"] == pytest.approx(0.9197207891481876)


def test_recall_denominator_is_all_ground_truth():
    assert ranking_metrics([1, 1], 4, (2,))["recall2"] == 0.5
    assert ranking_metrics([0, 0], 4, (2,))["ndcg2"] == 0


def test_short_candidate_list_retains_ground_truth_denominator():
    metrics = ranking_metrics([1], 1, (10, 20))
    assert metrics == {"recall10": 1, "ndcg10": 1, "recall20": 1, "ndcg20": 1}


@pytest.mark.parametrize("relevance,n_relevant", [([1], 0), ([2], 2), ([1, 1], 1)])
def test_invalid_metric_inputs_fail(relevance, n_relevant):
    with pytest.raises(ValueError):
        ranking_metrics(relevance, n_relevant)


def test_missing_ranks_do_not_reduce_ideal_dcg():
    result = ranking_metrics([1], n_relevant=3, topks=(4,))
    assert result["recall4"] == pytest.approx(1 / 3)
    assert result["ndcg4"] == pytest.approx(1 / (1 + 1 / np.log2(3) + 0.5))


@pytest.mark.parametrize("topks", [(), (0,), (1.5,), (True,), (10, 10)])
def test_invalid_cutoffs_fail(topks):
    with pytest.raises(ValueError, match="topks"):
        ranking_metrics([1], 1, topks)
