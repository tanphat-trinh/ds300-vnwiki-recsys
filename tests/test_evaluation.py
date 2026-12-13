import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from viwiki.evaluation import evaluate, rank_scores, recommend


class FixedScores:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=float)

    def score(self, users):
        return self.scores[users]


def matrix(rows, n_items):
    rr, cc = zip(*[(u, i) for u, items in enumerate(rows) for i in items])
    return sparse.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(rows), n_items))


def fixture():
    scores = np.array([[9, 1, 8, 7, 2, 3], [0, 6, 2, 4, 8, 7], [5, 3, 9, 8, 2, 1]])
    known = matrix([[0], [4], [2]], 6)
    truth = matrix([[2, 4], [1, 3], [0, 5]], 6)
    return FixedScores(scores), known, truth


def independent_reference(scores, known, truth, ks):
    rows = []
    for user, all_scores in enumerate(scores):
        seen = set(known[user].indices)
        actual = set(truth[user].indices)
        ranking = sorted(
            (i for i in range(len(all_scores)) if i not in seen), key=lambda i: -all_scores[i]
        )
        metrics = {}
        for k in ks:
            hits = [int(i in actual) for i in ranking[:k]]
            dcg = sum(hit / np.log2(rank + 2) for rank, hit in enumerate(hits))
            ideal = sum(1 / np.log2(rank + 2) for rank in range(min(k, len(actual))))
            metrics[f"recall{k}"] = sum(hits) / len(actual)
            metrics[f"ndcg{k}"] = dcg / ideal
        rows.append(metrics)
    return pd.DataFrame(rows).mean().to_dict()


def test_full_catalog_matches_independent_multi_positive_evaluator():
    model, known, truth = fixture()
    result = evaluate(model, np.arange(3), truth, known, topks=(2, 3, 10))
    reference = independent_reference(model.scores, known, truth, (2, 3, 10))
    for key, value in reference.items():
        assert result["metrics"][key] == pytest.approx(value, abs=1e-12)
    assert result["metrics"]["n_items_catalog"] == 6


def test_ties_use_original_numeric_ids_and_known_items_never_return():
    original_ids = np.array([90, 0, 17, 3, 100, 20])
    ranking = rank_scores(np.ones(6), [1], original_ids, 20)
    assert ranking.tolist() == [3, 2, 5, 0, 4]
    assert len(ranking) == len(set(ranking))
    assert 1 not in ranking


def test_future_positive_is_a_candidate_and_internal_zero_is_real_item():
    model = FixedScores([[5, 4, 3, 2]])
    known = matrix([[1]], 4)
    truth = matrix([[0, 2]], 4)
    result = evaluate(
        model, np.array([0]), truth, known, (2, 3), item_ids=np.array([0, 10, 20, 30])
    )
    assert result["topk"].item_idx.tolist() == [0, 2, 3]
    assert result["metrics"]["recall2"] == 1


def test_uneven_batches_do_not_reweight_users_or_change_topk():
    model, known, truth = fixture()
    a = evaluate(model, np.arange(3), truth, known, (2, 3), batch_size=1)
    for batch_size in (2, 3, 100):
        b = evaluate(model, np.arange(3), truth, known, (2, 3), batch_size=batch_size)
        assert a["metrics"] == b["metrics"]
        pd.testing.assert_frame_equal(a["per_user"], b["per_user"])
        pd.testing.assert_frame_equal(a["topk"], b["topk"])


def test_empty_ground_truth_users_excluded_from_macro():
    model, known, truth = fixture()
    truth = sparse.vstack([truth[0], sparse.csr_matrix((1, 6)), truth[2]], format="csr")
    result = evaluate(model, np.arange(3), truth, known)
    assert result["metrics"]["n_users"] == 2
    assert result["per_user"].user_idx.tolist() == [0, 2]


def test_recommend_uses_exact_same_ranking_scores():
    model, known, truth = fixture()
    evaluated = evaluate(model, np.arange(3), truth, known, (2, 3))
    recommended = recommend(model, np.arange(3), known, k=3)
    pd.testing.assert_frame_equal(evaluated["topk"], recommended)


def test_invalid_predictions_or_phase_masks_fail():
    model, known, truth = fixture()
    model.scores[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        evaluate(model, np.arange(3), truth, known)
    model.scores[0, 0] = 9
    with pytest.raises(ValueError, match="overlaps"):
        evaluate(model, np.arange(3), known, known)
    with pytest.raises(ValueError, match="exactly once"):
        evaluate(model, np.array([0, 0]), truth, known)


def test_ranking_respects_editor_order_and_only_scores_eligible_editors():
    model, known, truth = fixture()
    truth = sparse.vstack([truth[0], sparse.csr_matrix((1, 6)), truth[2]], format="csr")
    calls = []

    def score(users):
        calls.append(users.tolist())
        return model.scores[users]

    model.score = score
    result = evaluate(model, [2, 1, 0], truth, known, topks=(2,), batch_size=1)
    assert calls == [[2], [0]]
    assert result["per_user"].user_idx.tolist() == [2, 0]
    assert result["topk"].user_idx.tolist() == [2, 2, 0, 0]


def test_demo_and_evaluation_use_phase_mask_and_original_page_ids():
    model = FixedScores([[2, 2, 9, 10]])
    page_ids = [30, 15, 12, 6]
    train, val, test = matrix([[3]], 4), matrix([[2]], 4), matrix([[0]], 4)
    val_result = evaluate(model, [0], val, train, (1, 2), item_ids=page_ids)
    assert val_result["topk"].item_idx.tolist() == [2, 1]
    final = evaluate(model, [0], test, train + val, (1, 2), item_ids=page_ids)
    assert final["topk"].item_idx.tolist() == [1, 0]
    assert final["metrics"]["recall1"] == 0
    assert final["metrics"]["recall2"] == 1
    demo = recommend(model, [0], train + val, item_ids=page_ids, k=2)
    pd.testing.assert_frame_equal(demo, final["topk"])


def test_invalid_shapes_ids_and_empty_population_fail():
    model, known, truth = fixture()
    with pytest.raises(ValueError, match="eligible"):
        evaluate(model, [0], sparse.csr_matrix(known.shape), known)
    with pytest.raises(ValueError, match="same shape"):
        evaluate(model, [0], truth, known[:, :-1])
    with pytest.raises(ValueError, match="unique"):
        evaluate(model, [0], truth, known, item_ids=[1, 1, 3, 4, 5, 6])
    with pytest.raises(ValueError, match="score shape"):
        evaluate(FixedScores([[1, 2]]), [0], truth, known)
    model.scores = model.scores.astype(complex)
    with pytest.raises(ValueError, match="real numbers"):
        evaluate(model, [0], truth, known)
