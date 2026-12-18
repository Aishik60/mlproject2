import numpy as np
import pytest

from fashionrec.metrics import (
    average_precision_at_k,
    chance_precision,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    relevance_matrix,
    summarize,
)

# Two queries, k = 4.
REL = np.array(
    [
        [1, 0, 1, 0],  # hits at ranks 1 and 3
        [0, 0, 0, 0],  # no hits
    ],
    dtype=bool,
)
N_REL = np.array([5, 2])


def test_precision_recall_hit_rate():
    np.testing.assert_allclose(precision_at_k(REL, 4), [0.5, 0.0])
    np.testing.assert_allclose(precision_at_k(REL, 1), [1.0, 0.0])
    np.testing.assert_allclose(recall_at_k(REL, N_REL, 4), [2 / 5, 0.0])
    np.testing.assert_allclose(hit_rate_at_k(REL, 4), [1.0, 0.0])


def test_average_precision_by_hand():
    # AP@4 = (P@1 * 1 + P@3 * 1) / min(5, 4) = (1 + 2/3) / 4
    np.testing.assert_allclose(average_precision_at_k(REL, N_REL, 4), [(1 + 2 / 3) / 4, 0.0])
    # perfect ranking -> AP = 1
    perfect = np.ones((1, 3), dtype=bool)
    np.testing.assert_allclose(average_precision_at_k(perfect, [3], 3), [1.0])


def test_ap_rewards_early_hits():
    early = np.array([[1, 0, 0, 0]], dtype=bool)
    late = np.array([[0, 0, 0, 1]], dtype=bool)
    assert average_precision_at_k(early, [1], 4) > average_precision_at_k(late, [1], 4)
    assert precision_at_k(early, 4) == precision_at_k(late, 4)  # precision can't tell them apart


def test_ndcg_by_hand():
    dcg = 1 / np.log2(2) + 1 / np.log2(4)
    idcg = sum(1 / np.log2(i + 1) for i in range(1, 5))  # 4 relevant items fit in top-4
    np.testing.assert_allclose(ndcg_at_k(REL, N_REL, 4), [dcg / idcg, 0.0])
    np.testing.assert_allclose(ndcg_at_k(np.ones((1, 4), dtype=bool), [10], 4), [1.0])


def test_zero_relevant_items_score_zero_not_nan():
    rel = np.zeros((1, 3), dtype=bool)
    out = summarize(rel, np.array([0]), 3)
    assert all(np.isfinite(v) for v in out.values())


def test_relevance_matrix_and_chance():
    labels = np.array(["a", "a", "b", "b", "b"])
    rel = relevance_matrix(np.array([[1, 2], [4, 3]]), np.array([0, 2]), labels)
    assert rel.tolist() == [[True, False], [True, True]]
    # class a: 1 other of 4; class b: 2 others of 4
    assert chance_precision(labels, np.array([0, 2])) == pytest.approx((1 / 4 + 2 / 4) / 2)


def test_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k(REL, 5)
