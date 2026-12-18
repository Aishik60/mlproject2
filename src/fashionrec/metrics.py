"""Offline ranking metrics for top-k retrieval.

All functions take a boolean *relevance matrix* ``rel`` of shape
(n_queries, k): ``rel[q, i]`` is True when the i-th recommendation for query
``q`` is relevant (here: same ``articleType`` as the query). ``n_relevant[q]``
is the number of relevant items that exist in the catalogue for that query
(excluding the query itself); it is needed by the recall-type metrics.

Definitions (per query, then averaged over queries):

* Precision@k = hits in top-k / k
* Recall@k    = hits in top-k / n_relevant
* HitRate@k   = 1 if at least one hit in top-k else 0
* AP@k        = (1 / min(n_relevant, k)) * sum_{i<=k} Precision@i * rel_i
                (rewards putting the hits *early* in the list)
* mAP@k       = mean of AP@k over queries
* NDCG@k      = DCG@k / ideal DCG@k with DCG = sum_i rel_i / log2(i + 1)
"""

from __future__ import annotations

import numpy as np


def relevance_matrix(
    neighbor_rows: np.ndarray, query_rows: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    labels = np.asarray(labels)
    return labels[neighbor_rows] == labels[np.asarray(query_rows)][:, None]


def _check(rel: np.ndarray, k: int) -> np.ndarray:
    rel = np.atleast_2d(np.asarray(rel, dtype=np.float64))
    if k < 1 or k > rel.shape[1]:
        raise ValueError(
            f"k={k} must be between 1 and the number of retrieved items ({rel.shape[1]})"
        )
    return rel[:, :k]


def precision_at_k(rel: np.ndarray, k: int) -> np.ndarray:
    return _check(rel, k).mean(axis=1)


def recall_at_k(rel: np.ndarray, n_relevant: np.ndarray, k: int) -> np.ndarray:
    hits = _check(rel, k).sum(axis=1)
    n_relevant = np.asarray(n_relevant, dtype=np.float64)
    return np.divide(hits, n_relevant, out=np.zeros_like(hits), where=n_relevant > 0)


def hit_rate_at_k(rel: np.ndarray, k: int) -> np.ndarray:
    return (_check(rel, k).sum(axis=1) > 0).astype(np.float64)


def average_precision_at_k(rel: np.ndarray, n_relevant: np.ndarray, k: int) -> np.ndarray:
    r = _check(rel, k)
    precision_at_i = np.cumsum(r, axis=1) / np.arange(1, k + 1)
    denom = np.minimum(np.asarray(n_relevant, dtype=np.float64), k)
    total = (precision_at_i * r).sum(axis=1)
    return np.divide(total, denom, out=np.zeros_like(total), where=denom > 0)


def ndcg_at_k(rel: np.ndarray, n_relevant: np.ndarray, k: int) -> np.ndarray:
    r = _check(rel, k)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (r * discounts).sum(axis=1)
    ideal_hits = np.minimum(np.asarray(n_relevant, dtype=np.int64), k)
    ideal_cum = np.concatenate([[0.0], np.cumsum(discounts)])
    idcg = ideal_cum[ideal_hits]
    return np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0)


def summarize(rel: np.ndarray, n_relevant: np.ndarray, k: int) -> dict[str, float]:
    """Mean of every metric over all queries."""
    return {
        f"precision@{k}": float(precision_at_k(rel, k).mean()),
        f"recall@{k}": float(recall_at_k(rel, n_relevant, k).mean()),
        f"hit_rate@{k}": float(hit_rate_at_k(rel, k).mean()),
        f"mAP@{k}": float(average_precision_at_k(rel, n_relevant, k).mean()),
        f"NDCG@{k}": float(ndcg_at_k(rel, n_relevant, k).mean()),
    }


def chance_precision(labels: np.ndarray, query_rows: np.ndarray) -> float:
    """Expected Precision@k of a recommender that picks items uniformly at random.

    For a query of class c this is (count(c) - 1) / (N - 1), independent of k.
    """
    labels = np.asarray(labels)
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    n = len(labels)
    per_query = (counts[inverse[np.asarray(query_rows)]] - 1) / (n - 1)
    return float(per_query.mean())
