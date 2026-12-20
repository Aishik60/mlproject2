"""Exact cosine-similarity nearest-neighbour search.

For a catalogue of ~44k products and a few hundred dimensions, brute force
(one matrix multiplication per batch of queries) is exact and takes
milliseconds, so no approximate index is needed. For millions of products,
swap this class for FAISS / ScaNN / an HNSW index; the interface stays the same.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .embeddings import l2_normalize


class SimilarityIndex:
    def __init__(self, embeddings: np.ndarray, ids: np.ndarray):
        if len(embeddings) != len(ids):
            raise ValueError("embeddings and ids must have the same length")
        self.embeddings = l2_normalize(np.asarray(embeddings, dtype=np.float32))
        self.ids = np.asarray(ids)
        self._row = {pid: i for i, pid in enumerate(self.ids.tolist())}
        if len(self._row) != len(self.ids):
            raise ValueError("product ids must be unique")

    def __len__(self) -> int:
        return len(self.ids)

    def __contains__(self, product_id) -> bool:
        return product_id in self._row

    def row_of(self, product_id) -> int:
        try:
            return self._row[product_id]
        except KeyError:
            raise KeyError(f"Product id {product_id} is not in the index") from None

    # ------------------------------------------------------------------ search
    def search(
        self,
        query_rows: np.ndarray,
        k: int,
        exclude_self: bool = True,
        batch_size: int = 1024,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Top-k neighbours for catalogue rows ``query_rows``.

        Returns ``(rows, scores)``, each of shape (n_queries, k), sorted by
        decreasing cosine similarity. The query itself is excluded when
        ``exclude_self`` is True.
        """
        query_rows = np.asarray(query_rows, dtype=np.int64)
        k = min(k, len(self) - int(exclude_self))
        all_rows = np.empty((len(query_rows), k), dtype=np.int64)
        all_scores = np.empty((len(query_rows), k), dtype=np.float32)
        for start in range(0, len(query_rows), batch_size):
            q = query_rows[start : start + batch_size]
            sims = self.embeddings[q] @ self.embeddings.T  # (b, N) cosine similarities
            if exclude_self:
                sims[np.arange(len(q)), q] = -np.inf
            rows, scores = _top_k(sims, k)
            all_rows[start : start + len(q)] = rows
            all_scores[start : start + len(q)] = scores
        return all_rows, all_scores

    def search_vectors(self, vectors: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Top-k neighbours for arbitrary query vectors (e.g. a new, unseen image)."""
        q = l2_normalize(np.atleast_2d(np.asarray(vectors, dtype=np.float32)))
        return _top_k(q @ self.embeddings.T, min(k, len(self)))

    def recommend(self, product_id, k: int = 5) -> list[tuple[int, float]]:
        """Most similar products to ``product_id`` as ``[(id, cosine_similarity), ...]``."""
        rows, scores = self.search(np.array([self.row_of(product_id)]), k)
        return [(self.ids[r].item(), float(s)) for r, s in zip(rows[0], scores[0])]

    # ---------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, embeddings=self.embeddings, ids=self.ids)

    @classmethod
    def load(cls, path: str | Path) -> SimilarityIndex:
        data = np.load(path)
        return cls(data["embeddings"], data["ids"])


def _top_k(sims: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise top-k of a similarity matrix, sorted descending.

    ``argpartition`` finds the k best in O(N) per row; only those k are sorted.
    Results are deterministic; within the selected k, equal scores are ordered
    by catalogue position.
    """
    if k <= 0:
        return np.empty((len(sims), 0), dtype=np.int64), np.empty((len(sims), 0), dtype=np.float32)
    part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(sims, part, axis=1)
    order = np.lexsort((part, -part_scores), axis=1)
    rows = np.take_along_axis(part, order, axis=1)
    return rows, np.take_along_axis(sims, rows, axis=1).astype(np.float32)
