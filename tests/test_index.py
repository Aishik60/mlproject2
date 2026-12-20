import numpy as np
import pandas as pd
import pytest

from fashionrec.embeddings import fuse, l2_normalize, metadata_embeddings, postprocess
from fashionrec.index import SimilarityIndex


def test_search_excludes_self_and_sorts_descending():
    emb = np.array([[1, 0], [0.9, 0.1], [0, 1], [-1, 0]], dtype=np.float32)
    index = SimilarityIndex(emb, np.array([10, 11, 12, 13]))
    rows, scores = index.search(np.array([0]), k=3)
    assert rows[0].tolist() == [1, 2, 3]
    assert np.all(np.diff(scores[0]) <= 0)
    assert index.recommend(10, 1)[0][0] == 11


def test_search_matches_brute_force_sort():
    rng = np.random.default_rng(0)
    emb = l2_normalize(rng.standard_normal((200, 8)))
    index = SimilarityIndex(emb, np.arange(200))
    rows, _ = index.search(np.arange(200), k=7, batch_size=33)
    sims = emb @ emb.T
    np.fill_diagonal(sims, -np.inf)
    expected = np.argsort(-sims, axis=1, kind="stable")[:, :7]
    np.testing.assert_array_equal(rows, expected)


def test_unknown_id_and_duplicate_ids():
    index = SimilarityIndex(np.eye(3, dtype=np.float32), np.array([1, 2, 3]))
    with pytest.raises(KeyError):
        index.recommend(99)
    with pytest.raises(ValueError):
        SimilarityIndex(np.eye(2, dtype=np.float32), np.array([1, 1]))


def test_save_load_roundtrip(tmp_path):
    index = SimilarityIndex(np.random.rand(5, 4).astype(np.float32), np.arange(5))
    index.save(tmp_path / "i.npz")
    again = SimilarityIndex.load(tmp_path / "i.npz")
    np.testing.assert_allclose(again.embeddings, index.embeddings, rtol=1e-6)


def test_fusion_cosine_is_weighted_sum():
    rng = np.random.default_rng(1)
    a, b = l2_normalize(rng.standard_normal((2, 6))), l2_normalize(rng.standard_normal((2, 4)))
    f = fuse(a, b, alpha=0.7)
    np.testing.assert_allclose(np.linalg.norm(f, axis=1), 1.0, rtol=1e-6)
    expected = 0.7 * a[0] @ a[1] + 0.3 * b[0] @ b[1]
    assert f[0] @ f[1] == pytest.approx(expected, abs=1e-6)


def test_metadata_cosine_is_fraction_of_shared_attributes():
    df = pd.DataFrame({"gender": ["Men", "Men", "Women"], "colour": ["Blue", "Red", "Red"]})
    m = metadata_embeddings(df, ["gender", "colour"])
    assert m[0] @ m[1] == pytest.approx(0.5)  # share gender only
    assert m[0] @ m[2] == pytest.approx(0.0)


def test_minmax_scaling_inflates_cosine_but_centering_does_not():
    """The v1 bug in one test: min-max scaling pushes every similarity towards 1."""
    rng = np.random.default_rng(0)
    x = l2_normalize(rng.standard_normal((500, 64)))
    mm = (x - x.min(0)) / (x.max(0) - x.min(0))
    mm = l2_normalize(mm)
    sims_mm = (mm @ mm.T)[np.triu_indices(500, 1)]
    c = postprocess(x, center=True)
    sims_c = (c @ c.T)[np.triu_indices(500, 1)]
    assert sims_mm.mean() > 0.7  # unrelated random vectors look "very similar"
    assert abs(sims_c.mean()) < 0.05  # centred: unrelated vectors ~ orthogonal
