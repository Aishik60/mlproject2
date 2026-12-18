"""End-to-end smoke test on the synthetic dataset (runs in a few seconds on CPU)."""

import json

import numpy as np
import pytest

from fashionrec import pipeline
from fashionrec.cli import main
from fashionrec.config import apply_overrides, load_config


def test_config_overrides_and_validation(tmp_path):
    cfg = load_config(
        "configs/default.yaml", ["train.epochs=3", "retrieval.metadata_columns=[gender]"]
    )
    assert cfg.train.epochs == 3 and cfg.retrieval.metadata_columns == ["gender"]
    with pytest.raises(ValueError):
        apply_overrides(cfg, ["train.not_a_key=1"])
    cfg.save(tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml").to_dict() == cfg.to_dict()


def test_full_pipeline(smoke_cfg):
    report = pipeline.run_all(smoke_cfg, with_pretrained=False)
    out = smoke_cfg.out
    for name in [
        "catalog.csv",
        "autoencoder.pt",
        "training_history.json",
        "results.json",
        "results.md",
        "figures/training_curves.png",
        "figures/reconstructions.png",
        "figures/method_comparison.png",
        "figures/recommendations_autoencoder.png",
    ]:
        assert (out / name).exists(), name

    res = report["results"]
    assert set(res) == {"autoencoder", "metadata", "random", "autoencoder+metadata"}
    k = smoke_cfg.retrieval.k
    for metrics in res.values():
        assert all(0.0 <= v <= 1.0 for v in metrics.values())
    # Shapes in the synthetic data are easy: the image model must clearly beat chance.
    assert res["autoencoder"][f"precision@{k}"] > report["chance_precision"] + 0.15

    # The model never saw the test products during training.
    df = pipeline.load_prepared_catalog(smoke_cfg)
    assert (df["split"] == "test").sum() == report["n_queries"]

    # recommend() returns k other products, best first.
    query = int(df.loc[df["split"] == "test", "id"].iloc[0])
    recs = pipeline.recommend(smoke_cfg, query, "autoencoder", k=4)
    assert len(recs) == 4 and query not in [r for r, _ in recs]
    assert [s for _, s in recs] == sorted([s for _, s in recs], reverse=True)


def test_cli_runs(smoke_cfg, tmp_path, capsys):
    cfg_path = tmp_path / "cfg.yaml"
    smoke_cfg.save(cfg_path)
    assert main(["prepare", "-c", str(cfg_path)]) == 0
    assert main(["train", "-c", str(cfg_path), "--set", "train.epochs=1"]) == 0
    assert main(["embed", "-c", str(cfg_path), "--methods", "autoencoder", "metadata"]) == 0
    assert main(["evaluate", "-c", str(cfg_path)]) == 0
    assert "| autoencoder |" in capsys.readouterr().out
    report = json.loads((smoke_cfg.out / "results.json").read_text())
    assert "autoencoder+metadata" in report["results"]

    df = pipeline.load_prepared_catalog(smoke_cfg)
    pid = int(df["id"].iloc[0])
    save = tmp_path / "rec.png"
    assert (
        main(["recommend", "-c", str(cfg_path), "--id", str(pid), "-k", "3", "--save", str(save)])
        == 0
    )
    assert save.exists()
    emb = np.load(smoke_cfg.out / "embeddings" / "autoencoder.npz")["embeddings"]
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, rtol=1e-5)


def test_default_yaml_matches_builtin_defaults():
    """The notebook relies on load_config(None) being identical to configs/default.yaml."""
    from fashionrec.config import Config

    assert load_config("configs/default.yaml").to_dict() == Config().to_dict()
