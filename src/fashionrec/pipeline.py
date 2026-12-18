"""End-to-end stages: prepare -> train -> embed -> evaluate -> figures.

Every stage reads its inputs from and writes its outputs to
``cfg.output_dir`` (default ``artifacts/``), so stages can be re-run
independently::

    artifacts/
      config.yaml                 resolved config of the last run
      catalog.csv                 cleaned catalogue with train/val/test split
      catalog_stats.json
      autoencoder.pt              best checkpoint
      training_history.json
      embeddings/<method>.npz     L2-normalised embeddings + product ids
      results.json / results.md   evaluation table
      figures/*.png
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .data import assign_splits, load_catalog, load_image_array
from .embeddings import (
    embed_images,
    fuse,
    load_embeddings,
    metadata_embeddings,
    postprocess,
    random_embeddings,
    save_embeddings,
)
from .index import SimilarityIndex
from .metrics import chance_precision, relevance_matrix, summarize
from .utils import get_logger, load_json, resolve_device, save_json, set_seed

log = get_logger()

BASE_METHODS = ("autoencoder", "pretrained", "metadata", "random")
HYBRID_METHODS = ("autoencoder+metadata", "pretrained+metadata")


# ----------------------------------------------------------------------- paths
def catalog_path(cfg: Config) -> Path:
    return cfg.out / "catalog.csv"


def embedding_path(cfg: Config, method: str) -> Path:
    return cfg.out / "embeddings" / f"{method}.npz"


def figures_dir(cfg: Config) -> Path:
    return cfg.out / "figures"


def load_prepared_catalog(cfg: Config) -> pd.DataFrame:
    path = catalog_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `fashionrec prepare` first")
    return pd.read_csv(path, keep_default_na=False)


# ---------------------------------------------------------------------- stages
def prepare(cfg: Config) -> pd.DataFrame:
    """Clean the catalogue, split it, and decode/cache the images."""
    set_seed(cfg.seed)
    label = cfg.retrieval.relevance_column
    df, stats = load_catalog(cfg.data, label_column=label, seed=cfg.seed)
    df["split"] = assign_splits(df, cfg.data.val_fraction, cfg.data.test_fraction, label, cfg.seed)
    cfg.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(catalog_path(cfg), index=False)
    save_json(
        {**stats.as_dict(), "split_sizes": df["split"].value_counts().to_dict()},
        cfg.out / "catalog_stats.json",
    )
    cfg.save(cfg.out / "config.yaml")
    load_image_array(df, cfg.data)  # builds the cache
    log.info("Split sizes: %s", df["split"].value_counts().to_dict())
    return df


def train(cfg: Config):
    """Train the autoencoder on the train split; validate on the val split."""
    from .train import train_autoencoder
    from .visualize import plot_reconstructions, plot_training_curves

    df = load_prepared_catalog(cfg)
    images = load_image_array(df, cfg.data)
    split = df["split"].to_numpy()
    train_imgs = np.asarray(images[split == "train"])
    val_imgs = np.asarray(images[split == "val"])
    model, history = train_autoencoder(cfg, train_imgs, val_imgs, cfg.out / "autoencoder.pt")
    save_json(history, cfg.out / "training_history.json")
    cfg.save(cfg.out / "config.yaml")

    figs = figures_dir(cfg)
    plot_training_curves(history, figs / "training_curves.png")
    sample = val_imgs if len(val_imgs) else train_imgs
    rng = np.random.default_rng(cfg.seed)
    pick = rng.choice(len(sample), size=min(8, len(sample)), replace=False)
    plot_reconstructions(
        model,
        sample[np.sort(pick)],
        device=next(model.parameters()).device,
        save_path=figs / "reconstructions.png",
    )
    return model, history


def embed(cfg: Config, methods: list[str]) -> dict[str, np.ndarray]:
    """Compute and save catalogue embeddings for each base method."""
    df = load_prepared_catalog(cfg)
    ids = df["id"].to_numpy()
    device = resolve_device(cfg.device)
    out: dict[str, np.ndarray] = {}
    for method in methods:
        if method == "autoencoder":
            from .train import load_autoencoder

            ckpt = cfg.out / "autoencoder.pt"
            if not ckpt.exists():
                raise FileNotFoundError(f"{ckpt} not found - run `fashionrec train` first")
            model = load_autoencoder(ckpt, device)
            images = load_image_array(df, cfg.data, size=model.image_size)
            raw = embed_images(model.encode, images, device, desc="autoencoder")
            emb = postprocess(raw, center=cfg.retrieval.center_embeddings)
        elif method == "pretrained":
            from .models import PretrainedEncoder

            pc = cfg.pretrained
            model = PretrainedEncoder(pc.arch, pc.image_size).to(device).eval()
            images = load_image_array(df, cfg.data, size=pc.source_size)
            raw = embed_images(model.embed, images, device, batch_size=pc.batch_size, desc=pc.arch)
            emb = postprocess(raw, center=cfg.retrieval.center_embeddings)
        elif method == "metadata":
            emb = metadata_embeddings(df, cfg.retrieval.metadata_columns)
        elif method == "random":
            emb = random_embeddings(len(df), dim=cfg.model.latent_dim, seed=cfg.seed)
        else:
            raise ValueError(f"Unknown embedding method {method!r}; choose from {BASE_METHODS}")
        save_embeddings(embedding_path(cfg, method), emb, ids)
        out[method] = emb
        log.info("Saved %s embeddings: %s", method, emb.shape)
    return out


def get_embeddings(cfg: Config, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a base method from disk, or build a hybrid ``<image>+metadata`` on the fly."""
    if "+" in method:
        image_method, other = method.split("+", 1)
        if other != "metadata":
            raise ValueError(f"Only <image>+metadata hybrids are supported, got {method!r}")
        img, ids = load_embeddings(embedding_path(cfg, image_method))
        meta, meta_ids = load_embeddings(embedding_path(cfg, "metadata"))
        if not np.array_equal(ids, meta_ids):
            raise ValueError("Embedding files are out of sync - re-run `fashionrec embed`")
        return fuse(img, meta, cfg.retrieval.hybrid_alpha), ids
    return load_embeddings(embedding_path(cfg, method))


def available_methods(cfg: Config) -> list[str]:
    have = [m for m in BASE_METHODS if embedding_path(cfg, m).exists()]
    hybrids = [h for h in HYBRID_METHODS if all(p in have for p in h.split("+"))]
    return have + hybrids


def evaluate(cfg: Config, methods: list[str] | None = None) -> dict:
    """Rank the whole catalogue for every test query and score each method."""
    from .visualize import plot_method_comparison

    df = load_prepared_catalog(cfg)
    rc = cfg.retrieval
    labels = df[rc.relevance_column].to_numpy()
    query_rows = np.flatnonzero(df["split"].to_numpy() == "test")
    if len(query_rows) == 0:
        query_rows = np.arange(len(df))
    if rc.max_queries and len(query_rows) > rc.max_queries:
        rng = np.random.default_rng(cfg.seed)
        query_rows = np.sort(rng.choice(query_rows, size=rc.max_queries, replace=False))
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    n_relevant = counts[inverse[query_rows]] - 1

    methods = methods or available_methods(cfg)
    results: dict[str, dict] = {}
    per_class: dict[str, dict[str, float]] = {}
    for method in methods:
        emb, ids = get_embeddings(cfg, method)
        if not np.array_equal(ids, df["id"].to_numpy()):
            raise ValueError(
                f"{method} embeddings do not match catalog.csv - re-run `fashionrec embed`"
            )
        index = SimilarityIndex(emb, ids)
        rows, _ = index.search(query_rows, rc.k)
        rel = relevance_matrix(rows, query_rows, labels)
        results[method] = summarize(rel, n_relevant, rc.k)
        prec = rel.mean(axis=1)
        per_class[method] = (
            pd.Series(prec)
            .groupby(labels[query_rows])
            .mean()
            .sort_values(ascending=False)
            .round(4)
            .to_dict()
        )
        log.info("%-22s %s", method, "  ".join(f"{k}={v:.3f}" for k, v in results[method].items()))

    chance = chance_precision(labels, query_rows)
    report = {
        "k": rc.k,
        "relevance": rc.relevance_column,
        "n_queries": int(len(query_rows)),
        "catalog_size": int(len(df)),
        "chance_precision": chance,
        "hybrid_alpha": rc.hybrid_alpha,
        "results": results,
        "per_class_precision": per_class,
    }
    save_json(report, cfg.out / "results.json")
    (cfg.out / "results.md").write_text(results_markdown(report))
    if results:
        plot_method_comparison(
            results, f"mAP@{rc.k}", save_path=figures_dir(cfg) / "method_comparison.png"
        )
    return report


def results_markdown(report: dict) -> str:
    k = report["k"]
    cols = [f"precision@{k}", f"mAP@{k}", f"NDCG@{k}", f"hit_rate@{k}", f"recall@{k}"]
    lines = [
        f"Catalogue: {report['catalog_size']:,} products | queries: {report['n_queries']:,} test products | "
        f"relevant = same `{report['relevance']}` | chance precision = {report['chance_precision']:.3f}",
        "",
        "| Method | " + " | ".join(cols) + " |",
        "|---|" + "---:|" * len(cols),
    ]
    ordered = sorted(report["results"].items(), key=lambda kv: -kv[1][f"mAP@{k}"])
    for name, r in ordered:
        lines.append(f"| {name} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + " |")
    return "\n".join(lines) + "\n"


def recommend(
    cfg: Config,
    product_id: int,
    method: str = "autoencoder",
    k: int = 5,
    save_path: str | Path | None = None,
) -> list[tuple[int, float]]:
    df = load_prepared_catalog(cfg)
    emb, ids = get_embeddings(cfg, method)
    recs = SimilarityIndex(emb, ids).recommend(product_id, k)
    if save_path is not None:
        from .visualize import plot_recommendations

        plot_recommendations(
            product_id,
            recs,
            df,
            cfg.retrieval.relevance_column,
            title=f"{method}: recommendations for product {product_id}",
            save_path=save_path,
        )
    return recs


def example_queries(df: pd.DataFrame, label_column: str, n: int = 5, seed: int = 42) -> list[int]:
    """One random test product from each of the ``n`` most common classes."""
    test = df[df["split"] == "test"] if (df["split"] == "test").any() else df
    rng = np.random.default_rng(seed)
    out = []
    for cls in test[label_column].value_counts().index[:n]:
        ids = test.loc[test[label_column] == cls, "id"].to_numpy()
        out.append(int(rng.choice(ids)))
    return out


def figures(cfg: Config, methods: list[str] | None = None, n_queries: int = 5) -> None:
    """README figures: recommendation grids per method + t-SNE + class distribution."""
    from .visualize import plot_class_distribution, plot_embedding_2d, plot_recommendation_grid

    df = load_prepared_catalog(cfg)
    label = cfg.retrieval.relevance_column
    figs = figures_dir(cfg)
    plot_class_distribution(df, label, save_path=figs / "class_distribution.png")
    queries = example_queries(df, label, n_queries, cfg.seed)
    for method in methods or available_methods(cfg):
        emb, ids = get_embeddings(cfg, method)
        index = SimilarityIndex(emb, ids)
        rows = [(q, index.recommend(q, 5)) for q in queries]
        plot_recommendation_grid(
            rows,
            df,
            label,
            title=f"{method}: top-5 recommendations",
            save_path=figs / f"recommendations_{method.replace('+', '_')}.png",
        )
        if method in ("autoencoder", "pretrained"):
            plot_embedding_2d(
                emb,
                df["masterCategory"].to_numpy(),
                seed=cfg.seed,
                title=f"t-SNE of {method} embeddings (coloured by masterCategory)",
                save_path=figs / f"tsne_{method}.png",
            )


def run_all(cfg: Config, with_pretrained: bool = True) -> dict:
    prepare(cfg)
    train(cfg)
    methods = ["autoencoder", "metadata", "random"]
    embed(cfg, methods)
    if with_pretrained:
        try:
            embed(cfg, ["pretrained"])
        except RuntimeError as exc:
            log.warning("Skipping the pretrained baseline: %s", exc)
    report = evaluate(cfg)
    figures(cfg)
    return report


def load_results(cfg: Config) -> dict:
    return load_json(cfg.out / "results.json")
