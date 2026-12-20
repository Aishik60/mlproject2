"""Figures for analysis and the README.

All plots share one light theme (white surface, recessive grey axes, thin
marks) and a fixed categorical colour order, so figures look consistent.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe; notebooks still display returned figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MaxNLocator
from PIL import Image

# Validated categorical order (blue, orange, aqua, ...); never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#c2c2c2"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GOOD, BAD = "#0aac23", "#dc3c3d"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.size": 10,
            "text.color": INK,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )


def _save(fig: plt.Figure, path: str | Path | None) -> plt.Figure:
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def _open(path: str) -> Image.Image | None:
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ recommendations
def plot_recommendations(
    query_id: int,
    recommendations: Sequence[tuple[int, float]],
    catalog: pd.DataFrame,
    label_column: str = "articleType",
    title: str | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Query image followed by its recommendations.

    Each recommendation is framed green (same ``label_column`` as the query) or
    red (different), with a check / cross in its caption so the result does
    not depend on colour alone.
    """
    _style()
    info = catalog.set_index("id")
    q = info.loc[query_id]
    n = len(recommendations) + 1
    fig, axes = plt.subplots(1, n, figsize=(2.3 * n, 3.4), squeeze=False)
    axes = axes[0]

    def _panel(ax, pid, caption, edge=None, bold=False):
        img = _open(info.loc[pid, "image_path"])
        ax.imshow(img if img is not None else np.full((80, 60, 3), 255, np.uint8))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(edge is not None)
            if edge is not None:
                ax.spines[side].set_color(edge)
                ax.spines[side].set_linewidth(3)
        ax.set_title(caption, fontsize=9, loc="center", fontweight="bold" if bold else "normal")

    _panel(axes[0], query_id, f"QUERY\n{q[label_column]}\n{q['baseColour']}", bold=True)
    for ax, (pid, score) in zip(axes[1:], recommendations):
        r = info.loc[pid]
        match = r[label_column] == q[label_column]
        mark = "\u2713" if match else "\u2717"
        _panel(
            ax,
            pid,
            f"{mark} {r[label_column]}\n{r['baseColour']}\ncos {score:.2f}",
            edge=GOOD if match else BAD,
        )

    fig.suptitle(
        title or f"Recommendations for product {query_id}",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, save_path)


def plot_recommendation_grid(
    rows: Sequence[tuple[int, Sequence[tuple[int, float]]]],
    catalog: pd.DataFrame,
    label_column: str = "articleType",
    title: str | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Several queries (one per row) with their top recommendations."""
    _style()
    info = catalog.set_index("id")
    n_cols = 1 + max(len(r) for _, r in rows)
    fig, axes = plt.subplots(
        len(rows), n_cols, figsize=(1.75 * n_cols, 2.25 * len(rows)), squeeze=False
    )
    for i, (qid, recs) in enumerate(rows):
        q = info.loc[qid]
        cells = [(qid, None)] + list(recs)
        for j, ax in enumerate(axes[i]):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if j >= len(cells):
                continue
            pid, score = cells[j]
            img = _open(info.loc[pid, "image_path"])
            ax.imshow(img if img is not None else np.full((80, 60, 3), 255, np.uint8))
            if score is None:
                ax.set_title(
                    f"QUERY\n{q[label_column]}", fontsize=8, loc="center", fontweight="bold"
                )
            else:
                match = info.loc[pid, label_column] == q[label_column]
                for s in ax.spines.values():
                    s.set_visible(True)
                    s.set_color(GOOD if match else BAD)
                    s.set_linewidth(2.5)
                mark = "\u2713" if match else "\u2717"
                ax.set_title(
                    f"{mark} {info.loc[pid, label_column]}\ncos {score:.2f}",
                    fontsize=8,
                    loc="center",
                )
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, save_path)


# ------------------------------------------------------------------ training
def plot_training_curves(history: list[dict], save_path: str | Path | None = None) -> plt.Figure:
    _style()
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(h["epoch"], h["train_loss"], color=SERIES[0], marker="o", markersize=4, label="train")
    ax.plot(
        h["epoch"], h["val_loss"], color=SERIES[1], marker="o", markersize=4, label="validation"
    )
    # End-of-line value labels: nudge the higher one up and the lower one down so
    # they never collide when the two curves finish close together.
    upper = "train_loss" if h["train_loss"].iloc[-1] >= h["val_loss"].iloc[-1] else "val_loss"
    for col, name in (("train_loss", "train"), ("val_loss", "val")):
        ax.annotate(
            f"{name} {h[col].iloc[-1]:.4f}",
            (h["epoch"].iloc[-1], h[col].iloc[-1]),
            xytext=(6, 7 if col == upper else -7),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK_2,
        )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("epoch")
    ax.set_ylabel("reconstruction MSE")
    ax.set_title("Autoencoder training")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, save_path)


@torch.no_grad()
def plot_reconstructions(
    model,
    images: np.ndarray,
    device: torch.device | str = "cpu",
    n: int = 8,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Top row: inputs. Bottom row: autoencoder reconstructions."""
    _style()
    model.eval()
    x = (
        torch.from_numpy(np.ascontiguousarray(images[:n]))
        .permute(0, 3, 1, 2)
        .float()
        .div(255)
        .to(device)
    )
    recon, _ = model(x)
    recon = recon.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
    fig, axes = plt.subplots(2, n, figsize=(1.4 * n, 3.1), squeeze=False)
    for j in range(n):
        for i, img in enumerate((images[j], recon[j])):
            ax = axes[i, j]
            ax.imshow(img)
            ax.axis("off")
    axes[0, 0].set_title("input", fontsize=9, loc="left", fontweight="normal", color=INK_2)
    axes[1, 0].set_title("reconstruction", fontsize=9, loc="left", fontweight="normal", color=INK_2)
    fig.tight_layout()
    return _save(fig, save_path)


# ------------------------------------------------------------------ evaluation
def plot_method_comparison(
    results: dict[str, dict[str, float]],
    metric: str,
    chance: float | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Horizontal bars of one metric per method, best at the top, values labelled."""
    _style()
    items = sorted(results.items(), key=lambda kv: kv[1][metric])
    names = [k for k, _ in items]
    vals = [v[metric] for _, v in items]
    fig, ax = plt.subplots(figsize=(6.8, 0.55 * len(names) + 1.1))
    ax.barh(names, vals, color=SERIES[0], height=0.55)
    for y, v in enumerate(vals):
        ax.text(v + max(vals) * 0.01, y, f"{v:.3f}", va="center", fontsize=9, color=INK)
    if chance is not None:
        ax.axvline(chance, color=INK_2, linewidth=1, linestyle="--")
        ax.text(chance, len(names) - 0.4, " chance", color=INK_2, fontsize=8, va="bottom")
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_xlabel(metric)
    ax.set_title(f"Retrieval quality by method ({metric}, higher is better)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_class_distribution(
    catalog: pd.DataFrame,
    column: str = "articleType",
    top: int = 20,
    save_path: str | Path | None = None,
) -> plt.Figure:
    _style()
    counts = catalog[column].value_counts().head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.8, 0.28 * len(counts) + 1.0))
    ax.barh(counts.index, counts.values, color=SERIES[0], height=0.6)
    ax.set_xlabel("products")
    ax.set_title(f"Top {len(counts)} {column} values")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_embedding_2d(
    embeddings: np.ndarray,
    groups: Sequence[str],
    max_points: int = 3000,
    top_groups: int = 3,
    seed: int = 0,
    title: str = "t-SNE of product embeddings",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """2-D t-SNE projection coloured by group (top groups + grey "Other")."""
    from sklearn.manifold import TSNE

    _style()
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    idx = rng.choice(len(embeddings), size=min(max_points, len(embeddings)), replace=False)
    xy = TSNE(n_components=2, init="pca", perplexity=30, random_state=seed).fit_transform(
        embeddings[idx]
    )
    g = groups[idx]
    names = list(pd.Series(groups).value_counts().index[:top_groups])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    other = ~np.isin(g, names)
    if other.any():
        ax.scatter(xy[other, 0], xy[other, 1], s=9, color=OTHER, label="Other", linewidths=0)
    for name, color in zip(names, SERIES):
        m = g == name
        ax.scatter(xy[m, 0], xy[m, 1], s=9, color=color, label=name, linewidths=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(title)
    ax.legend(loc="best", markerscale=2)
    fig.tight_layout()
    return _save(fig, save_path)
