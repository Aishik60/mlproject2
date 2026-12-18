"""Turning products into vectors.

Every recommender in this project is "embed the catalogue, then find nearest
neighbours". This module produces the embeddings for each method:

* ``autoencoder`` - latent vector of the trained convolutional autoencoder
* ``pretrained``  - pooled features of a frozen ImageNet CNN (ResNet-50)
* ``metadata``    - one-hot encoded product attributes (gender, colour, ...)
* ``random``      - random vectors; the chance-level floor for every metric
* ``<image>+metadata`` - weighted fusion of an image embedding and metadata

All embeddings are returned L2-normalised, so cosine similarity is a plain
dot product.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OneHotEncoder
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import ImageArrayDataset, to_float


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, eps)).astype(np.float32)


def postprocess(x: np.ndarray, center: bool = True) -> np.ndarray:
    """Optionally mean-centre, then L2-normalise.

    Centring removes the component that every product shares, so cosine
    similarity reflects how products *differ* rather than how much they all
    resemble the average product. (The v1 notebook did the opposite: it
    min-max scaled every dimension into [0, 1] *after* normalising, which
    pushed all vectors into the same corner of the space and made every
    similarity score land between 0.95 and 0.997.)
    """
    x = np.asarray(x, dtype=np.float32)
    if center:
        x = x - x.mean(axis=0, keepdims=True)
    return l2_normalize(x)


@torch.no_grad()
def embed_images(
    embed_fn: Callable[[torch.Tensor], torch.Tensor],
    images: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    desc: str = "embed",
) -> np.ndarray:
    """Run ``embed_fn`` over a uint8 NHWC image array in batches."""
    loader = DataLoader(ImageArrayDataset(images), batch_size=batch_size, shuffle=False)
    out = []
    for batch in tqdm(loader, desc=desc, leave=False):
        out.append(embed_fn(to_float(batch.to(device))).float().cpu().numpy())
    return np.concatenate(out, axis=0)


def metadata_embeddings(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """One-hot encode categorical attributes, then L2-normalise.

    With one-hot vectors, the cosine similarity of two products is simply the
    fraction of attributes they share. (v1 label-encoded categories as
    integers, which invents a fake ordering, e.g. "Blue" < "Green" < "Red".)
    """
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Metadata columns not in catalogue: {missing}")
    enc = _one_hot_encoder()
    one_hot = enc.fit_transform(df[columns].astype(str))
    return l2_normalize(np.asarray(one_hot, dtype=np.float32))


def _one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def random_embeddings(n: int, dim: int = 256, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.standard_normal((n, dim)).astype(np.float32))


def fuse(image_emb: np.ndarray, meta_emb: np.ndarray, alpha: float) -> np.ndarray:
    """Late fusion of two L2-normalised embeddings.

    Concatenating ``sqrt(alpha) * a`` and ``sqrt(1 - alpha) * b`` gives a unit
    vector whose cosine similarity is exactly
    ``alpha * cos(a1, a2) + (1 - alpha) * cos(b1, b2)``, so ``alpha`` is a
    directly interpretable weight on visual similarity.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    fused = np.concatenate([np.sqrt(alpha) * image_emb, np.sqrt(1.0 - alpha) * meta_emb], axis=1)
    return fused.astype(np.float32)


def save_embeddings(path: str | Path, embeddings: np.ndarray, ids: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, embeddings=embeddings.astype(np.float32), ids=np.asarray(ids))


def load_embeddings(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["embeddings"], data["ids"]
