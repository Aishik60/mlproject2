"""Catalogue loading, cleaning, splitting and image caching.

The Kaggle *Fashion Product Images* dataset ships a ``styles.csv`` with one
row per product plus an ``images/<id>.jpg`` file per product. Two practical
problems with the raw data are handled here:

* ~20 rows of ``styles.csv`` contain unquoted commas inside
  ``productDisplayName``. ``pd.read_csv(on_bad_lines="skip")`` silently drops
  them; :func:`read_styles` recovers them instead.
* A handful of products have no image file. They are removed up-front rather
  than being replaced by a blank image (a blank image would otherwise be
  embedded and recommended like a real product).

Decoding JPEGs is the slowest part of every epoch, so images are decoded once,
padded to a square, resized and stored in a ``.npy`` cache that is memory
mapped on later runs.
"""

from __future__ import annotations

import csv
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from .config import DataConfig
from .utils import get_logger

STYLE_COLUMNS = [
    "id",
    "gender",
    "masterCategory",
    "subCategory",
    "articleType",
    "baseColour",
    "season",
    "year",
    "usage",
    "productDisplayName",
]
CATEGORICAL_COLUMNS = [
    "gender",
    "masterCategory",
    "subCategory",
    "articleType",
    "baseColour",
    "season",
    "usage",
]

log = get_logger()


# --------------------------------------------------------------------------- CSV
def read_styles(path: str | Path) -> pd.DataFrame:
    """Read ``styles.csv`` without losing rows that contain stray commas.

    The file is not consistently quoted: some product names contain commas, so
    those lines have more fields than the header. Every field after the 9th
    belongs to ``productDisplayName``, so the overflow is joined back together.
    """
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        n = len(header)
        rows = []
        for row in reader:
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) > n:  # unquoted commas in the last (free-text) column
                row = row[: n - 1] + [",".join(row[n - 1 :])]
            elif len(row) < n:
                row = row + [""] * (n - len(row))
            rows.append(row)

    df = pd.DataFrame(rows, columns=header)
    df = df.replace({"": np.nan})
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df = df.dropna(subset=["id"]).copy()
    df["id"] = df["id"].astype(np.int64)
    if "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str).str.strip()
    if "productDisplayName" in df.columns:
        df["productDisplayName"] = df["productDisplayName"].fillna("").astype(str).str.strip()
    return df.drop_duplicates(subset="id").reset_index(drop=True)


def find_dataset_root(root: str | Path, styles_file: str = "styles.csv") -> Path:
    """Return the folder holding ``styles.csv``.

    Kaggle downloads nest the files differently depending on the dataset
    variant (``fashion-dataset/`` for the full set, ``myntradataset/`` or the
    top level for the small one), so look for the file instead of hard-coding
    a path.
    """
    root = Path(root).expanduser()
    if (root / styles_file).is_file():
        return root
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset folder {root} does not exist. Download it with "
            "`python scripts/download_data.py` or set data.root in your config."
        )
    candidates = sorted(root.rglob(styles_file), key=lambda p: len(p.parts))
    with_images = [p for p in candidates if (p.parent / "images").is_dir()]
    found = (with_images or candidates or [None])[0]
    if found is None:
        raise FileNotFoundError(f"Could not find {styles_file} anywhere under {root}")
    return found.parent


# ----------------------------------------------------------------------- catalogue
@dataclass
class CatalogStats:
    rows_in_csv: int
    missing_images: int
    dropped_rare_class_rows: int
    final_rows: int
    n_classes: int

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def load_catalog(cfg: DataConfig, label_column: str = "articleType", seed: int = 42):
    """Load and clean the product catalogue.

    Returns ``(df, stats)`` where ``df`` has one row per usable product and an
    ``image_path`` column, sorted by product id.
    """
    root = find_dataset_root(cfg.root, cfg.styles_file)
    df = read_styles(root / cfg.styles_file)
    rows_in_csv = len(df)

    images_dir = root / cfg.images_dir
    df["image_path"] = [str(images_dir / f"{pid}.jpg") for pid in df["id"]]
    exists = df["image_path"].map(os.path.exists)
    missing = int((~exists).sum())
    df = df[exists]

    if cfg.max_items is not None and len(df) > cfg.max_items:
        df = _stratified_sample(df, cfg.max_items, label_column, seed)

    before = len(df)
    counts = df[label_column].value_counts()
    keep = counts[counts >= max(2, cfg.min_items_per_class)].index
    df = df[df[label_column].isin(keep)]
    dropped = before - len(df)

    df = df.sort_values("id").reset_index(drop=True)
    stats = CatalogStats(rows_in_csv, missing, dropped, len(df), df[label_column].nunique())
    log.info(
        "Catalogue: %d rows in CSV, %d without image, %d in rare classes -> %d products / %d classes",
        rows_in_csv,
        missing,
        dropped,
        len(df),
        stats.n_classes,
    )
    if len(df) == 0:
        raise ValueError("No products left after cleaning - check data.root and filters.")
    return df, stats


def _stratified_sample(df: pd.DataFrame, n: int, label_column: str, seed: int) -> pd.DataFrame:
    labels = df[label_column]
    counts = labels.value_counts()
    # Classes with a single item cannot be stratified; keep them out of the stratify key.
    strat = labels.where(labels.map(counts) >= 2, "__rare__")
    try:
        sample, _ = train_test_split(df, train_size=n, stratify=strat, random_state=seed)
    except ValueError:
        sample = df.sample(n=n, random_state=seed)
    return sample


def assign_splits(
    df: pd.DataFrame,
    val_fraction: float,
    test_fraction: float,
    label_column: str = "articleType",
    seed: int = 42,
) -> pd.Series:
    """Stratified train / val / test split. Returns a Series of split names."""
    idx = np.arange(len(df))
    labels = df[label_column].to_numpy()
    held_out = val_fraction + test_fraction
    split = np.array(["train"] * len(df), dtype=object)
    if held_out <= 0:
        return pd.Series(split, index=df.index, name="split")

    def _split(ix, size, strat):
        try:
            return train_test_split(ix, test_size=size, stratify=strat, random_state=seed)
        except ValueError:  # a class too small to stratify -> plain random split
            return train_test_split(ix, test_size=size, random_state=seed)

    train_idx, rest_idx = _split(idx, held_out, labels)
    if val_fraction > 0 and test_fraction > 0:
        val_idx, test_idx = _split(rest_idx, test_fraction / held_out, labels[rest_idx])
    elif test_fraction > 0:
        val_idx, test_idx = np.array([], dtype=int), rest_idx
    else:
        val_idx, test_idx = rest_idx, np.array([], dtype=int)
    split[val_idx] = "val"
    split[test_idx] = "test"
    return pd.Series(split, index=df.index, name="split")


# --------------------------------------------------------------------------- images
def load_image(path: str | Path, size: int, background: tuple[int, int, int] = (255, 255, 255)):
    """Load an image, pad it to a square and resize it to ``size x size``.

    Product photos are portrait (roughly 3:4). Squashing them straight into a
    square distorts shapes, so the image is centred on a white canvas first
    (the dataset's photos already have white backgrounds).
    Returns a ``uint8`` array of shape (size, size, 3).
    """
    with Image.open(path) as im:
        # For large JPEGs let the decoder downscale while decoding (much faster).
        im.draft("RGB", (size * 2, size * 2))
        im = im.convert("RGB")
        w, h = im.size
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), background)
        canvas.paste(im, ((side - w) // 2, (side - h) // 2))
        canvas = canvas.resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(canvas, dtype=np.uint8)


def _cache_paths(cfg: DataConfig, size: int) -> tuple[Path, Path]:
    key = hashlib.md5(str(Path(cfg.root).expanduser().resolve()).encode()).hexdigest()[:8]
    base = Path(cfg.cache_dir) / f"{key}_{size}px"
    return base.with_suffix(".images.npy"), base.with_suffix(".ids.npy")


def load_image_array(df: pd.DataFrame, cfg: DataConfig, size: int | None = None) -> np.ndarray:
    """Return a ``(len(df), size, size, 3)`` uint8 array aligned with ``df``.

    Images are decoded once and cached on disk; later calls memory-map the cache
    and only pick the rows needed, so re-running experiments is fast.
    """
    size = size or cfg.image_size
    img_path, ids_path = _cache_paths(cfg, size)
    wanted = df["id"].to_numpy()

    if img_path.exists() and ids_path.exists():
        cached_ids = np.load(ids_path)
        pos = {pid: i for i, pid in enumerate(cached_ids)}
        if all(pid in pos for pid in wanted):
            images = np.load(img_path, mmap_mode="r")
            rows = np.fromiter((pos[pid] for pid in wanted), dtype=np.int64, count=len(wanted))
            log.info("Loaded %d cached %dpx images from %s", len(rows), size, img_path)
            return images[rows] if not _is_identity(rows, len(cached_ids)) else images

    log.info("Decoding %d images at %dpx (one-off; cached afterwards)...", len(df), size)
    images = np.empty((len(df), size, size, 3), dtype=np.uint8)
    paths = df["image_path"].tolist()
    workers = max(1, int(cfg.num_workers))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, arr in enumerate(
            tqdm(
                pool.map(lambda p: load_image(p, size), paths, chunksize=64),
                total=len(paths),
                desc=f"decode {size}px",
                leave=False,
            )
        ):
            images[i] = arr
    img_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(img_path, images)
    np.save(ids_path, wanted)
    return images


def _is_identity(rows: np.ndarray, n: int) -> bool:
    return len(rows) == n and bool(np.all(rows == np.arange(n)))


class ImageArrayDataset(Dataset):
    """Wraps a uint8 NHWC image array (in RAM or memory-mapped).

    Returns uint8 CHW tensors; conversion to float and augmentation happen on
    the batch inside the training loop, which is much faster than per-item
    Python transforms.
    """

    def __init__(self, images: np.ndarray, rows: np.ndarray | None = None):
        self.images = images
        self.rows = np.arange(len(images)) if rows is None else np.asarray(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> torch.Tensor:
        arr = np.array(self.images[self.rows[i]], copy=True)
        return torch.from_numpy(arr).permute(2, 0, 1)


def to_float(batch: torch.Tensor) -> torch.Tensor:
    """uint8 [0, 255] -> float32 [0, 1]."""
    return batch.float().div_(255.0)
