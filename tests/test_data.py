import os

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from fashionrec.config import DataConfig
from fashionrec.data import (
    ImageArrayDataset,
    assign_splits,
    find_dataset_root,
    load_catalog,
    load_image,
    load_image_array,
    read_styles,
)

HEADER = "id,gender,masterCategory,subCategory,articleType,baseColour,season,year,usage,productDisplayName\n"


def test_read_styles_recovers_rows_with_commas(tmp_path):
    csv = tmp_path / "styles.csv"
    csv.write_text(
        HEADER
        + "1,Men,Apparel,Topwear,Tshirts,Blue,Summer,2012,Casual,Plain Tee\n"
        + "2,Men,Apparel,Topwear,Tshirts,Blue,Summer,2012,Casual,Tee, Blue, Slim Fit\n"
        + "3,Women,Apparel,Topwear,Tops,,Fall,,,\n"
    )
    df = read_styles(csv)
    assert list(df["id"]) == [1, 2, 3]
    assert df.loc[1, "productDisplayName"] == "Tee, Blue, Slim Fit"
    assert df.loc[2, "baseColour"] == "Unknown"
    assert df.loc[2, "usage"] == "Unknown"
    assert pd.isna(df.loc[2, "year"])


def test_naive_pandas_parsing_loses_rows(synthetic_root):
    """Documents why read_styles exists: v1's on_bad_lines='skip' silently drops rows."""
    naive = pd.read_csv(synthetic_root / "styles.csv", on_bad_lines="skip")
    assert len(read_styles(synthetic_root / "styles.csv")) == len(naive) + 1


def test_find_dataset_root_searches_nested_folders(synthetic_root, tmp_path):
    assert find_dataset_root(synthetic_root) == synthetic_root
    assert find_dataset_root(synthetic_root.parent) == synthetic_root
    with pytest.raises(FileNotFoundError):
        find_dataset_root(tmp_path / "does-not-exist")


def test_load_catalog_drops_missing_images(synthetic_root):
    df, stats = load_catalog(DataConfig(root=str(synthetic_root), min_items_per_class=5))
    assert stats.missing_images == 1
    assert stats.final_rows == len(df)
    assert all(os.path.exists(p) for p in df["image_path"])
    assert df["id"].is_unique and df["id"].is_monotonic_increasing


def test_load_catalog_filters_rare_classes_and_subsamples(synthetic_root):
    df, _ = load_catalog(DataConfig(root=str(synthetic_root), max_items=60, min_items_per_class=2))
    assert len(df) <= 60
    assert df["articleType"].value_counts().min() >= 2
    with pytest.raises(ValueError):
        load_catalog(DataConfig(root=str(synthetic_root), min_items_per_class=10_000))


def test_splits_are_disjoint_stratified_and_reproducible(synthetic_root):
    df, _ = load_catalog(DataConfig(root=str(synthetic_root), min_items_per_class=5))
    s1 = assign_splits(df, 0.2, 0.2, seed=1)
    s2 = assign_splits(df, 0.2, 0.2, seed=1)
    assert (s1 == s2).all()
    assert set(s1) == {"train", "val", "test"}
    # every class appears in the test split (stratification)
    assert set(df.loc[s1 == "test", "articleType"]) == set(df["articleType"])
    assert abs((s1 == "test").mean() - 0.2) < 0.05


def test_load_image_pads_to_square_without_distortion(tmp_path):
    # A tall red bar on white: after padding it must stay tall and centred.
    img = Image.new("RGB", (20, 80), (255, 0, 0))
    path = tmp_path / "bar.jpg"
    img.save(path)
    arr = load_image(path, 40)
    assert arr.shape == (40, 40, 3) and arr.dtype == np.uint8
    red = (arr[..., 0] > 200) & (arr[..., 1] < 80)
    cols = np.flatnonzero(red.any(axis=0))
    assert red[:, 20].all()  # full height
    assert 8 <= len(cols) <= 12  # width ~ 20/80 * 40 = 10 px, not stretched to 40
    assert (arr[:, 0] > 240).all()  # white padding


def test_image_cache_is_reused_and_aligned(synthetic_root, tmp_path):
    cfg = DataConfig(
        root=str(synthetic_root),
        image_size=16,
        cache_dir=str(tmp_path / "c"),
        min_items_per_class=5,
    )
    df, _ = load_catalog(cfg)
    first = load_image_array(df, cfg)
    assert first.shape == (len(df), 16, 16, 3)
    subset = df.iloc[::3]
    again = load_image_array(subset, cfg)  # served from the cache, re-ordered to match
    np.testing.assert_array_equal(np.asarray(again), np.asarray(first)[::3])

    ds = ImageArrayDataset(first)
    x = ds[0]
    assert x.shape == (3, 16, 16) and str(x.dtype) == "torch.uint8"
