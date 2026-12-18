"""Tiny synthetic stand-in for the Kaggle dataset (tests, CI, smoke runs).

Generates a folder with the same layout as the real dataset::

    <root>/styles.csv
    <root>/images/<id>.jpg

Each "article type" is a simple drawn shape (T-shirt, trousers, watch, shoe,
bag, sunglasses) in a random colour on a white background. It reproduces the
quirks of the real ``styles.csv`` (an unquoted comma inside a product name and
a product whose image is missing) so the data-cleaning code is exercised too.
It is NOT a benchmark - real results need the real dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

COLOURS = {
    "Black": (25, 25, 25),
    "White": (235, 235, 235),
    "Blue": (40, 90, 200),
    "Red": (200, 40, 40),
    "Green": (40, 150, 60),
    "Yellow": (230, 200, 40),
    "Grey": (128, 128, 128),
    "Brown": (120, 70, 30),
}
# articleType -> (masterCategory, subCategory, shape)
ARTICLES = {
    "Tshirts": ("Apparel", "Topwear", "shirt"),
    "Trousers": ("Apparel", "Bottomwear", "trousers"),
    "Watches": ("Accessories", "Watches", "watch"),
    "Casual Shoes": ("Footwear", "Shoes", "shoe"),
    "Handbags": ("Accessories", "Bags", "bag"),
    "Sunglasses": ("Accessories", "Eyewear", "glasses"),
}
HEADER = "id,gender,masterCategory,subCategory,articleType,baseColour,season,year,usage,productDisplayName"


def _draw(
    shape: str, colour: tuple[int, int, int], w: int, h: int, rng: np.random.Generator
) -> Image.Image:
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    s = rng.uniform(0.8, 1.05)
    cx, cy = w / 2 + rng.uniform(-3, 3), h / 2 + rng.uniform(-3, 3)

    def P(x, y):  # relative coords (-0.5..0.5) -> pixels
        return (cx + x * w * s, cy + y * h * s)

    if shape == "shirt":
        d.polygon(
            [
                P(-0.45, -0.3),
                P(-0.2, -0.4),
                P(0.2, -0.4),
                P(0.45, -0.3),
                P(0.35, -0.15),
                P(0.25, -0.2),
                P(0.25, 0.4),
                P(-0.25, 0.4),
                P(-0.25, -0.2),
                P(-0.35, -0.15),
            ],
            fill=colour,
        )
    elif shape == "trousers":
        d.rectangle([P(-0.25, -0.45), P(0.25, -0.3)], fill=colour)
        d.polygon([P(-0.25, -0.3), P(-0.02, -0.3), P(-0.05, 0.45), P(-0.25, 0.45)], fill=colour)
        d.polygon([P(0.02, -0.3), P(0.25, -0.3), P(0.25, 0.45), P(0.05, 0.45)], fill=colour)
    elif shape == "watch":
        d.rectangle([P(-0.1, -0.48), P(0.1, 0.48)], fill=(60, 60, 60))
        d.ellipse([P(-0.28, -0.2), P(0.28, 0.2)], fill=colour, outline=(40, 40, 40), width=2)
    elif shape == "shoe":
        d.polygon(
            [
                P(-0.45, 0.05),
                P(-0.1, 0.0),
                P(0.05, 0.15),
                P(0.45, 0.2),
                P(0.45, 0.32),
                P(-0.45, 0.32),
            ],
            fill=colour,
        )
        d.rectangle([P(-0.45, 0.32), P(0.45, 0.37)], fill=(240, 240, 240), outline=(90, 90, 90))
    elif shape == "bag":
        d.arc([P(-0.2, -0.35), P(0.2, -0.05)], 180, 360, fill=(60, 60, 60), width=3)
        d.rounded_rectangle([P(-0.38, -0.2), P(0.38, 0.3)], radius=4, fill=colour)
    elif shape == "glasses":
        d.ellipse([P(-0.42, -0.1), P(-0.05, 0.12)], fill=colour, outline=(20, 20, 20), width=2)
        d.ellipse([P(0.05, -0.1), P(0.42, 0.12)], fill=colour, outline=(20, 20, 20), width=2)
        d.line([P(-0.05, -0.02), P(0.05, -0.02)], fill=(20, 20, 20), width=2)
    else:
        raise ValueError(shape)
    return img


def make_synthetic_dataset(
    root: str | Path, n_per_class: int = 30, size: tuple[int, int] = (60, 80), seed: int = 0
) -> Path:
    """Write a synthetic dataset under ``root`` and return ``root``."""
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    colours = list(COLOURS)
    lines = [HEADER]
    pid = 10000
    for article, (master, sub, shape) in ARTICLES.items():
        for _ in range(n_per_class):
            pid += 1
            colour = colours[rng.integers(len(colours))]
            gender = rng.choice(["Men", "Women", "Unisex"])
            season = rng.choice(["Summer", "Winter", "Fall", "Spring"])
            usage = rng.choice(["Casual", "Formal", "Sports"])
            name = f"Synthetic {colour} {article}"
            lines.append(
                f"{pid},{gender},{master},{sub},{article},{colour},{season},2012,{usage},{name}"
            )
            _draw(shape, COLOURS[colour], *size, rng).save(
                root / "images" / f"{pid}.jpg", quality=92
            )

    # Quirk 1: unquoted comma inside productDisplayName (real styles.csv has ~20 of these).
    pid += 1
    lines.append(
        f"{pid},Men,Apparel,Topwear,Tshirts,Blue,Summer,2012,Casual,Synthetic Tee, Blue, Slim Fit"
    )
    _draw("shirt", COLOURS["Blue"], *size, rng).save(root / "images" / f"{pid}.jpg", quality=92)
    # Quirk 2: a product listed in the CSV whose image file does not exist.
    pid += 1
    lines.append(f"{pid},Women,Apparel,Topwear,Tshirts,Red,Summer,2012,Casual,Missing Image Tee")

    (root / "styles.csv").write_text("\n".join(lines) + "\n")
    return root


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Generate a small synthetic fashion dataset")
    ap.add_argument("root", nargs="?", default="data/synthetic")
    ap.add_argument("--per-class", type=int, default=60)
    a = ap.parse_args()
    print(f"Synthetic dataset written to {make_synthetic_dataset(a.root, a.per_class)}")
