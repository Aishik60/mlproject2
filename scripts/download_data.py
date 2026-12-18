"""Download the Fashion Product Images dataset from Kaggle.

    pip install kagglehub
    python scripts/download_data.py               # small variant (~600 MB, 60x80 px)  <- default
    python scripts/download_data.py --variant full  # full variant (~25 GB, high-res)

``kagglehub`` stores the files in its own cache (~/.cache/kagglehub). This
script then links them to ``data/<variant folder>`` so the configs find them.
Public datasets may require a Kaggle account: if the download fails, create an
API token at https://www.kaggle.com/settings (Account > API) and either put
``kaggle.json`` in ``~/.kaggle/`` or set KAGGLE_USERNAME / KAGGLE_KEY.

On Kaggle itself you do not need this script - attach the dataset to the
notebook and point ``data.root`` at ``/kaggle/input/...``.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

VARIANTS = {
    "small": ("paramaggarwal/fashion-product-images-small", "fashion-product-images-small"),
    "full": ("paramaggarwal/fashion-product-images-dataset", "fashion-product-images-dataset"),
}


def find_root(path: Path) -> Path:
    """Folder that holds styles.csv next to an images/ folder."""
    if (path / "styles.csv").is_file():
        return path
    for csv in sorted(path.rglob("styles.csv"), key=lambda p: len(p.parts)):
        if (csv.parent / "images").is_dir():
            return csv.parent
    raise FileNotFoundError(f"styles.csv + images/ not found under {path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--variant", choices=VARIANTS, default="small")
    ap.add_argument("--dest", default="data", help="folder to link/copy the dataset into")
    ap.add_argument("--copy", action="store_true", help="copy files instead of symlinking")
    args = ap.parse_args()

    try:
        import kagglehub
    except ImportError as exc:
        raise SystemExit("kagglehub is not installed: pip install kagglehub") from exc

    handle, folder = VARIANTS[args.variant]
    print(f"Downloading {handle} ...")
    root = find_root(Path(kagglehub.dataset_download(handle)))
    target = Path(args.dest) / folder
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        print(f"{target} already exists - leaving it as is")
    elif args.copy:
        shutil.copytree(root, target)
    else:
        try:
            os.symlink(root.resolve(), target, target_is_directory=True)
        except OSError:  # e.g. Windows without symlink permission
            print("Could not create a symlink; copying instead (this takes a while)...")
            shutil.copytree(root, target)
    n_images = sum(1 for _ in (target / "images").glob("*.jpg"))
    print(f"Dataset ready at {target} ({n_images:,} images). Set data.root: {target}")


if __name__ == "__main__":
    main()
