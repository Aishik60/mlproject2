"""Copy the latest results table and figures into README.md.

After a full run (``fashionrec run`` or the walkthrough notebook):

    python scripts/update_readme_results.py --artifacts artifacts
    python scripts/update_readme_results.py --artifacts results_bundle.zip   # from Kaggle

It copies the key figures into ``assets/`` and rewrites the block between
``<!-- RESULTS:START -->`` and ``<!-- RESULTS:END -->`` in README.md.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

FIGURES = [
    ("method_comparison.png", "Retrieval quality by method"),
    ("recommendations_autoencoder.png", "Autoencoder recommendations"),
    ("recommendations_pretrained.png", "ResNet-50 recommendations"),
    ("reconstructions.png", "Autoencoder reconstructions"),
    ("training_curves.png", "Training curves"),
    ("tsne_autoencoder.png", "t-SNE of autoencoder embeddings"),
]


def build_block(artifacts: Path, assets: Path) -> str:
    report = json.loads((artifacts / "results.json").read_text())
    table = (artifacts / "results.md").read_text().strip()
    stats = json.loads((artifacts / "catalog_stats.json").read_text())
    history = json.loads((artifacts / "training_history.json").read_text())
    best = min(history, key=lambda h: h["val_loss"])

    assets.mkdir(parents=True, exist_ok=True)
    images = []
    for name, alt in FIGURES:
        src = artifacts / "figures" / name
        if src.exists():
            shutil.copy(src, assets / name)
            images.append((name, alt))

    lines = [
        f"Dataset after cleaning: **{stats['final_rows']:,} products**, {stats['n_classes']} article types "
        f"(train {stats['split_sizes'].get('train', 0):,} / val {stats['split_sizes'].get('val', 0):,} / "
        f"test {stats['split_sizes'].get('test', 0):,}). Autoencoder best validation MSE "
        f"{best['val_loss']:.4f} (epoch {best['epoch']}).",
        "",
        table,
        "",
    ]
    for name, alt in images:
        lines += [f"![{alt}](assets/{name})", ""]
    k = report["k"]
    lines.append(
        f"*Every metric is averaged over {report['n_queries']:,} held-out queries; top-{k} lists.*"
    )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--assets", default="assets")
    a = ap.parse_args()

    readme = Path(a.readme)
    text = readme.read_text()
    artifacts = Path(a.artifacts)
    with tempfile.TemporaryDirectory() as tmp:
        if artifacts.suffix == ".zip":  # results_bundle.zip from the Kaggle notebook
            with zipfile.ZipFile(artifacts) as z:
                z.extractall(tmp)
            artifacts = Path(tmp)
        block = build_block(artifacts, Path(a.assets))
    pattern = re.compile(r"(<!-- RESULTS:START -->\n).*?(\n<!-- RESULTS:END -->)", re.S)
    if not pattern.search(text):
        raise SystemExit("README.md has no <!-- RESULTS:START --> ... <!-- RESULTS:END --> block")
    readme.write_text(pattern.sub(lambda m: m.group(1) + block + m.group(2), text))
    print(f"Updated {readme} and copied figures to {a.assets}/")


if __name__ == "__main__":
    main()
