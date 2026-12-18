from pathlib import Path

import pytest

from fashionrec.config import Config, load_config
from fashionrec.synthetic import make_synthetic_dataset


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory) -> Path:
    return make_synthetic_dataset(tmp_path_factory.mktemp("data") / "synthetic", n_per_class=20)


@pytest.fixture
def smoke_cfg(synthetic_root, tmp_path) -> Config:
    return load_config(
        None,
        [
            f"data.root={synthetic_root}",
            "data.image_size=32",
            "data.min_items_per_class=5",
            "data.num_workers=2",
            f"data.cache_dir={tmp_path / 'cache'}",
            "model.base_channels=8",
            "model.latent_dim=16",
            "train.epochs=2",
            "train.batch_size=32",
            "retrieval.k=5",
            f"output_dir={tmp_path / 'artifacts'}",
            "device=cpu",
        ],
    )
