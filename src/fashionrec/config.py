"""Typed experiment configuration.

All hyper-parameters live in one place and are loaded from a YAML file
(see ``configs/``). Any value can be overridden from the command line with
``--set section.key=value`` so experiments are reproducible from a single
config file plus a short list of overrides.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    # Folder that contains ``styles.csv`` and an ``images/`` sub-folder.
    # If ``styles.csv`` is not directly inside, it is searched for recursively.
    root: str = "data/fashion-product-images-small"
    styles_file: str = "styles.csv"
    images_dir: str = "images"
    # Images are padded to a square (white background) and resized to this size.
    image_size: int = 64
    # Article types with fewer products than this are dropped, so that every
    # query has enough relevant items for a meaningful ranking metric.
    min_items_per_class: int = 10
    # Optional cap on catalogue size for quick experiments (None = use all).
    max_items: int | None = None
    val_fraction: float = 0.1
    test_fraction: float = 0.1
    cache_dir: str = "artifacts/cache"
    num_workers: int = 4


@dataclass
class ModelConfig:
    base_channels: int = 32
    latent_dim: int = 256
    # Learned sigmoid gate on the latent vector (z * sigmoid(Wz + b)).
    use_latent_gate: bool = True
    # Decoder upsampling: "nearest" (upsample + conv, avoids checkerboard
    # artefacts) or "transpose" (ConvTranspose2d, as in the v1 prototype).
    upsample: str = "nearest"


@dataclass
class TrainConfig:
    epochs: int = 15
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 1e-5
    # Std-dev of Gaussian input noise (0 = plain autoencoder, >0 = denoising AE).
    noise_std: float = 0.0
    # Randomly mirror training images left-right.
    hflip: bool = True
    grad_clip: float = 1.0
    # Early stopping: stop after this many epochs without val-loss improvement.
    patience: int = 4
    # Mixed precision (only used on CUDA).
    amp: bool = True


@dataclass
class PretrainedConfig:
    # Any torchvision classification model name, e.g. resnet18 / resnet50 / efficientnet_b0.
    arch: str = "resnet50"
    # Network input size; images are upsampled to this inside the batch.
    image_size: int = 224
    # Resolution of the cached source images. The "small" dataset's photos are
    # only 60x80, so caching them larger than ~96px wastes disk and RAM.
    source_size: int = 96
    batch_size: int = 64


@dataclass
class RetrievalConfig:
    k: int = 10
    # Column that defines "relevant" for offline evaluation.
    relevance_column: str = "articleType"
    # Metadata used by the metadata baseline and the hybrid model. Category
    # columns (masterCategory / subCategory / articleType) are deliberately
    # excluded: articleType is the evaluation label, so using it (or its
    # parents) as a feature would leak the answer into the model.
    metadata_columns: list[str] = field(
        default_factory=lambda: ["gender", "baseColour", "season", "usage"]
    )
    # Weight of the image embedding in hybrid fusion (cosine of the fused
    # vector = alpha * image_cosine + (1 - alpha) * metadata_cosine).
    hybrid_alpha: float = 0.8
    # Subtract the catalogue mean before L2-normalising embeddings.
    center_embeddings: bool = True
    # Evaluate on at most this many test queries (None = all test items).
    max_queries: int | None = None


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    pretrained: PretrainedConfig = field(default_factory=PretrainedConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    output_dir: str = "artifacts"
    seed: int = 42
    # "auto" picks CUDA, then Apple MPS, then CPU.
    device: str = "auto"

    # ------------------------------------------------------------------ I/O
    @property
    def out(self) -> Path:
        return Path(self.output_dir)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)


_SECTIONS = {
    "data": DataConfig,
    "model": ModelConfig,
    "train": TrainConfig,
    "pretrained": PretrainedConfig,
    "retrieval": RetrievalConfig,
}


def _build(cls, values: dict[str, Any]):
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**values)


def config_from_dict(values: dict[str, Any]) -> Config:
    values = dict(values or {})
    kwargs: dict[str, Any] = {}
    for name, cls in _SECTIONS.items():
        kwargs[name] = _build(cls, values.pop(name, None) or {})
    top_level = {f.name for f in dataclasses.fields(Config)} - set(_SECTIONS)
    unknown = set(values) - top_level
    if unknown:
        raise ValueError(f"Unknown top-level config keys: {sorted(unknown)}")
    kwargs.update(values)
    return Config(**kwargs)


def _parse_scalar(text: str) -> Any:
    """Parse an override value using YAML rules (so 1e-3, true, null, [a, b] work)."""
    return yaml.safe_load(text)


def apply_overrides(cfg: Config, overrides: list[str] | None) -> Config:
    """Apply ``section.key=value`` (or ``key=value`` for top-level) overrides."""
    if not overrides:
        return cfg
    values = cfg.to_dict()
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must look like section.key=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        parts = dotted.strip().split(".")
        target = values
        for p in parts[:-1]:
            if p not in target or not isinstance(target[p], dict):
                raise ValueError(f"Unknown config section in override {item!r}")
            target = target[p]
        if parts[-1] not in target:
            raise ValueError(f"Unknown config key in override {item!r}")
        target[parts[-1]] = _parse_scalar(raw)
    return config_from_dict(values)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load a YAML config (or the defaults when ``path`` is None) and apply overrides."""
    if path is None:
        cfg = Config()
    else:
        with open(path) as f:
            cfg = config_from_dict(yaml.safe_load(f) or {})
    return apply_overrides(cfg, overrides)
