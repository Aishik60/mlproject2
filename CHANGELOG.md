# Changelog

## [2.0.0] - 2026-12

A full rewrite of the v1 notebook prototype into a tested, reproducible Python package.

### Fixed
- **Similarity scores were inflated.** v1 applied `MinMaxScaler` *after* L2-normalising the embeddings. That pushed
  every vector into the same positive corner of the space, so every similarity landed between 0.95 and 0.997
  regardless of the product. Embeddings are now mean-centred and L2-normalised; `tests/test_index.py` demonstrates
  the effect.
- **The "hybrid" model was never trained.** The metadata encoder/decoder, the fusion network and `forward()` were
  defined but never received a training signal, and only the image encoder was used. Metadata fusion is now
  implemented explicitly (`fuse()`), and a test checks that every model parameter receives a gradient.
- **Rows were silently dropped from `styles.csv`.** `on_bad_lines="skip"` discarded products whose names contain
  unquoted commas. A dedicated parser recovers them.
- **Missing images became blank white squares,** which were embedded and could be recommended. Products without an
  image are now removed up-front.
- **Only the first 1,000 products were used,** and evaluation covered just 100 of them. The whole catalogue is used
  now, and every held-out test product is a query.
- **Hard-coded Kaggle paths.** The dataset location is a config value, and `styles.csv` is found automatically
  inside nested download folders.
- **Overlapping plot titles,** and `except:` clauses that hid real errors.
- **Configuration that did nothing.** `EPOCHS`, `TRAIN_SPLIT` and `NUM_WORKERS` existed but were never read.

### Changed
- Autoencoder redesigned: Conv→BN→ReLU blocks, a 4×4 spatial bottleneck with a linear projection instead of
  global average pooling, upsample+conv decoder (no checkerboard artefacts) and an unconstrained latent vector.
  The latent gate is kept and documented as gating rather than "attention".
- Categorical metadata is one-hot encoded instead of label-encoded (no fake ordering).
- Images are padded to a square before resizing instead of being stretched.
- Exact top-k cosine search (`SimilarityIndex`) with O(1) id lookup replaces `NearestNeighbors` + a linear scan.

### Added
- Stratified train / validation / test split; validation-driven LR scheduling, early stopping and best-checkpoint
  saving; gradient clipping; optional denoising and flip augmentation; mixed precision on CUDA; seeding.
- Baselines: frozen ImageNet ResNet-50, metadata-only, random, and image+metadata hybrids.
- Metrics: Precision, Recall, HitRate, mAP and NDCG @k, plus analytic chance precision and per-class breakdown.
- Decoded-image cache (memory-mapped `.npy`) so re-runs skip JPEG decoding.
- YAML configs with `--set key=value` overrides, and a `fashionrec` CLI (`run`, `prepare`, `train`, `embed`,
  `evaluate`, `figures`, `recommend`).
- Kaggle-ready walkthrough notebook, synthetic dataset generator, 39 pytest tests, GitHub Actions CI, ruff,
  pre-commit, Makefile, MIT licence.

### Removed
- `Neural_product_recommendation_system.ipynb` (the v1 prototype). It remains in the git history, and
  `notebooks/walkthrough.ipynb` replaces it.

## [1.0.0] - 2025-09
- Initial prototype: a single Kaggle notebook training a convolutional autoencoder on 1,000 products, with
  k-NN recommendations and MAP@10 = 0.252 on 100 queries.
