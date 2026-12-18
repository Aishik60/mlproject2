# Visual Fashion Recommender

[![CI](https://github.com/Aishik60/visual-fashion-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/Aishik60/visual-fashion-recommender/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

A **content-based recommender** that suggests visually similar fashion products from a single product photo.
A **convolutional autoencoder** (PyTorch) learns a 256-dimensional embedding for each of ~44k catalogue images
without using any labels. A **cosine nearest-neighbour** search over those embeddings then returns the most
similar products. The system is evaluated as a top-10 retrieval task on held-out products and compared against a
**pretrained ResNet-50**, a **metadata-only** model, a **hybrid** of the two and a **random** baseline.

> Typical use: the *"more like this"* / *"similar items"* strip on a product page, which also helps with cold-start
> products that have no purchase history yet.

## Highlights

- **Self-supervised image embeddings.** The autoencoder is trained only to reconstruct its input (MSE), so it needs
  no labels. Its 256-d bottleneck becomes the product embedding.
- **A benchmark you can trust.** Test products are never seen during training. Each one queries the *full*
  catalogue, and Precision@10, mAP@10, NDCG@10, Recall@10 and HitRate@10 are reported against three baselines and
  the analytic chance level.
- **Hybrid recommendations.** Image and metadata embeddings are fused so that
  `cos = α·cos_image + (1−α)·cos_metadata`, with one interpretable weight α. Metadata that would leak the
  evaluation label is excluded on purpose.
- **Engineered like a real project.** An installable package with YAML configs and a CLI, a cached and memory-mapped
  image pipeline, early stopping and checkpointing, mixed precision on GPU, 39 unit and integration tests, and CI.
- **Runs anywhere.** CPU, CUDA or Apple Silicon, or a free Kaggle GPU through the
  [walkthrough notebook](notebooks/walkthrough.ipynb).

## How it works

```mermaid
flowchart LR
    A["styles.csv + images/"] --> B["Clean & split<br/>stratified 80/10/10"]
    B --> C["Decode once<br/>pad to square, 64x64 cache"]
    C --> D["Train conv autoencoder<br/>MSE reconstruction"]
    D --> E["Encoder: 256-d embedding<br/>mean-centre + L2-normalise"]
    E --> F["Cosine k-NN index"]
    F --> G["Top-k recommendations"]
    F --> H["Offline evaluation<br/>P@10 · mAP@10 · NDCG@10"]
```

**Autoencoder** (default config, 3.94M parameters):

| Stage | Output | Layers |
|---|---|---|
| Input | 3 × 64 × 64 | RGB in [0, 1], padded to square on white |
| Encoder ×4 | 32×32×32 → 64×16×16 → 128×8×8 → 256×4×4 | Conv3×3 stride 2 → BN → ReLU, then Conv3×3 → BN → ReLU |
| Bottleneck | 256 | Flatten (4096) → Linear → learned sigmoid gate `z·σ(Wz+b)`: **the embedding** |
| Decoder ×4 | 128×8×8 → 64×16×16 → 32×32×32 → 32×64×64 | Nearest upsample ×2 → Conv-BN-ReLU → Conv-BN-ReLU |
| Output | 3 × 64 × 64 | Conv3×3 → Sigmoid |

**Methods compared**

| Method | Embedding | Trained on this data? |
|---|---|---|
| `autoencoder` | 256-d latent of the conv autoencoder | Yes (self-supervised) |
| `pretrained` | 2048-d pooled features of ImageNet ResNet-50 | No (transfer learning) |
| `metadata` | One-hot gender, colour, season, usage | No |
| `autoencoder+metadata` / `pretrained+metadata` | Late fusion, α = 0.8 | — |
| `random` | Random unit vectors (chance floor) | No |

## Results

<!-- RESULTS:START -->
> **Status:** the v2 benchmark table and figures come from a full run (`make run` locally, or the
> [walkthrough notebook](notebooks/walkthrough.ipynb) on a free Kaggle GPU in about 15 minutes).
> `scripts/update_readme_results.py` then pastes them into this section.
>
> For reference, the v1 prototype reported **mAP@10 = 0.252**, but on only 100 queries against a 1,000-product
> subset and with similarity scores inflated by a scaling bug (see [CHANGELOG](CHANGELOG.md)). The v2 pipeline is
> verified end to end by the test suite and by CI on a synthetic dataset.
<!-- RESULTS:END -->

## Quickstart

```bash
git clone https://github.com/Aishik60/visual-fashion-recommender.git
cd visual-fashion-recommender
make install-cpu            # or: pip install -e ".[dev,data]"   (GPU machines)

make data                   # downloads "Fashion Product Images (Small)" from Kaggle via kagglehub
make run                    # prepare -> train -> embed -> evaluate -> figures  (outputs in artifacts/)
```

Ask for recommendations for any product id:

```bash
fashionrec recommend --id 15970 -k 5 --method autoencoder --save rec.png
```

Each stage can also be run on its own, and any config value can be overridden from the command line:

```bash
fashionrec prepare  --config configs/default.yaml
fashionrec train    --config configs/default.yaml --set train.epochs=30 model.latent_dim=128
fashionrec embed    --methods autoencoder pretrained metadata random
fashionrec evaluate
fashionrec figures
```

**No local resources?** Open the [walkthrough notebook](notebooks/walkthrough.ipynb) on Kaggle and attach the
"Fashion Product Images (Small)" dataset. Turn on a GPU and internet in the notebook settings, then *Run All*.

**Just checking it works?** `make smoke` runs the whole pipeline on a generated synthetic dataset in about 10 seconds.

## Project structure

```text
├── configs/
│   ├── default.yaml           # small dataset, 64 px, CPU-friendly
│   ├── kaggle_full_gpu.yaml   # full-resolution dataset on a GPU
│   └── smoke_test.yaml        # seconds-long run on synthetic data
├── notebooks/
│   └── walkthrough.ipynb      # end-to-end tour with plots (Kaggle-ready)
├── scripts/
│   ├── download_data.py       # kagglehub download (small or full variant)
│   └── update_readme_results.py
├── src/fashionrec/
│   ├── config.py              # typed config dataclasses + YAML + --set overrides
│   ├── data.py                # robust CSV parsing, cleaning, splits, image cache
│   ├── models/
│   │   ├── autoencoder.py     # ConvAutoencoder
│   │   └── pretrained.py      # frozen ImageNet CNN baseline
│   ├── train.py               # training loop, early stopping, checkpoints
│   ├── embeddings.py          # all embedding methods + fusion
│   ├── index.py               # exact cosine top-k search
│   ├── metrics.py             # Precision / Recall / HitRate / AP / NDCG @k
│   ├── pipeline.py            # prepare → train → embed → evaluate → figures
│   ├── visualize.py           # all figures
│   ├── synthetic.py           # synthetic dataset for tests / CI
│   └── cli.py                 # `fashionrec` command
└── tests/                     # 39 pytest tests (data, model, metrics, index, end to end)
```

## Evaluation protocol

- **Split.** Products are split 80 / 10 / 10 into train / validation / test, stratified by `articleType`. The
  autoencoder sees only the training images, and the validation split drives early stopping and LR scheduling.
- **Queries and gallery.** Every test product queries the **whole** catalogue (all splits), as it would in production.
  The query itself is excluded from its own results.
- **Relevance.** A recommendation counts as relevant when it has the same `articleType` as the query (e.g. *Tshirts*,
  *Watches*, *Casual Shoes*). This is a **proxy** for "similar product", because the dataset has no
  user interactions.
- **Metrics @10.** Precision, Recall, HitRate, **mAP** (rewards hits that appear early) and **NDCG** (log-discounted
  gain), plus the analytic chance precision `(count(class) − 1) / (N − 1)`. Article types with fewer than 10
  products are dropped, so every query has enough relevant items.
- **No label leakage.** The metadata and hybrid models use only gender, colour, season and usage. Category columns
  are excluded because they would encode the evaluation label.

## Design decisions

| Decision | Why |
|---|---|
| Spatial 4×4 bottleneck + linear projection, not global average pooling | Pooling to 1×1 throws away *where* things are. The decoder can then only redraw colour blobs, so the embedding loses shape information. |
| Conv → BatchNorm → ReLU | Standard ordering. BN normalises pre-activations, which is what it was designed for. |
| Nearest-neighbour upsample + conv in the decoder | Avoids the checkerboard artefacts of strided transposed convolutions (Odena et al., 2016). `model.upsample=transpose` is still available. |
| Pad to square before resizing | Product photos are 3:4 portrait. Squashing them distorts silhouettes, which are a key visual cue. |
| Mean-centre + L2-normalise embeddings | Cosine similarity becomes a dot product, and centring removes the "average product" direction, so scores reflect real differences. |
| One-hot metadata, not label encoding | Integer codes invent a fake order (*Blue < Green < Red*). With one-hot vectors, cosine equals the fraction of shared attributes. |
| Exact brute-force search | 44k × 256 floats is about 45 MB, so a matrix multiply is exact and takes milliseconds. Swap in FAISS/HNSW for millions of items. |
| Decode images once into a `.npy` cache | JPEG decoding dominated epoch time. The memory-mapped cache makes re-runs fast and keeps RAM usage flat. |

## Limitations and future work

- `articleType` agreement is only a proxy for what shoppers consider similar. Click or purchase co-occurrence data
  would make a stronger benchmark.
- A pixel-reconstruction objective rewards matching **colour and silhouette** more than **category**. A white shoe
  can retrieve white trousers. Contrastive self-supervised training (SimCLR / DINO-style) or metric learning with
  triplet loss usually gives more semantic embeddings.
- The pretrained baseline is used frozen. Fine-tuning it on product photos is a natural next step.
- Serving: wrap `SimilarityIndex` in a small FastAPI/Streamlit app and precompute embeddings for new products on
  upload.

## Acknowledgements

- Dataset: [Fashion Product Images](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset)
  and its [small variant](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) by Param
  Aggarwal (Kaggle).
- This project began as a notebook adapted from a public Kaggle notebook on this dataset. Version 2 is a full rewrite
  and extension: new architecture, data pipeline, evaluation protocol, baselines, package, tests and CI (see the
  [CHANGELOG](CHANGELOG.md)).
- A. Odena, V. Dumoulin, C. Olah, [*Deconvolution and Checkerboard Artifacts*](https://distill.pub/2016/deconv-checkerboard/), Distill 2016.
- K. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016 (ResNet-50 baseline).

## License

[MIT](LICENSE)
