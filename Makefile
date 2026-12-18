CONFIG ?= configs/default.yaml

.PHONY: help install install-cpu data run prepare train embed evaluate figures test lint format smoke clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

install:  ## Install the package with dev + data extras
	pip install -e ".[dev,data]"

install-cpu:  ## Same, but with the small CPU-only PyTorch wheels
	pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[dev,data]"

data:  ## Download the small Kaggle dataset into data/
	python scripts/download_data.py --variant small

run:  ## Full pipeline: prepare, train, embed (all methods), evaluate, figures
	fashionrec run --config $(CONFIG)

prepare:  ## Clean catalogue, split, cache images
	fashionrec prepare --config $(CONFIG)

train:  ## Train the autoencoder
	fashionrec train --config $(CONFIG)

embed:  ## Embed the catalogue with every method
	fashionrec embed --config $(CONFIG) --methods autoencoder pretrained metadata random

evaluate:  ## Score all methods on the test queries
	fashionrec evaluate --config $(CONFIG)

figures:  ## Render README figures
	fashionrec figures --config $(CONFIG)

test:  ## Run the test suite
	pytest

lint:  ## Lint and check formatting
	ruff check .
	ruff format --check .

format:  ## Auto-format the code
	ruff check --fix .
	ruff format .

smoke:  ## 10-second end-to-end run on synthetic data
	python -m fashionrec.synthetic data/synthetic
	fashionrec run --config configs/smoke_test.yaml --no-pretrained

clean:  ## Delete generated artifacts (keeps data/)
	rm -rf artifacts .pytest_cache .ruff_cache
