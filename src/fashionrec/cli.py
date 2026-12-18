"""Command-line interface.

Examples::

    fashionrec run      --config configs/default.yaml          # everything, end to end
    fashionrec prepare  --config configs/default.yaml
    fashionrec train    --config configs/default.yaml --set train.epochs=5
    fashionrec embed    --config configs/default.yaml --methods autoencoder metadata random
    fashionrec evaluate --config configs/default.yaml
    fashionrec figures  --config configs/default.yaml
    fashionrec recommend --config configs/default.yaml --id 15970 -k 5 --save rec.png

(``python -m fashionrec ...`` works the same way.)
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import load_config


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--config", "-c", default=None, help="YAML config file (default: built-in defaults)"
    )
    p.add_argument(
        "--set",
        dest="overrides",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="override config values, e.g. --set train.epochs=5 data.max_items=2000",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fashionrec", description="Visual fashion recommender")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="prepare + train + embed + evaluate + figures")
    _add_common(p)
    p.add_argument("--no-pretrained", action="store_true", help="skip the ImageNet CNN baseline")

    for name, help_ in [
        ("prepare", "clean the catalogue, split it and cache resized images"),
        ("train", "train the convolutional autoencoder"),
        ("figures", "render README figures from saved embeddings"),
    ]:
        _add_common(sub.add_parser(name, help=help_))

    p = sub.add_parser("embed", help="compute catalogue embeddings")
    _add_common(p)
    p.add_argument(
        "--methods",
        nargs="+",
        default=["autoencoder", "metadata", "random"],
        choices=["autoencoder", "pretrained", "metadata", "random"],
    )

    p = sub.add_parser("evaluate", help="score every available method on the test queries")
    _add_common(p)
    p.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="methods to evaluate (default: every method with saved embeddings, plus hybrids)",
    )

    p = sub.add_parser("recommend", help="recommend products similar to a product id")
    _add_common(p)
    p.add_argument("--id", type=int, required=True, help="query product id")
    p.add_argument("-k", type=int, default=5, help="number of recommendations")
    p.add_argument(
        "--method",
        default="autoencoder",
        help="autoencoder | pretrained | metadata | random | <image>+metadata",
    )
    p.add_argument("--save", default=None, help="save a picture of the recommendations here")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)

    from . import pipeline  # imported lazily so `--help` is instant

    if args.command == "run":
        report = pipeline.run_all(cfg, with_pretrained=not args.no_pretrained)
        print(pipeline.results_markdown(report))
    elif args.command == "prepare":
        pipeline.prepare(cfg)
    elif args.command == "train":
        pipeline.train(cfg)
    elif args.command == "embed":
        pipeline.embed(cfg, args.methods)
    elif args.command == "evaluate":
        print(pipeline.results_markdown(pipeline.evaluate(cfg, args.methods)))
    elif args.command == "figures":
        pipeline.figures(cfg)
    elif args.command == "recommend":
        recs = pipeline.recommend(cfg, args.id, args.method, args.k, args.save)
        print(f"Top {len(recs)} recommendations for product {args.id} ({args.method}):")
        for rank, (pid, score) in enumerate(recs, 1):
            print(f"  {rank}. product {pid}  cosine={score:.3f}")
        if args.save:
            print(f"Saved figure to {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
