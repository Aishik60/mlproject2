"""Frozen ImageNet CNN used as a strong *transfer-learning* baseline.

The classifier head is removed and the globally pooled features of the last
convolutional stage are used as the embedding (2048-d for ResNet-50).
Nothing is trained: this tells us how much a from-scratch autoencoder gains
or loses against off-the-shelf features.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PretrainedEncoder(nn.Module):
    def __init__(
        self, arch: str = "resnet50", image_size: int = 224, weights: str | None = "DEFAULT"
    ):
        super().__init__()
        from torchvision import models

        try:
            backbone = models.get_model(arch, weights=weights)
        except Exception as exc:  # most often: no internet access to download weights
            raise RuntimeError(
                f"Could not load pretrained weights for {arch!r}. The weights are downloaded "
                "from download.pytorch.org on first use; check your internet connection "
                f"(original error: {exc})"
            ) from exc
        _strip_classifier(backbone)
        self.backbone = backbone.eval()
        self.image_size = image_size
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """Batch in [0, 1] -> resized and ImageNet-normalised."""
        if x.shape[-1] != self.image_size or x.shape[-2] != self.image_size:
            x = F.interpolate(
                x,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        return (x - self.mean) / self.std

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(self.preprocess(x))
        return F.normalize(torch.flatten(feats, 1), dim=1)


def _strip_classifier(model: nn.Module) -> None:
    """Replace the final classification layer with an identity."""
    for name in ("fc", "classifier", "head", "heads"):
        if hasattr(model, name):
            setattr(model, name, nn.Identity())
            return
    raise ValueError(f"Don't know how to remove the classifier from {type(model).__name__}")
