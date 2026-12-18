"""Convolutional autoencoder used to learn product image embeddings.

Architecture (defaults: 64x64 input, base_channels=32, latent_dim=256)::

    image 3x64x64
      -> [ConvBlock(stride 2) + ConvBlock] x 4      3 -> 32 -> 64 -> 128 -> 256 channels,
                                                    64 -> 32 -> 16 -> 8 -> 4 pixels
      -> flatten (256*4*4 = 4096) -> Linear -> z (256)
      -> latent gate: z * sigmoid(W z + b)          (optional)
    z
      -> Linear -> 256x4x4
      -> [Upsample x2 + ConvBlock] x 4              4 -> 8 -> 16 -> 32 -> 64 pixels
      -> 3x3 conv -> sigmoid -> reconstruction 3x64x64

Design notes (differences from the v1 prototype):

* The bottleneck keeps the 4x4 spatial layout and uses a linear projection
  instead of global average pooling down to 1x1. Average pooling throws away
  *where* things are, so the decoder could only reconstruct colour blobs.
* Blocks are Conv -> BatchNorm -> ReLU (the usual order) instead of
  Conv -> ReLU -> BatchNorm.
* The latent vector has no ReLU/BatchNorm on it, so embeddings can use both
  signs and are not distorted before cosine similarity.
* Upsampling defaults to nearest-neighbour + 3x3 conv, which avoids the
  checkerboard artefacts of strided transposed convolutions
  (Odena et al., 2016). ``upsample="transpose"`` restores the v1 behaviour.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Sequential):
    """3x3 convolution -> BatchNorm -> ReLU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class UpBlock(nn.Module):
    """Doubles spatial resolution, then refines with a ConvBlock."""

    def __init__(self, in_ch: int, out_ch: int, mode: str = "nearest"):
        super().__init__()
        if mode == "nearest":
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                ConvBlock(in_ch, out_ch),
            )
        elif mode == "transpose":
            self.up = nn.Sequential(
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )
        else:
            raise ValueError(f"Unknown upsample mode {mode!r} (use 'nearest' or 'transpose')")
        self.refine = ConvBlock(out_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.refine(self.up(x))


class LatentGate(nn.Module):
    """Feature-wise sigmoid gate: ``z * sigmoid(W z + b)``.

    The network learns, per input, how much each latent dimension should
    contribute. It is the same idea as a squeeze-and-excitation block applied
    to the latent vector. (The v1 notebook called this "attention"; it is
    gating, not attention over positions or tokens.)
    """

    def __init__(self, dim: int):
        super().__init__()
        self.fc = nn.Linear(dim, dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z * torch.sigmoid(self.fc(z))


class ConvAutoencoder(nn.Module):
    def __init__(
        self,
        image_size: int = 64,
        in_channels: int = 3,
        base_channels: int = 32,
        latent_dim: int = 256,
        use_latent_gate: bool = True,
        upsample: str = "nearest",
        bottleneck_size: int = 4,
    ):
        super().__init__()
        n_down = int(math.log2(image_size // bottleneck_size))
        if image_size != bottleneck_size * 2**n_down or n_down < 1:
            raise ValueError(
                f"image_size must be {bottleneck_size} x a power of two (e.g. 32, 64, 128); got {image_size}"
            )
        self.image_size = image_size
        self.latent_dim = latent_dim
        self.bottleneck_size = bottleneck_size

        channels = [base_channels * 2**i for i in range(n_down)]  # e.g. 32, 64, 128, 256
        enc: list[nn.Module] = []
        prev = in_channels
        for ch in channels:
            enc += [ConvBlock(prev, ch, stride=2), ConvBlock(ch, ch)]
            prev = ch
        self.encoder_conv = nn.Sequential(*enc)
        self.bottleneck_channels = prev
        flat = prev * bottleneck_size * bottleneck_size
        self.to_latent = nn.Linear(flat, latent_dim)
        self.gate = LatentGate(latent_dim) if use_latent_gate else nn.Identity()

        self.from_latent = nn.Sequential(nn.Linear(latent_dim, flat), nn.ReLU(inplace=True))
        dec: list[nn.Module] = []
        for ch in reversed(channels[:-1]):
            dec.append(UpBlock(prev, ch, upsample))
            prev = ch
        dec.append(UpBlock(prev, base_channels, upsample))
        self.decoder_conv = nn.Sequential(*dec)
        self.to_image = nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1)

    # ------------------------------------------------------------------ parts
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Image batch (B, 3, H, W) in [0, 1] -> latent vectors (B, latent_dim)."""
        h = self.encoder_conv(x)
        z = self.to_latent(torch.flatten(h, 1))
        return self.gate(z)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latent vectors -> reconstructed images in [0, 1]."""
        h = self.from_latent(z).view(
            -1, self.bottleneck_channels, self.bottleneck_size, self.bottleneck_size
        )
        return torch.sigmoid(self.to_image(self.decoder_conv(h)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """L2-normalised embeddings used for retrieval."""
        return F.normalize(self.encode(x), dim=1)

    # ------------------------------------------------------------------ config
    @classmethod
    def from_config(cls, model_cfg, image_size: int) -> ConvAutoencoder:
        return cls(
            image_size=image_size,
            base_channels=model_cfg.base_channels,
            latent_dim=model_cfg.latent_dim,
            use_latent_gate=model_cfg.use_latent_gate,
            upsample=model_cfg.upsample,
        )
