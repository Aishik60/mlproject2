"""Autoencoder training loop.

Objective: minimise the mean-squared error between each image and its
reconstruction. The encoder is forced to squeeze the image through a small
latent vector, so that vector must keep the information needed to redraw the
product (shape, colour, pattern) - which is what makes it a useful embedding.

Compared with the v1 prototype this loop adds a validation split, learning
rate scheduling on validation loss, early stopping, best-checkpoint saving,
gradient clipping, optional denoising/augmentation and mixed precision on GPU.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import __version__
from .config import Config, ModelConfig
from .data import ImageArrayDataset, to_float
from .models import ConvAutoencoder
from .utils import count_parameters, get_logger, resolve_device, set_seed

log = get_logger()


def _grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # torch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _augment(x: torch.Tensor, hflip: bool) -> torch.Tensor:
    if hflip:
        flip = torch.rand(x.shape[0], device=x.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    return x


@torch.no_grad()
def reconstruction_loss(model: ConvAutoencoder, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        x = to_float(batch.to(device, non_blocking=True))
        recon, _ = model(x)
        total += F.mse_loss(recon.float(), x, reduction="sum").item()
        n += x.numel()
    return total / max(n, 1)


def train_autoencoder(
    cfg: Config,
    train_images: np.ndarray,
    val_images: np.ndarray | None,
    checkpoint_path: str | Path,
) -> tuple[ConvAutoencoder, list[dict]]:
    """Train the autoencoder and return ``(best_model, history)``."""
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    tc = cfg.train
    use_amp = bool(tc.amp and device.type == "cuda")

    model = ConvAutoencoder.from_config(cfg.model, cfg.data.image_size).to(device)
    log.info(
        "Autoencoder: %.2fM parameters, training on %s (%d images, %d val)",
        count_parameters(model) / 1e6,
        device,
        len(train_images),
        0 if val_images is None else len(val_images),
    )

    g = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        ImageArrayDataset(train_images),
        batch_size=tc.batch_size,
        shuffle=True,
        drop_last=len(train_images) > tc.batch_size,
        generator=g,
        pin_memory=device.type == "cuda",
    )
    val_loader = None
    if val_images is not None and len(val_images) > 0:
        val_loader = DataLoader(ImageArrayDataset(val_images), batch_size=tc.batch_size * 2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    scaler = _grad_scaler(use_amp)

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    best, epochs_without_improvement = float("inf"), 0

    for epoch in range(1, tc.epochs + 1):
        model.train()
        start, running, seen = time.time(), 0.0, 0
        for batch in train_loader:
            x = _augment(to_float(batch.to(device, non_blocking=True)), tc.hflip)
            inp = (x + tc.noise_std * torch.randn_like(x)).clamp_(0, 1) if tc.noise_std > 0 else x
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                recon, _ = model(inp)
            loss = F.mse_loss(recon.float(), x)  # target is always the clean image

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * x.shape[0]
            seen += x.shape[0]

        train_loss = running / max(seen, 1)
        val_loss = reconstruction_loss(model, val_loader, device) if val_loader else train_loss
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": lr,
                "seconds": time.time() - start,
            }
        )
        log.info(
            "epoch %2d/%d  train MSE %.5f  val MSE %.5f  lr %.1e  (%.0fs)",
            epoch,
            tc.epochs,
            train_loss,
            val_loss,
            lr,
            time.time() - start,
        )

        if val_loss < best - 1e-7:
            best, epochs_without_improvement = val_loss, 0
            save_checkpoint(model, cfg, checkpoint_path, epoch=epoch, val_loss=val_loss)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= tc.patience:
                log.info("Early stopping: no val improvement for %d epochs", tc.patience)
                break

    model = load_autoencoder(checkpoint_path, device)
    log.info("Best val MSE %.5f (checkpoint: %s)", best, checkpoint_path)
    return model, history


def save_checkpoint(model: ConvAutoencoder, cfg: Config, path: str | Path, **extra) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": dataclasses.asdict(cfg.model),
            "image_size": cfg.data.image_size,
            "fashionrec_version": __version__,
            **extra,
        },
        path,
    )


def load_autoencoder(path: str | Path, device: torch.device | str = "cpu") -> ConvAutoencoder:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = ConvAutoencoder.from_config(ModelConfig(**ckpt["model_config"]), ckpt["image_size"])
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval()
