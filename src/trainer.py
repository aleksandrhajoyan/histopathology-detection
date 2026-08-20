"""Training and validation loops, plus state_dict-based checkpointing.

Kept deliberately small: one epoch of training, one epoch of validation, and checkpoint
I/O. Orchestration (config, seeding, dataset construction, the epoch loop) lives in
``scripts/train_baseline.py`` so this module stays reusable across experiments.

No scheduler, early stopping, class weighting, or mixed precision is implemented here.
That is intentional for the baseline: each of those changes what the number means, and
the point of a reference experiment is that it has as few moving parts as possible.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def resolve_device(preferred: str | None = None) -> torch.device:
    """Pick a device, falling back to CPU when CUDA is unavailable rather than crashing."""
    if preferred and preferred != "auto":
        device = torch.device(preferred)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA but torch.cuda.is_available() is False")
        return device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    epoch: int = 0,
    log_every: int = 200,
) -> dict[str, Any]:
    """Run one full pass over ``loader`` in training mode.

    Returns the sample-weighted mean loss, sample count, and wall-clock duration.
    """
    model.train()
    started = time.perf_counter()

    running_loss = 0.0
    n_seen = 0
    n_batches = len(loader)

    for batch_index, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        # Weight by batch size so a smaller trailing batch does not skew the mean.
        running_loss += loss.item() * batch_size
        n_seen += batch_size

        if log_every and (batch_index % log_every == 0 or batch_index == n_batches):
            elapsed = time.perf_counter() - started
            rate = n_seen / elapsed if elapsed else 0.0
            print(
                f"    epoch {epoch} | batch {batch_index:>5,}/{n_batches:,} | "
                f"loss {running_loss / n_seen:.4f} | {rate:,.0f} img/s",
                flush=True,
            )

    return {
        "loss": running_loss / max(n_seen, 1),
        "n_samples": n_seen,
        "seconds": time.perf_counter() - started,
    }


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Run one full pass over ``loader`` in evaluation mode.

    Returns the mean loss plus the concatenated ground truth and predicted probabilities,
    so the caller can compute whatever metrics it wants without a second pass.
    """
    model.eval()
    started = time.perf_counter()

    running_loss = 0.0
    n_seen = 0
    true_chunks: list[np.ndarray] = []
    prob_chunks: list[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        n_seen += batch_size

        # The model emits logits; probabilities are produced here, once, for metrics.
        prob_chunks.append(torch.sigmoid(logits).float().cpu().numpy().ravel())
        true_chunks.append(targets.float().cpu().numpy().ravel())

    return {
        "loss": running_loss / max(n_seen, 1),
        "n_samples": n_seen,
        "seconds": time.perf_counter() - started,
        "y_true": np.concatenate(true_chunks) if true_chunks else np.array([]),
        "y_prob": np.concatenate(prob_chunks) if prob_chunks else np.array([]),
    }


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_roc_auc: float,
    config: dict,
    seed: int,
    extra: dict | None = None,
) -> Path:
    """Write a state_dict-based checkpoint.

    Only tensors and plain data are stored, never the pickled model object: a pickled
    ``nn.Module`` embeds the defining module path, so it silently breaks whenever the
    class is moved or renamed, and it executes arbitrary code on load. A state_dict
    reloads into a freshly constructed model, which is why the architecture arguments
    are stored alongside it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_roc_auc": float(val_roc_auc),
        "config": config,
        "seed": seed,
        "model_class": type(model).__name__,
        # str() matters: torch.__version__ is a TorchVersion instance, and storing it
        # raw would force checkpoints to be loaded with weights_only=False.
        "torch_version": str(torch.__version__),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return path


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict:
    """Load a checkpoint written by :func:`save_checkpoint`.

    ``weights_only=True`` restricts unpickling to tensors and plain data types, which is
    both safe and sufficient here because :func:`save_checkpoint` stores nothing else.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=map_location, weights_only=True)
