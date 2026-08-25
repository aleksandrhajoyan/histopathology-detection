"""Kaggle test-set scoring for a frozen checkpoint.

The competition test folder has no labels here. This module therefore produces
positive-class probabilities for ``sample_submission.csv`` ids and never computes
accuracy, ROC-AUC, or any other metric against the dummy ``label`` column in that file.
Those zeros are placeholders, not ground truth.

This is not model selection and not threshold tuning. The submitted column is the raw
sigmoid score so Kaggle can compute ROC-AUC on its hidden labels. Hard 0/1 at 0.5 would
throw ranking information away.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.utils import IMAGE_EXTENSION

ID_COLUMN = "id"
LABEL_COLUMN = "label"
# Enough decimals for ROC-AUC; avoids scientific notation that some parsers mishandle.
PROBABILITY_FORMAT = "%.10f"


class SubmissionError(RuntimeError):
    """Named failure while building a Kaggle submission."""


def load_sample_ids(sample_submission: Path) -> list[str]:
    """Return ids in the exact order Kaggle expects.

    Duplicate or missing-id files would silently drop or double-count rows, so both are
    errors rather than unique()'d away.
    """
    path = Path(sample_submission)
    if not path.is_file():
        raise SubmissionError(f"sample_submission not found: {path}")
    frame = pd.read_csv(path)
    if ID_COLUMN not in frame.columns:
        raise SubmissionError(
            f"{path} is missing column {ID_COLUMN!r}; got {list(frame.columns)}"
        )
    ids = [str(value) for value in frame[ID_COLUMN].tolist()]
    if not ids:
        raise SubmissionError(f"{path} contains no ids")
    if len(ids) != len(set(ids)):
        raise SubmissionError(f"{path} contains duplicate ids")
    return ids


def missing_test_images(
    ids: list[str],
    image_dir: Path,
    *,
    extension: str = IMAGE_EXTENSION,
) -> list[Path]:
    """Paths that ``ids`` require but that are absent under ``image_dir``."""
    directory = Path(image_dir)
    if not directory.is_dir():
        raise SubmissionError(f"test image directory does not exist: {directory}")
    missing: list[Path] = []
    for image_id in ids:
        path = directory / f"{image_id}{extension}"
        if not path.is_file():
            missing.append(path)
    return missing


def collect_positive_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Sigmoid of the one-logit head, in loader order. Dummy targets are ignored."""
    model.eval()
    chunks: list[np.ndarray] = []
    n_seen = 0
    with torch.inference_mode():
        for images, _targets in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            if logits.ndim != 2 or logits.shape[1] != 1:
                raise SubmissionError(
                    f"expected logits of shape [B, 1], got {tuple(logits.shape)}"
                )
            probabilities = torch.sigmoid(logits).float().cpu().numpy().ravel()
            chunks.append(probabilities)
            n_seen += int(images.size(0))
    if not chunks:
        raise SubmissionError("test loader yielded no batches")
    probabilities = np.concatenate(chunks)
    if probabilities.shape != (n_seen,):
        raise SubmissionError(
            f"probability vector has shape {probabilities.shape}, expected ({n_seen},)"
        )
    if not np.isfinite(probabilities).all():
        n_bad = int(np.size(probabilities) - np.isfinite(probabilities).sum())
        raise SubmissionError(f"{n_bad} non-finite probabilities")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise SubmissionError("probabilities escaped [0, 1]")
    return probabilities


def write_submission_csv(
    path: Path,
    ids: list[str],
    probabilities: np.ndarray,
) -> Path:
    """Write ``id,label`` with ``label`` = positive probability, same row order as ``ids``."""
    if len(ids) != len(probabilities):
        raise SubmissionError(
            f"id count {len(ids)} does not match probability count {len(probabilities)}"
        )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({ID_COLUMN: ids, LABEL_COLUMN: probabilities})
    frame.to_csv(destination, index=False, float_format=PROBABILITY_FORMAT)
    return destination
