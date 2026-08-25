"""Shared helpers: repository layout, path resolution, seeding, and config loading.

Module-level imports stay light so that scripts can locate the repository and report a
clean error before heavier imports are attempted. The functions that need torch, numpy,
or yaml import them lazily, at call time.

Paths are always derived from the repository root, which is discovered by walking
upwards from a known file. No absolute or user-specific path is ever hardcoded, so
the checkout can be moved or cloned by another user without edits.
"""

from __future__ import annotations

import hashlib
import os
import random
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

DEFAULT_SEED = 42

# A file that exists at the repository root and nowhere above it.
_ROOT_MARKER = "pyproject.toml"

IMAGE_EXTENSION = ".tif"

# Fixed properties of the Kaggle patches, confirmed for all 277,483 images in Phase 1.
IMAGE_SIZE = 96
IMAGE_CHANNELS = 3


def find_project_root(start: Path | str | None = None) -> Path:
    """Walk upwards from ``start`` (default: cwd) until the repo root marker is found."""
    current = Path(start).resolve() if start is not None else Path.cwd().resolve()
    for candidate in (current, *current.parents):
        if (candidate / _ROOT_MARKER).is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate {_ROOT_MARKER!r} in {current} or any parent directory. "
        "Run this from inside the repository."
    )


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical locations in the repository, all derived from the root."""

    root: Path

    # --- Kaggle data (read-only, never written to) ---
    @property
    def train_images(self) -> Path:
        return self.root / "train"

    @property
    def test_images(self) -> Path:
        return self.root / "test"

    @property
    def train_labels(self) -> Path:
        return self.root / "train_labels.csv"

    @property
    def sample_submission(self) -> Path:
        return self.root / "sample_submission.csv"

    # --- Derived artifacts ---
    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def train_split(self) -> Path:
        return self.data_dir / "train_split.csv"

    @property
    def val_split(self) -> Path:
        return self.data_dir / "val_split.csv"

    @property
    def split_metadata(self) -> Path:
        return self.data_dir / "split_metadata.json"

    @property
    def figures_dir(self) -> Path:
        return self.root / "outputs" / "figures"

    @property
    def logs_dir(self) -> Path:
        return self.root / "outputs" / "logs"

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "outputs" / "checkpoints"

    @property
    def metrics_dir(self) -> Path:
        return self.root / "outputs" / "metrics"

    @property
    def submissions_dir(self) -> Path:
        return self.root / "outputs" / "submissions"

    @property
    def config_file(self) -> Path:
        return self.root / "configs" / "config.yaml"

    def require_dataset(self) -> None:
        """Fail loudly and specifically if any expected dataset entry is absent."""
        missing = [
            str(p.relative_to(self.root))
            for p in (
                self.train_images,
                self.test_images,
                self.train_labels,
                self.sample_submission,
            )
            if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing expected dataset entries under {self.root}: {missing}"
            )

    def require_split(self) -> None:
        """Fail loudly if the split artifacts have not been generated yet."""
        missing = [
            str(p.relative_to(self.root))
            for p in (self.train_split, self.val_split, self.split_metadata)
            if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing split artifacts: {missing}. Generate them with "
                "`python scripts/make_split.py`."
            )

    def ensure_output_dirs(self) -> None:
        for directory in (
            self.data_dir,
            self.figures_dir,
            self.logs_dir,
            self.submissions_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_paths(start: Path | str | None = None) -> ProjectPaths:
    return ProjectPaths(find_project_root(start))


# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------


def set_seed(seed: int = DEFAULT_SEED, *, deterministic: bool = False) -> int:
    """Seed Python, NumPy, PyTorch (CPU and all CUDA devices) from one value.

    Reproducibility tradeoff
    ------------------------
    ``deterministic=False`` (the default) seeds every generator but leaves cuDNN free to
    autotune. Runs are then reproducible in their data order, initial weights, and
    augmentation draws, but individual GPU kernels may still sum in a
    hardware-scheduling-dependent order, so final metrics can differ in roughly the
    fifth decimal place between runs on the same machine.

    ``deterministic=True`` additionally pins cuDNN to deterministic algorithms and turns
    off ``cudnn.benchmark``. That buys bitwise-identical results at a real cost: the
    autotuner can no longer pick the fastest convolution for each shape, which typically
    slows convolutional training appreciably, and any op lacking a deterministic
    implementation raises instead of running.

    For this project the default is off. The baseline is data-loading-bound rather than
    kernel-bound, and a fifth-decimal difference in ROC-AUC is far smaller than the gap
    between the architectures we intend to compare. Seeding is what makes the comparison
    fair; bitwise determinism is not required for that.

    DataLoader workers are not slowed by either setting: PyTorch derives each worker's
    torch RNG from the base seed automatically, so the augmentation stream is
    reproducible without a custom ``worker_init_fn``.
    """
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True

    return seed


@contextmanager
def deterministic_cudnn() -> Iterator[None]:
    """Pin cuDNN to deterministic, non-autotuning algorithms for the enclosed block.

    Training deliberately does the opposite. :func:`set_seed` leaves
    ``cudnn.benchmark=True`` so the autotuner can time several convolution algorithms and
    keep the fastest. The price is that the winner depends on machine load when it timed
    them, and two mathematically equivalent algorithms still disagree in the last few
    floating-point digits.

    Measured on the Experiment 1 checkpoint over the 44,005-patch validation split, that
    disagreement moves ROC-AUC by 3e-6 and flips 4 samples across the 0.5 threshold,
    because 12 patches sit within 0.001 of it. Irrelevant for choosing between models;
    not acceptable for a confusion matrix that goes into a report and should reproduce
    exactly. Evaluation is cheap and runs once, so it gives up the autotuner.

    This is not :func:`set_seed` with ``deterministic=True``. That helper also turns on
    ``torch.use_deterministic_algorithms``, which the evaluator has never used. Error
    analysis and evaluation must share *this* context manager, not a second copy and not
    the stricter ``set_seed`` path.

    These flags are process-wide, so the previous values are restored on exit rather than
    left mutated for whatever runs next in the same interpreter.
    """
    import torch

    previous_deterministic = torch.backends.cudnn.deterministic
    previous_benchmark = torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        torch.backends.cudnn.deterministic = previous_deterministic
        torch.backends.cudnn.benchmark = previous_benchmark


def sha256_file(path: Path | str) -> str:
    """SHA-256 of a file, streamed so checkpoints do not have to fit in RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load the YAML configuration file into a plain dict."""
    import yaml

    config_path = Path(path) if path is not None else get_paths().config_file
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a mapping at the top level of {config_path}")
    return loaded
