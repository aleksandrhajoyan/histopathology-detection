"""Utilities supporting the Phase 1 exploratory data analysis.

The notebook in ``notebooks/01_eda.ipynb`` drives the analysis; this module holds
the parts that are too bulky or too performance-sensitive to live inline: project
root discovery, a parallel image scanner, and small plotting helpers.

Scope note: nothing here is a Dataset/DataLoader implementation and nothing here
writes to the Kaggle data directories. Derived artifacts go to ``data/`` and
figures go to ``outputs/figures/``.

Threading note: :func:`scan_directory` uses a thread pool. ``warnings`` filters are
process-global and not thread-safe, so per-image warning capture is deliberately
not attempted. Hard failures surface through the ``error`` field of each record.
"""

from __future__ import annotations

import hashlib
import io
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

# Path handling lives in src.utils so the EDA and the training pipeline share a single
# implementation. Re-exported here to keep the notebook's ``eu.`` namespace stable.
from .utils import (  # noqa: F401
    IMAGE_EXTENSION,
    ProjectPaths,
    find_project_root,
    get_paths,
)


# --------------------------------------------------------------------------------------
# Filesystem enumeration
# --------------------------------------------------------------------------------------


def iter_image_paths(directory: Path, extension: str = IMAGE_EXTENSION) -> Iterator[Path]:
    """Yield image paths using ``os.scandir`` (materially faster than glob on Windows)."""
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_file() and entry.name.endswith(extension):
                yield Path(entry.path)


def list_image_ids(directory: Path, extension: str = IMAGE_EXTENSION) -> list[str]:
    """Return the stem of every image file in ``directory``."""
    return [p.stem for p in iter_image_paths(directory, extension)]


# --------------------------------------------------------------------------------------
# Image scanning
# --------------------------------------------------------------------------------------

# Columns produced by scan_image, in a stable order for the cached CSV.
SCAN_FIELDS: tuple[str, ...] = (
    "id",
    "file_size",
    "file_md5",
    "pixel_md5",
    "width",
    "height",
    "mode",
    "n_channels",
    "dtype",
    "min",
    "max",
    "mean",
    "std",
    "mean_r",
    "mean_g",
    "mean_b",
    "is_constant",
    "error",
)


def scan_image(path: Path) -> dict:
    """Fully read and decode one image, returning a record of its properties.

    Reads the file exactly once and derives everything from those bytes: a hash of the
    raw file, a hash of the decoded pixel buffer, geometry, and intensity statistics.

    Two distinct hashes are recorded on purpose. ``file_md5`` finds byte-identical
    files; ``pixel_md5`` additionally finds images that are pixel-identical but were
    re-encoded (different metadata or compression), which byte hashing would miss.

    A failure is never raised to the caller: it is recorded in ``error`` so the
    notebook can count and list the offending IDs instead of skipping them silently.
    """
    record: dict = {field: None for field in SCAN_FIELDS}
    record["id"] = path.stem

    try:
        data = path.read_bytes()
        record["file_size"] = len(data)
        record["file_md5"] = hashlib.md5(data).hexdigest()

        with Image.open(io.BytesIO(data)) as img:
            img.load()  # force full decode; truncated files raise here
            record["width"], record["height"] = img.size
            record["mode"] = img.mode
            array = np.asarray(img)

        record["pixel_md5"] = hashlib.md5(np.ascontiguousarray(array)).hexdigest()
        record["n_channels"] = 1 if array.ndim == 2 else array.shape[-1]
        record["dtype"] = str(array.dtype)
        record["min"] = array.min().item()
        record["max"] = array.max().item()
        record["mean"] = float(array.mean())
        record["std"] = float(array.std())
        record["is_constant"] = bool(record["min"] == record["max"])

        if array.ndim == 3 and array.shape[-1] >= 3:
            channel_means = array.reshape(-1, array.shape[-1]).mean(axis=0)
            record["mean_r"] = float(channel_means[0])
            record["mean_g"] = float(channel_means[1])
            record["mean_b"] = float(channel_means[2])

    except Exception as exc:  # noqa: BLE001 - recorded, reported, never swallowed
        record["error"] = f"{type(exc).__name__}: {exc}"

    return record


def scan_directory(
    directory: Path,
    *,
    limit: int | None = None,
    max_workers: int | None = None,
    progress_every: int = 25_000,
    progress: Callable[[str], None] | None = print,
) -> list[dict]:
    """Scan every image in ``directory`` in parallel and return one record per file.

    I/O-bound work dominates, so a thread pool helps despite the GIL. Results are
    streamed rather than accumulated as one large array, keeping peak memory to the
    records themselves rather than the pixel data.
    """
    paths = list(iter_image_paths(directory))
    paths.sort()
    if limit is not None:
        paths = paths[:limit]

    if max_workers is None:
        max_workers = min(16, (os.cpu_count() or 4) * 2)

    total = len(paths)
    if progress:
        progress(f"Scanning {total:,} images in {directory.name}/ with {max_workers} workers...")

    records: list[dict] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for i, record in enumerate(pool.map(scan_image, paths, chunksize=64), start=1):
            records.append(record)
            if progress and progress_every and i % progress_every == 0:
                progress(f"  {i:,}/{total:,} scanned")

    if progress:
        n_failed = sum(1 for r in records if r["error"] is not None)
        progress(f"  done: {total:,} scanned, {n_failed:,} failed to decode")
    return records


# --------------------------------------------------------------------------------------
# Plotting helpers
# --------------------------------------------------------------------------------------


def save_figure(fig, name: str, figures_dir: Path, dpi: int = 130) -> Path:
    """Save a figure into ``figures_dir`` as PNG and return the path."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    out = figures_dir / (name if name.endswith(".png") else f"{name}.png")
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    return out


def load_image(image_id: str, directory: Path, extension: str = IMAGE_EXTENSION) -> np.ndarray:
    """Load a single image by ID as a numpy array. Raises if the file is unreadable."""
    with Image.open(directory / f"{image_id}{extension}") as img:
        img.load()
        return np.asarray(img)


def load_images(
    image_ids: Sequence[str] | Iterable[str],
    directory: Path,
    extension: str = IMAGE_EXTENSION,
) -> list[np.ndarray]:
    return [load_image(i, directory, extension) for i in image_ids]
