"""PyTorch Dataset and DataLoader construction for the histopathology patches.

Why images are streamed rather than preloaded
---------------------------------------------
The training images occupy 5.72 GiB on disk as compressed TIFF, but decoded to
float32 CHW tensors the same 220,025 patches would need roughly 22 GB
(220025 x 3 x 96 x 96 x 4 bytes). That does not fit in this machine's 16 GB of RAM, and
would not fit even as uint8 with the operating system and worker processes also resident.
``__getitem__`` therefore opens exactly one file per call and the DataLoader's workers
overlap that I/O with compute. Peak memory stays proportional to
``batch_size x num_workers`` instead of to the dataset size.

The Dataset is deliberately model-agnostic: it knows about files, labels, and a transform
callable, and nothing about architectures, losses, or devices.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .utils import IMAGE_EXTENSION

# Conservative defaults for a 16 GB machine running Windows, where DataLoader workers are
# spawned as fresh processes rather than forked. Kept small on purpose; tuning belongs to
# a later phase with measurements behind it.
DEFAULT_BATCH_SIZE = 64
DEFAULT_NUM_WORKERS = 4

ID_COLUMN = "id"
LABEL_COLUMN = "label"


class ImageLoadError(RuntimeError):
    """Raised when an image cannot be read or decoded.

    A dedicated type so callers can distinguish a broken file from a programming error.
    Phase 1 verified all 277,483 images decode cleanly, so in practice this firing means
    the data on disk has changed.
    """


class HistopathologyDataset(Dataset):
    """Maps a dataframe of ``id``/``label`` rows onto image files in ``image_dir``.

    The image directory is a constructor argument rather than something the class derives
    for itself, so the same class serves train, validation, and later test data without
    embedded knowledge of the split layout.

    Args:
        dataframe: Rows with an ID column and a label column. Copied defensively.
        image_dir: Directory holding ``<id><extension>`` files.
        transform: Callable applied to the PIL image. When ``None``, the raw PIL image is
            returned, which is useful for visual inspection but not for training.
        id_column: Name of the ID column.
        label_column: Name of the label column.
        extension: Image file extension, including the leading dot.

    Returns from ``__getitem__``:
        ``(image, label)`` where ``label`` is a float32 tensor of shape ``(1,)``.
        Float rather than long because the task is binary and will be trained with
        ``BCEWithLogitsLoss``, which requires float targets matching the model output's
        shape. Shape ``(1,)`` makes a collated batch ``[B, 1]``, lining up exactly with a
        single-logit head so neither side needs a squeeze.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: Path | str,
        transform: Callable[[Image.Image], Any] | None = None,
        *,
        id_column: str = ID_COLUMN,
        label_column: str = LABEL_COLUMN,
        extension: str = IMAGE_EXTENSION,
    ) -> None:
        for column in (id_column, label_column):
            if column not in dataframe.columns:
                raise ValueError(
                    f"dataframe is missing required column {column!r}; "
                    f"got {list(dataframe.columns)}"
                )

        self.image_dir = Path(image_dir)
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"image_dir does not exist: {self.image_dir}")

        # Materialise to plain Python/py-native sequences once, so __getitem__ does no
        # pandas indexing per sample and worker processes do not carry a DataFrame.
        self.ids: list[str] = [str(v) for v in dataframe[id_column].tolist()]
        self.labels: list[float] = [float(v) for v in dataframe[label_column].tolist()]

        self.transform = transform
        self.extension = extension
        self.id_column = id_column
        self.label_column = label_column

    def __len__(self) -> int:
        return len(self.ids)

    def path_for(self, index: int) -> Path:
        return self.image_dir / f"{self.ids[index]}{self.extension}"

    def __getitem__(self, index: int) -> tuple[Any, torch.Tensor]:
        image_id = self.ids[index]
        path = self.path_for(index)

        try:
            with Image.open(path) as image:
                # Explicit RGB conversion: the model contract is a 3-channel input, and
                # relying on the files all happening to be RGB would fail silently the
                # first time one is not.
                image = image.convert("RGB")
        except FileNotFoundError as exc:
            raise ImageLoadError(f"Image file not found for id {image_id!r}: {path}") from exc
        except Exception as exc:
            # Never substitute a placeholder image: a silently fabricated sample would
            # corrupt training and evaluation invisibly. Fail loudly, naming the file.
            raise ImageLoadError(
                f"Failed to load image for id {image_id!r} at {path}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor([self.labels[index]], dtype=torch.float32)
        return image, label

    def __repr__(self) -> str:
        return (
            f"HistopathologyDataset(n={len(self)}, image_dir={self.image_dir.name!r}, "
            f"transform={self.transform!r})"
        )


def build_dataloader(
    dataset: Dataset,
    *,
    shuffle: bool,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    pin_memory: bool | None = None,
    drop_last: bool = False,
    persistent_workers: bool = False,
    seed: int | None = None,
) -> DataLoader:
    """Construct a DataLoader with conservative, explicitly configurable settings.

    Args:
        shuffle: True for training, False for validation and inference. Required rather
            than defaulted, so the caller states its intent at every call site.
        pin_memory: When None, enabled only if CUDA is actually available. Pinned host
            memory speeds host-to-device copies but is wasted (and costs page-locked RAM)
            on a CPU-only run. No specific GPU is assumed.
        seed: When given, shuffling uses a dedicated generator seeded with this value, so
            batch order is reproducible independently of global RNG state.
    """
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        # persistent_workers is only legal with at least one worker.
        persistent_workers=persistent_workers and num_workers > 0,
        generator=generator,
    )
