"""Exact per-channel RGB statistics over an explicit set of images.

Why this is not part of ``src/eda_utils.py``
--------------------------------------------
``scan_directory`` already walks the image tree, but it answers a different question. It
enumerates a *directory*, records one mean per image, and computes no per-channel standard
deviation at all. Phase 4 needs statistics over exactly the IDs in the fixed training
split, and it needs a second moment. The cached EDA scan therefore cannot supply the
authoritative numbers twice over: it mixes validation images into every aggregate, and it
has no squared-sum column to combine. This module is the missing piece rather than a
second scanner -- it consumes arrays a caller has already decoded, and the only filesystem
work it does is :func:`load_rgb_array`.

Why integer accumulation instead of a running float mean
--------------------------------------------------------
The training split holds 176,020 images of 96x96 pixels, so each channel contributes
1,622,200,320 samples. Summing that many float32 values naively loses precision badly once
the accumulator grows past the magnitude of the addends, and even in float64 the answer
depends on summation order, which would make the artifact irreproducible across a change
in chunk size or worker count.

uint8 pixels make an exact alternative available. The channel sum is at most
1,622,200,320 x 255 = 413,661,081,600 and the squared sum at most
1,622,200,320 x 255^2 = 105,483,575,808,000, both far below the uint64 ceiling of
roughly 1.8e19. Integer addition is associative and exact, so the result does not depend
on how the stream was chunked or on the order the images arrived in. Squaring happens
strictly after the widening cast: ``uint8 * uint8`` would wrap silently at 256.

The final conversion to mean and variance uses :class:`~fractions.Fraction` rather than
float division. It runs once, costs nothing measurable, and removes the last place where
rounding could enter -- in particular the ``E[x^2] - E[x]^2`` subtraction, which is the
classic cancellation trap in this calculation.

Scaling convention
------------------
``PIXEL_SCALE`` is 255, matching ``src.transforms.ToTensor``, which divides by a fixed 255
rather than a per-image maximum. Statistics computed here are therefore directly usable as
``Normalize`` arguments without any further conversion.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from .utils import IMAGE_CHANNELS, IMAGE_EXTENSION, IMAGE_SIZE

# The divisor ToTensor applies. Kept as an int so it can take part in exact arithmetic.
PIXEL_SCALE = 255

# Channel order of a PIL "RGB" image, recorded in the artifact so a reader never has to
# infer it from the numbers.
CHANNEL_ORDER: tuple[str, ...] = ("R", "G", "B")

# A variance that comes out below this is a bug, not rounding: the derivation is exact
# rational arithmetic, so the only way to go negative is inconsistent accumulators.
VARIANCE_TOLERANCE = Fraction(0)


class ImageFormatError(ValueError):
    """Raised when an image or array is not the 96x96 RGB uint8 this project expects.

    A dedicated type so a caller can tell a malformed input apart from a programming
    error, and so the offending file can be named. Phase 1 verified all 277,483 images are
    96x96 RGB, meaning this firing indicates the data on disk has changed.
    """


def load_rgb_array(path: Path | str) -> np.ndarray:
    """Decode one image to an ``(H, W, 3)`` uint8 array, refusing anything else.

    The mode is checked *before* any conversion. ``Image.convert("RGB")`` would happily
    widen a grayscale or palette image into three identical channels, which is exactly the
    kind of silent substitution that would corrupt a statistic without leaving a trace.
    """
    path = Path(path)
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ImageFormatError(f"Expected an RGB image, got mode {image.mode!r}: {path}")
        image.load()
        array = np.asarray(image)

    if array.dtype != np.uint8:
        raise ImageFormatError(f"Expected uint8 pixels, got {array.dtype}: {path}")
    if array.shape != (IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS):
        raise ImageFormatError(
            f"Expected shape {(IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS)}, "
            f"got {array.shape}: {path}"
        )
    return array


def image_path_for(image_id: str, image_dir: Path, extension: str = IMAGE_EXTENSION) -> Path:
    return image_dir / f"{image_id}{extension}"


@dataclass(frozen=True)
class ChannelStats:
    """Finished statistics, carrying the exact integers they were derived from.

    The raw sums are part of the result rather than an implementation detail. They let a
    reviewer recompute the mean and std independently, and they let two partial scans be
    checked against a full one by addition alone.
    """

    image_count: int
    height: int
    width: int
    channels: int
    sums: tuple[int, ...]
    squared_sums: tuple[int, ...]

    @property
    def pixels_per_channel(self) -> int:
        return self.image_count * self.height * self.width

    def _exact_moments(self) -> tuple[list[Fraction], list[Fraction]]:
        """Return per-channel ``(E[x], E[x^2])`` on the ``/255`` scale, exactly."""
        n = self.pixels_per_channel
        if n == 0:
            raise ValueError("Cannot derive statistics from zero pixels")
        means = [Fraction(int(s), n * PIXEL_SCALE) for s in self.sums]
        second = [Fraction(int(q), n * PIXEL_SCALE**2) for q in self.squared_sums]
        return means, second

    def exact_variance(self) -> list[Fraction]:
        means, second = self._exact_moments()
        variances = [e2 - m * m for m, e2 in zip(means, second)]
        for index, variance in enumerate(variances):
            if variance < VARIANCE_TOLERANCE:
                raise ValueError(
                    f"Channel {CHANNEL_ORDER[index]} produced a negative variance "
                    f"({float(variance)!r}); the accumulators are inconsistent."
                )
        return variances

    def mean(self) -> tuple[float, ...]:
        means, _ = self._exact_moments()
        return tuple(self._finite(float(m), "mean") for m in means)

    def variance(self) -> tuple[float, ...]:
        return tuple(self._finite(float(v), "variance") for v in self.exact_variance())

    def std(self) -> tuple[float, ...]:
        """Population standard deviation, ``ddof=0``.

        Population rather than sample because every pixel of the training split is
        present: this is the whole population being normalised, not a sample drawn from a
        larger one. With n above 1.6e9 the two differ by less than one part in 1e9 anyway,
        but the definition is recorded so nobody has to guess.
        """
        return tuple(self._finite(float(v) ** 0.5, "std") for v in self.exact_variance())

    @staticmethod
    def _finite(value: float, label: str) -> float:
        if not np.isfinite(value):
            raise ValueError(f"Computed a non-finite {label}: {value!r}")
        return value


class ChannelStatsAccumulator:
    """Streams uint8 image arrays into exact per-channel sums and squared sums.

    Successive :meth:`update` calls simply add, so feeding the same images as one batch or
    as any number of smaller ones produces bit-identical output. That property is what
    allows the caller to choose a chunk size for memory reasons without affecting the
    result.
    """

    def __init__(
        self,
        *,
        channels: int = IMAGE_CHANNELS,
        height: int = IMAGE_SIZE,
        width: int = IMAGE_SIZE,
    ) -> None:
        self.channels = int(channels)
        self.height = int(height)
        self.width = int(width)
        self._sums = np.zeros(self.channels, dtype=np.uint64)
        self._squared_sums = np.zeros(self.channels, dtype=np.uint64)
        self._image_count = 0

    @property
    def image_count(self) -> int:
        return self._image_count

    def _as_batch(self, images: np.ndarray) -> np.ndarray:
        if not isinstance(images, np.ndarray):
            raise ImageFormatError(f"Expected a numpy array, got {type(images).__name__}")
        if images.dtype != np.uint8:
            raise ImageFormatError(f"Expected uint8 pixels, got {images.dtype}")
        if images.ndim == 3:
            images = images[np.newaxis, ...]
        elif images.ndim != 4:
            raise ImageFormatError(
                f"Expected an (H, W, C) image or an (N, H, W, C) batch, got ndim {images.ndim}"
            )
        expected = (self.height, self.width, self.channels)
        if images.shape[1:] != expected:
            raise ImageFormatError(
                f"Expected each image to be {expected}, got {tuple(images.shape[1:])}"
            )
        return images

    def update(self, images: np.ndarray) -> int:
        """Accumulate one image or a batch. Returns how many images were consumed."""
        batch = self._as_batch(images)

        # Widen first, square second. In uint8 the square of anything above 15 wraps.
        wide = batch.astype(np.uint64)
        self._sums += wide.sum(axis=(0, 1, 2), dtype=np.uint64)
        self._squared_sums += (wide * wide).sum(axis=(0, 1, 2), dtype=np.uint64)

        self._image_count += int(batch.shape[0])
        return int(batch.shape[0])

    def result(self) -> ChannelStats:
        return ChannelStats(
            image_count=self._image_count,
            height=self.height,
            width=self.width,
            channels=self.channels,
            sums=tuple(int(v) for v in self._sums),
            squared_sums=tuple(int(v) for v in self._squared_sums),
        )
