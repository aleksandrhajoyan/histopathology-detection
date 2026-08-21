"""Image transform pipelines for training and validation.

Implemented directly on torch tensors rather than via ``torchvision.transforms``.
torchvision is installed (it is pinned in requirements.txt for the pretrained backbones
planned in a later phase), but the operations needed here — scale, flip, 90-degree
rotation, normalise — are a handful of exact tensor ops. Writing them out keeps the
augmentation set explicit and auditable in one file, and insulates the pipeline from
changes in torchvision's transform API across versions. Nothing is lost numerically:
none of these operations interpolate.

Resolution policy: the full 96x96 patch is preserved
----------------------------------------------------
The competition defines the label by the central 32x32 region, which invites cropping to
32x32. We deliberately do not. Phase 1 measured that class signal is spread across the
whole patch: positives are globally darker than negatives (mean 160.07 vs 167.48) and
negatives contain a large low-texture population that positives lack. Discarding the
88.9% of the patch outside the centre would throw that context away. Equally, we do not
upscale to 224x224 for ImageNet backbones in this phase: it would multiply compute by
roughly 5.4x per image and invent no new information. Both alternatives are worth testing
later as controlled experiments, which is exactly why the baseline keeps the native
resolution.

Why train and validation transforms differ
------------------------------------------
Training transforms are stochastic: they synthesise plausible variants of each patch so
the model sees a broader input distribution and memorises less. Validation transforms are
deterministic, because a metric has to be a property of the model alone. If validation
inputs were randomised, the same model would score differently on consecutive runs and
epoch-to-epoch comparisons (and early stopping) would be measuring noise.

Why these particular augmentations
----------------------------------
Histopathology patches have no canonical orientation: a slide can be placed on the
scanner any way round, and a tumour cell is a tumour cell upside down. Horizontal flip,
vertical flip, and rotation by multiples of 90 degrees together generate the dihedral
group of the square (8 distinct orientations), which is exactly the symmetry the data
actually has. All three are lossless: no interpolation, no resampling, no cropping, and
no pixel value ever changes. Colour, blur, and crop-based augmentations are intentionally
absent here; stain colour is biologically meaningful, so those need to be justified by
experiment rather than assumed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image

# --------------------------------------------------------------------------------------
# Normalisation: single source of truth
# --------------------------------------------------------------------------------------
# Defined in exactly one place so the statistics can be changed without touching the
# Dataset or any notebook. ImageNet values are the default because the first planned
# backbone is ImageNet-pretrained, and matching the pretraining distribution matters more
# than matching this dataset's own statistics when the encoder weights are reused.

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Identity normalisation: leaves tensors in [0, 1]. Useful for a from-scratch CNN.
UNIT_MEAN: tuple[float, float, float] = (0.0, 0.0, 0.0)
UNIT_STD: tuple[float, float, float] = (1.0, 1.0, 1.0)

# Measured statistics of this dataset, transcribed from data/train_normalization_stats.json
# and checked against it by scripts/verify_normalization_stats.py.
#
# Scope, which is the part that matters scientifically: they were estimated over the 176,020
# images of the FIXED TRAINING SPLIT only -- 1,622,200,320 pixels per channel. Validation
# images and the Kaggle test set took no part in the estimate. Normalisation statistics are
# fitted parameters, so estimating them over the full dataset would let validation pixels
# influence the transform applied during training. Applying the frozen result to the
# validation transform as well is correct and is not leakage: the estimator saw only
# training pixels, which is what deployment does too.
#
# std is the POPULATION standard deviation (ddof=0), derived from exact uint64 sums and
# squared sums in rational arithmetic, so no summation-order or cancellation error enters.
# Both are on the /255 scale, matching ToTensor below, so they need no conversion.
#
# These differ substantially from IMAGENET_MEAN/STD above. Whether that difference matters
# for a from-scratch model is the question Phase 4 exists to answer; it is not assumed.
HISTOPATHOLOGY_TRAIN_MEAN: tuple[float, float, float] = (
    0.7024460239166962,
    0.5461419992598114,
    0.696436132758011,
)
HISTOPATHOLOGY_TRAIN_STD: tuple[float, float, float] = (
    0.2388996638676132,
    0.28211615740727636,
    0.216240679534569,
)

NORMALIZATION_PRESETS: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
    "unit": (UNIT_MEAN, UNIT_STD),
    "histopathology_train": (HISTOPATHOLOGY_TRAIN_MEAN, HISTOPATHOLOGY_TRAIN_STD),
}

DEFAULT_NORMALIZATION = "imagenet"


def resolve_normalization(
    normalization: str | tuple[Sequence[float], Sequence[float]] | None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Turn a preset name (or an explicit (mean, std) pair) into concrete statistics."""
    if normalization is None:
        normalization = DEFAULT_NORMALIZATION
    if isinstance(normalization, str):
        if normalization not in NORMALIZATION_PRESETS:
            raise KeyError(
                f"Unknown normalization preset {normalization!r}. "
                f"Available: {sorted(NORMALIZATION_PRESETS)}"
            )
        return NORMALIZATION_PRESETS[normalization]
    mean, std = normalization
    return tuple(float(v) for v in mean), tuple(float(v) for v in std)


# --------------------------------------------------------------------------------------
# Transform primitives
# --------------------------------------------------------------------------------------


class Compose:
    """Apply a sequence of callables in order."""

    def __init__(self, transforms: Sequence[object]) -> None:
        self.transforms = list(transforms)

    def __call__(self, x):
        for transform in self.transforms:
            x = transform(x)
        return x

    def __repr__(self) -> str:
        inner = ", ".join(repr(t) for t in self.transforms)
        return f"Compose([{inner}])"


class ToTensor:
    """Convert a PIL RGB image to a float32 CHW tensor scaled to [0, 1].

    Phase 1 confirmed every image is 96x96 RGB uint8 with values spanning [0, 255], so
    the divisor is a fixed 255 rather than a per-image maximum. Per-image scaling would
    stretch the contrast of individual patches and destroy the comparability of
    intensities across the dataset, which is itself a class-correlated signal.
    """

    def __call__(self, image: Image.Image) -> torch.Tensor:
        # np.array copies, so the tensor owns writable memory.
        array = np.array(image, dtype=np.uint8)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(f"Expected an HxWx3 RGB image, got array shape {array.shape}")
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        return tensor.to(dtype=torch.float32).div_(255.0)

    def __repr__(self) -> str:
        return "ToTensor()"


class Normalize:
    """Apply ``(x - mean) / std`` per channel."""

    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        self.mean = tuple(float(v) for v in mean)
        self.std = tuple(float(v) for v in std)
        if any(s == 0 for s in self.std):
            raise ValueError("Normalisation std must be non-zero")
        self._mean = torch.tensor(self.mean, dtype=torch.float32).view(-1, 1, 1)
        self._std = torch.tensor(self.std, dtype=torch.float32).view(-1, 1, 1)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return (tensor - self._mean) / self._std

    def __repr__(self) -> str:
        return f"Normalize(mean={self.mean}, std={self.std})"


class RandomHorizontalFlip:
    """Mirror left-right with probability ``p``."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = float(p)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        # torch's global RNG is re-seeded per DataLoader worker, so this stays
        # reproducible and uncorrelated across workers.
        if torch.rand(()).item() < self.p:
            return torch.flip(tensor, dims=[-1])
        return tensor

    def __repr__(self) -> str:
        return f"RandomHorizontalFlip(p={self.p})"


class RandomVerticalFlip:
    """Mirror top-bottom with probability ``p``."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = float(p)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(()).item() < self.p:
            return torch.flip(tensor, dims=[-2])
        return tensor

    def __repr__(self) -> str:
        return f"RandomVerticalFlip(p={self.p})"


class RandomRotation90:
    """Rotate by 0, 90, 180, or 270 degrees, chosen uniformly.

    Exact rotation by whole multiples of 90 degrees only: it is a pure index permutation,
    so no interpolation blur and no border padding is introduced. Arbitrary-angle
    rotation would require both.
    """

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        k = int(torch.randint(0, 4, ()).item())
        if k == 0:
            return tensor
        return torch.rot90(tensor, k, dims=(-2, -1)).contiguous()

    def __repr__(self) -> str:
        return "RandomRotation90()"


# --------------------------------------------------------------------------------------
# Pipeline builders
# --------------------------------------------------------------------------------------


def build_train_transform(
    normalization: str | tuple[Sequence[float], Sequence[float]] | None = None,
    *,
    horizontal_flip_p: float = 0.5,
    vertical_flip_p: float = 0.5,
    rotate90: bool = True,
) -> Compose:
    """Stochastic pipeline: PIL RGB -> augmented, normalised float32 CHW tensor.

    Geometric augmentation is applied after ``ToTensor`` and before ``Normalize``.
    Ordering is irrelevant to the result here (flips and 90-degree rotations only permute
    pixel positions, and normalisation is per channel), but doing it on tensors keeps
    every operation in one library.
    """
    mean, std = resolve_normalization(normalization)
    steps: list[object] = [ToTensor()]
    if horizontal_flip_p > 0:
        steps.append(RandomHorizontalFlip(horizontal_flip_p))
    if vertical_flip_p > 0:
        steps.append(RandomVerticalFlip(vertical_flip_p))
    if rotate90:
        steps.append(RandomRotation90())
    steps.append(Normalize(mean, std))
    return Compose(steps)


def build_val_transform(
    normalization: str | tuple[Sequence[float], Sequence[float]] | None = None,
) -> Compose:
    """Deterministic pipeline: PIL RGB -> normalised float32 CHW tensor, 96x96 preserved.

    Used for validation, and later for test-time inference, so that a prediction depends
    only on the image and the weights.
    """
    mean, std = resolve_normalization(normalization)
    return Compose([ToTensor(), Normalize(mean, std)])
