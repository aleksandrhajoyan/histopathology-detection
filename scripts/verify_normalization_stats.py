"""Verify the normalization statistics, the frozen preset built from them, and the
transform pipeline that consumes it.

Reads no image. The heaviest input is the 2,679-byte committed artifact
``data/train_normalization_stats.json``; everything else is synthetic pixels. No dataset
scan, no GPU, no training, no checkpoint. It runs in milliseconds and is the gate that must
pass before Phase 4 is allowed to train.

Part 1 -- the accumulator arithmetic (synthetic)
-----------------------------------------------
Proves the arithmetic before a full scan is spent on it, because a silent error in the
accumulator would produce a plausible-looking mean and a wrong std, and nothing downstream
would catch it.

- exact sums and squared sums against values worked out by hand;
- mean and population std against the closed form on a known array;
- channel order, using an array whose three channels are deliberately different, so an
  R/B swap cannot pass;
- chunked accumulation against a single batch, since the caller is free to choose a chunk
  size and must not be able to change the answer by doing so;
- squaring after the widening cast, using pixel value 255 where a uint8 square would wrap
  to 1 instead of 65,025;
- loud failure on wrong dtype, wrong rank, wrong channel count, and wrong resolution.

Part 2 -- the measured artifact
-------------------------------
The scan is not rerun. Instead the artifact is re-derived from the raw integers it carries:
mean and population std are recomputed from ``raw_channel_sums`` and
``raw_channel_squared_sums`` in exact rational arithmetic and must reproduce the stored
floats bit for bit. That is what makes a hand-edited or truncated artifact detectable
without touching the 176,020 images again. Scope is checked too -- ``partial: false``, the
image count, and the pixel count -- because a debug run over a subset would otherwise be
indistinguishable from the canonical measurement by its numbers alone.

Part 3 -- preset and pipeline
-----------------------------
The preset is a transcription, and a transcription is exactly the kind of thing that goes
wrong silently: a digit dropped from one std would leave a pipeline that still runs and
still trains. So ``histopathology_train`` is compared to the artifact for exact float
equality, the incumbent ``imagenet`` and ``unit`` presets are asserted unchanged, and the
train and validation builders are shown to resolve the *same* frozen statistics -- if they
diverged, the validation metric would be measuring a different input distribution than the
one trained on. Transform ordering and the D4 augmentation policy are checked in the same
pass, since Phase 4 claims normalisation is its only moving part.

    .\\.venv\\Scripts\\python.exe scripts\\verify_normalization_stats.py
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from src.normalization_stats import (  # noqa: E402
    CHANNEL_ORDER,
    PIXEL_SCALE,
    ChannelStats,
    ChannelStatsAccumulator,
    ImageFormatError,
)
from src.transforms import (  # noqa: E402
    DEFAULT_NORMALIZATION,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NORMALIZATION_PRESETS,
    UNIT_MEAN,
    UNIT_STD,
    Normalize,
    RandomHorizontalFlip,
    RandomRotation90,
    RandomVerticalFlip,
    ToTensor,
    build_train_transform,
    build_val_transform,
    resolve_normalization,
)
from src.utils import IMAGE_CHANNELS, IMAGE_SIZE, get_paths  # noqa: E402

# The preset this experiment introduces. Named once so a rename cannot half-land.
PRESET_NAME = "histopathology_train"

ARTIFACT_NAME = "train_normalization_stats.json"

# Scope of the canonical measurement, restated here rather than read from the artifact:
# a file that claims its own expectations cannot fail this check.
EXPECTED_IMAGE_COUNT = 176_020
EXPECTED_PIXELS_PER_CHANNEL = 1_622_200_320

# Bytes of the artifact as measured and independently reproduced. Pins the exact file, not
# merely a file with plausible contents.
EXPECTED_ARTIFACT_SHA256 = "dafd2c1a475ba8b200d71ec3890164bbafec940cf1982fca02e7b7913f061008"

# The D4 policy build_train_transform implements by default: three lossless operations
# generating the 8 orientations of the square.
EXPECTED_TRAIN_STEPS = (
    ToTensor,
    RandomHorizontalFlip,
    RandomVerticalFlip,
    RandomRotation90,
    Normalize,
)
EXPECTED_VAL_STEPS = (ToTensor, Normalize)
D4_ORIENTATIONS = 8

failures: list[str] = []
passes: list[str] = []


def section(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def check(name: str, passed: bool, detail: str = "") -> None:
    print(f"  {'PASS' if passed else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    (passes if passed else failures).append(name)


def accumulate(images: np.ndarray, *, height: int, width: int, chunk: int | None = None):
    accumulator = ChannelStatsAccumulator(
        channels=IMAGE_CHANNELS, height=height, width=width
    )
    if chunk is None:
        accumulator.update(images)
    else:
        for start in range(0, len(images), chunk):
            accumulator.update(images[start : start + chunk])
    return accumulator.result()


def check_known_small_array() -> None:
    section("EXACT SUMS ON A HAND-COMPUTED ARRAY")

    # One 2x2 image. Every channel is constant across pixels, so the arithmetic is
    # trivial to state independently: sum = 4 * v, sumsq = 4 * v^2.
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[..., 0] = 10
    image[..., 1] = 20
    image[..., 2] = 30

    stats = accumulate(image, height=2, width=2)

    check("image count", stats.image_count == 1, str(stats.image_count))
    check("pixels per channel", stats.pixels_per_channel == 4, str(stats.pixels_per_channel))
    check(
        "channel sums are exact",
        stats.sums == (40, 80, 120),
        f"{stats.sums} vs (40, 80, 120)",
    )
    check(
        "channel squared sums are exact",
        stats.squared_sums == (400, 1600, 3600),
        f"{stats.squared_sums} vs (400, 1600, 3600)",
    )
    check(
        "mean equals v/255 per channel",
        stats.mean() == (10 / 255, 20 / 255, 30 / 255),
        str(stats.mean()),
    )
    check(
        "a constant channel has exactly zero variance",
        stats.exact_variance() == [Fraction(0), Fraction(0), Fraction(0)],
        "all three channels constant",
    )


def check_known_std() -> None:
    section("MEAN AND POPULATION STD AGAINST THE CLOSED FORM")

    # Values 0..3 in R. Population variance of {0,1,2,3} is 1.25 exactly, std = 1.11803...
    # G is a two-value channel with population variance 1.0; B is constant.
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[..., 0] = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    image[..., 1] = np.array([[4, 6], [4, 6]], dtype=np.uint8)
    image[..., 2] = 7

    stats = accumulate(image, height=2, width=2)

    expected_mean = (1.5 / PIXEL_SCALE, 5.0 / PIXEL_SCALE, 7.0 / PIXEL_SCALE)
    expected_std = (
        math.sqrt(1.25) / PIXEL_SCALE,
        math.sqrt(1.0) / PIXEL_SCALE,
        0.0,
    )

    check(
        "mean matches the closed form",
        all(
            math.isclose(a, b, rel_tol=0, abs_tol=1e-18)
            for a, b in zip(stats.mean(), expected_mean)
        ),
        str(stats.mean()),
    )
    check(
        "population std (ddof=0) matches the closed form",
        all(
            math.isclose(a, b, rel_tol=1e-15, abs_tol=1e-18)
            for a, b in zip(stats.std(), expected_std)
        ),
        str(stats.std()),
    )

    # Independent confirmation from numpy, which defaults to ddof=0.
    reference = image.astype(np.float64).reshape(-1, 3) / PIXEL_SCALE
    check(
        "agrees with numpy std(ddof=0)",
        np.allclose(np.asarray(stats.std()), reference.std(axis=0, ddof=0), rtol=1e-12, atol=0),
        str(tuple(reference.std(axis=0, ddof=0))),
    )
    check(
        "differs from the ddof=1 sample std, so the definition is not accidental",
        not np.allclose(np.asarray(stats.std()), reference.std(axis=0, ddof=1)),
        f"ddof=1 would be {tuple(reference.std(axis=0, ddof=1))}",
    )


def check_channel_order() -> None:
    section("CHANNEL ORDER")

    # Three deliberately distinct channels: any transposition or reversal changes the
    # result, so this cannot pass with R and B swapped.
    image = np.zeros((1, 3, 3), dtype=np.uint8)
    image[..., 0] = 1
    image[..., 1] = 2
    image[..., 2] = 4

    stats = accumulate(image, height=1, width=3)

    check("channel order constant is R, G, B", CHANNEL_ORDER == ("R", "G", "B"), str(CHANNEL_ORDER))
    check(
        "sums follow the array's channel axis in order",
        stats.sums == (3, 6, 12),
        f"{stats.sums} vs (3, 6, 12)",
    )
    check(
        "a reversed-channel image does not produce the same sums",
        accumulate(image[..., ::-1].copy(), height=1, width=3).sums == (12, 6, 3),
        "reversal detected",
    )


def check_batch_combination() -> None:
    section("CHUNKED ACCUMULATION EQUALS A SINGLE BATCH")

    rng = np.random.default_rng(42)
    images = rng.integers(0, 256, size=(37, 4, 5, 3), dtype=np.uint8)

    single = accumulate(images, height=4, width=5)
    for chunk in (1, 2, 8, 36, 37, 100):
        chunked = accumulate(images, height=4, width=5, chunk=chunk)
        check(
            f"chunk size {chunk} gives an identical result",
            chunked == single,
            f"sums {chunked.sums}",
        )

    # And the exact integers agree with an independent float-free numpy reduction.
    reference_sums = tuple(int(v) for v in images.astype(np.uint64).sum(axis=(0, 1, 2)))
    wide = images.astype(np.uint64)
    reference_sq = tuple(int(v) for v in (wide * wide).sum(axis=(0, 1, 2)))
    check("sums match an independent numpy reduction", single.sums == reference_sums)
    check("squared sums match an independent numpy reduction", single.squared_sums == reference_sq)


def check_no_uint8_overflow() -> None:
    section("SQUARING HAPPENS AFTER THE WIDENING CAST")

    # 255 is the value that exposes the bug: in uint8, 255*255 wraps to 1.
    image = np.full((1, 1, 3), 255, dtype=np.uint8)
    stats = accumulate(image, height=1, width=1)

    check("sum is 255 per channel", stats.sums == (255, 255, 255), str(stats.sums))
    check(
        "squared sum is 65,025 per channel, not the uint8 wrap of 1",
        stats.squared_sums == (65_025, 65_025, 65_025),
        str(stats.squared_sums),
    )
    check(
        "a saturated constant image still yields exactly zero variance",
        stats.exact_variance() == [Fraction(0), Fraction(0), Fraction(0)],
        "no cancellation error at the top of the range",
    )
    check(
        "mean of a saturated image is exactly 1.0",
        stats.mean() == (1.0, 1.0, 1.0),
        str(stats.mean()),
    )

    # A large volume of maximal pixels, to show the uint64 accumulator is nowhere near
    # its ceiling at the scale this project uses.
    big = np.full((512, IMAGE_SIZE, IMAGE_SIZE, 3), 255, dtype=np.uint8)
    big_stats = accumulate(big, height=IMAGE_SIZE, width=IMAGE_SIZE)
    expected_sq = 512 * IMAGE_SIZE * IMAGE_SIZE * 255**2
    check(
        "512 saturated 96x96 images accumulate exactly",
        big_stats.squared_sums == (expected_sq,) * 3,
        f"{expected_sq:,} per channel",
    )


def check_malformed_inputs() -> None:
    section("MALFORMED INPUTS FAIL LOUDLY")

    cases = {
        "float32 pixels rejected": np.zeros((2, 2, 3), dtype=np.float32),
        "int16 pixels rejected": np.zeros((2, 2, 3), dtype=np.int16),
        "2-D grayscale rejected": np.zeros((2, 2), dtype=np.uint8),
        "5-D input rejected": np.zeros((1, 1, 2, 2, 3), dtype=np.uint8),
        "1-channel image rejected": np.zeros((2, 2, 1), dtype=np.uint8),
        "4-channel RGBA rejected": np.zeros((2, 2, 4), dtype=np.uint8),
        "wrong height rejected": np.zeros((3, 2, 3), dtype=np.uint8),
        "wrong width rejected": np.zeros((2, 5, 3), dtype=np.uint8),
    }
    for name, array in cases.items():
        accumulator = ChannelStatsAccumulator(channels=3, height=2, width=2)
        try:
            accumulator.update(array)
        except ImageFormatError as error:
            check(name, True, str(error)[:70])
        else:
            check(name, False, "no exception raised")

    accumulator = ChannelStatsAccumulator(channels=3, height=2, width=2)
    try:
        accumulator.update([[0, 0, 0]])  # type: ignore[arg-type]
    except ImageFormatError as error:
        check("a non-array input is rejected", True, str(error)[:70])
    else:
        check("a non-array input is rejected", False, "no exception raised")

    empty = ChannelStatsAccumulator(channels=3, height=2, width=2).result()
    try:
        empty.mean()
    except ValueError as error:
        check("zero pixels cannot yield a mean", True, str(error)[:70])
    else:
        check("zero pixels cannot yield a mean", False, "no exception raised")


# --------------------------------------------------------------------------------------
# Part 2: the measured artifact
# --------------------------------------------------------------------------------------


def load_artifact(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_artifact_scope(path: Path, artifact: dict) -> None:
    section("ARTIFACT IS THE CANONICAL, TRAIN-ONLY MEASUREMENT")

    check("artifact exists", path.is_file(), str(path))
    check(
        "artifact is canonical, not a --limit debug run",
        artifact.get("partial") is False,
        f"partial={artifact.get('partial')!r}",
    )
    check(
        f"image count is {EXPECTED_IMAGE_COUNT:,}",
        artifact.get("image_count") == EXPECTED_IMAGE_COUNT,
        f"{artifact.get('image_count')!r}",
    )
    check(
        "every requested id was actually scanned",
        artifact.get("requested_image_count") == artifact.get("image_count"),
        f"requested {artifact.get('requested_image_count')!r}",
    )
    check(
        f"pixels per channel is {EXPECTED_PIXELS_PER_CHANNEL:,}",
        artifact.get("pixels_per_channel") == EXPECTED_PIXELS_PER_CHANNEL,
        f"{artifact.get('pixels_per_channel')!r}",
    )
    check(
        "pixel count equals image_count x height x width",
        artifact.get("pixels_per_channel")
        == artifact.get("image_count", 0) * artifact.get("height", 0) * artifact.get("width", 0),
        f"{artifact.get('height')}x{artifact.get('width')}",
    )
    check(
        "geometry is 96x96x3",
        (artifact.get("height"), artifact.get("width"), artifact.get("channels"))
        == (IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS),
        f"{artifact.get('height')}x{artifact.get('width')}x{artifact.get('channels')}",
    )
    check(
        "channel order is R, G, B",
        tuple(artifact.get("channel_order", ())) == CHANNEL_ORDER,
        str(artifact.get("channel_order")),
    )
    check(
        "scaling divisor is 255, matching ToTensor",
        artifact.get("scaling", {}).get("divisor") == PIXEL_SCALE
        and artifact.get("scaling", {}).get("matches") == "src.transforms.ToTensor",
        str(artifact.get("scaling")),
    )
    check(
        "std is documented as the population std (ddof=0)",
        artifact.get("std_definition") == "population standard deviation, ddof=0",
        str(artifact.get("std_definition")),
    )

    # Leakage control, as recorded by the scan: the id list is the fixed training split and
    # the validation half is accounted for separately, never merged in.
    provenance = artifact.get("provenance", {})
    check(
        "ids came from train_split.csv",
        provenance.get("id_source_file") == "train_split.csv",
        str(provenance.get("id_source_file")),
    )
    check(
        "split provenance is the fixed 176,020 / 44,005 split at seed 42",
        (
            provenance.get("split_train_samples"),
            provenance.get("split_validation_samples"),
            provenance.get("split_seed"),
        )
        == (176_020, 44_005, 42),
        f"{provenance.get('split_train_samples')}/{provenance.get('split_validation_samples')}"
        f" seed {provenance.get('split_seed')}",
    )
    check(
        "the scanned count equals the split's train half, so no validation image entered",
        artifact.get("image_count") == provenance.get("split_train_samples"),
        f"{artifact.get('image_count')} == {provenance.get('split_train_samples')}",
    )

    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest == EXPECTED_ARTIFACT_SHA256:
        check("artifact bytes match the measured SHA-256", True, f"{digest[:8]}...{digest[-8:]}")
    else:
        # git may translate LF to CRLF on checkout depending on core.autocrlf, which changes
        # the bytes without changing the measurement. Accept that one specific difference,
        # and say so, rather than either failing spuriously or hiding a real edit.
        normalized = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
        check(
            "artifact bytes match the measured SHA-256",
            normalized == EXPECTED_ARTIFACT_SHA256,
            f"got {digest[:8]}...; matches only after CRLF normalisation"
            if normalized == EXPECTED_ARTIFACT_SHA256
            else f"got {digest}",
        )


def check_artifact_arithmetic(artifact: dict) -> None:
    section("STORED MEAN AND STD ARE REPRODUCED FROM THE RAW INTEGERS")

    sums = tuple(int(v) for v in artifact["raw_channel_sums"])
    squared_sums = tuple(int(v) for v in artifact["raw_channel_squared_sums"])
    n = int(artifact["pixels_per_channel"])

    stored_mean = tuple(float(v) for v in artifact["mean"])
    stored_std = tuple(float(v) for v in artifact["std"])
    stored_variance = tuple(float(v) for v in artifact["variance"])

    # Path 1: the library's own derivation, rebuilt from the integers in the file.
    stats = ChannelStats(
        image_count=int(artifact["image_count"]),
        height=int(artifact["height"]),
        width=int(artifact["width"]),
        channels=int(artifact["channels"]),
        sums=sums,
        squared_sums=squared_sums,
    )
    check(
        "rebuilt ChannelStats reports the same pixel count",
        stats.pixels_per_channel == n,
        f"{stats.pixels_per_channel:,}",
    )
    check(
        "raw sums reproduce the stored mean exactly",
        stats.mean() == stored_mean,
        str(stats.mean()),
    )
    check(
        "raw squared sums reproduce the stored std exactly",
        stats.std() == stored_std,
        str(stats.std()),
    )
    check(
        "raw squared sums reproduce the stored variance exactly",
        stats.variance() == stored_variance,
        str(stats.variance()),
    )

    # Path 2: the same numbers derived here, from the definitions, without the library.
    # Exact rational arithmetic, so this is a genuine second opinion rather than a rerun.
    independent_mean = []
    independent_std = []
    for total, square_total in zip(sums, squared_sums):
        mean = Fraction(total, n * PIXEL_SCALE)
        variance = Fraction(square_total, n * PIXEL_SCALE**2) - mean * mean
        independent_mean.append(float(mean))
        independent_std.append(math.sqrt(float(variance)))
    check(
        "an independent Fraction derivation gives the same mean",
        tuple(independent_mean) == stored_mean,
        str(tuple(independent_mean)),
    )
    check(
        "an independent Fraction derivation gives the same std",
        tuple(independent_std) == stored_std,
        str(tuple(independent_std)),
    )

    check(
        "every variance is strictly positive, so no channel is constant",
        all(v > 0 for v in stored_variance),
        str(stored_variance),
    )
    check(
        "std squared agrees with the recorded variance",
        all(
            math.isclose(s * s, v, rel_tol=1e-12, abs_tol=0.0)
            for s, v in zip(stored_std, stored_variance)
        ),
        str(tuple(s * s for s in stored_std)),
    )
    check(
        "every mean lies in [0, 1], consistent with the /255 scale",
        all(0.0 <= m <= 1.0 for m in stored_mean),
        str(stored_mean),
    )
    check(
        "the integer sums are consistent with the means to within one ulp of rounding",
        all(
            round(m * n * PIXEL_SCALE) == total for m, total in zip(stored_mean, sums)
        ),
        "sum == round(mean * N * 255)",
    )


# --------------------------------------------------------------------------------------
# Part 3: preset and pipeline
# --------------------------------------------------------------------------------------


def check_preset_matches_artifact(artifact: dict) -> None:
    section("THE PRESET IS AN EXACT TRANSCRIPTION OF THE ARTIFACT")

    check(
        f"{PRESET_NAME!r} exists as a preset",
        PRESET_NAME in NORMALIZATION_PRESETS,
        f"available: {sorted(NORMALIZATION_PRESETS)}",
    )
    if PRESET_NAME not in NORMALIZATION_PRESETS:
        return

    mean, std = NORMALIZATION_PRESETS[PRESET_NAME]
    artifact_mean = tuple(float(v) for v in artifact["mean"])
    artifact_std = tuple(float(v) for v in artifact["std"])

    check(
        "preset mean equals the measured mean, bit for bit",
        mean == artifact_mean,
        f"{mean} vs {artifact_mean}",
    )
    check(
        "preset std equals the measured std, bit for bit",
        std == artifact_std,
        f"{std} vs {artifact_std}",
    )
    check(
        "resolve_normalization returns the same statistics by name",
        resolve_normalization(PRESET_NAME) == (artifact_mean, artifact_std),
        "resolved by preset name",
    )
    check(
        "the preset is three channels in R, G, B order",
        len(mean) == IMAGE_CHANNELS and len(std) == IMAGE_CHANNELS,
        f"{len(mean)} means, {len(std)} stds",
    )
    check(
        "no std is zero, so Normalize cannot divide by zero",
        all(s > 0 for s in std),
        str(std),
    )
    check(
        "the measured statistics differ from ImageNet's, so the experiment has a variable",
        mean != IMAGENET_MEAN and std != IMAGENET_STD,
        f"largest mean gap {max(abs(a - b) for a, b in zip(mean, IMAGENET_MEAN)):.4f}",
    )


def check_incumbent_presets_unchanged() -> None:
    section("THE INCUMBENT PRESETS ARE UNCHANGED")

    check(
        "imagenet mean is still (0.485, 0.456, 0.406)",
        IMAGENET_MEAN == (0.485, 0.456, 0.406),
        str(IMAGENET_MEAN),
    )
    check(
        "imagenet std is still (0.229, 0.224, 0.225)",
        IMAGENET_STD == (0.229, 0.224, 0.225),
        str(IMAGENET_STD),
    )
    check(
        "the imagenet preset still resolves to those values",
        resolve_normalization("imagenet") == ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "Experiments 1 and 2 remain reproducible",
    )
    check("unit mean is still all zeros", UNIT_MEAN == (0.0, 0.0, 0.0), str(UNIT_MEAN))
    check("unit std is still all ones", UNIT_STD == (1.0, 1.0, 1.0), str(UNIT_STD))
    check(
        "the unit preset is still the identity on a [0,1] tensor",
        resolve_normalization("unit") == ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        "unchanged",
    )
    check(
        "the default preset is still imagenet, so nothing silently switched",
        DEFAULT_NORMALIZATION == "imagenet",
        DEFAULT_NORMALIZATION,
    )
    check(
        "exactly three presets exist: no stray fourth was added",
        set(NORMALIZATION_PRESETS) == {"imagenet", "unit", PRESET_NAME},
        str(sorted(NORMALIZATION_PRESETS)),
    )
    try:
        resolve_normalization("does_not_exist")
    except KeyError:
        check(
            "an unknown preset name still raises rather than defaulting",
            True,
            "KeyError, not a silent fallback to imagenet",
        )
    else:
        check("an unknown preset name still raises rather than defaulting", False, "no exception")


def check_transform_builders(artifact: dict) -> None:
    section("TRAIN AND VALIDATION PIPELINES SHARE ONE FROZEN PRESET")

    expected_mean = tuple(float(v) for v in artifact["mean"])
    expected_std = tuple(float(v) for v in artifact["std"])

    train = build_train_transform(PRESET_NAME)
    val = build_val_transform(PRESET_NAME)

    check(
        "train pipeline order is ToTensor, hflip, vflip, rot90, Normalize",
        tuple(type(step) for step in train.transforms) == EXPECTED_TRAIN_STEPS,
        " -> ".join(type(step).__name__ for step in train.transforms),
    )
    check(
        "validation pipeline is ToTensor then Normalize, with no augmentation",
        tuple(type(step) for step in val.transforms) == EXPECTED_VAL_STEPS,
        " -> ".join(type(step).__name__ for step in val.transforms),
    )
    check(
        "D4 probabilities are still 0.5 / 0.5 with rot90 enabled",
        train.transforms[1].p == 0.5 and train.transforms[2].p == 0.5,
        f"hflip p={train.transforms[1].p}, vflip p={train.transforms[2].p}",
    )

    train_norm = train.transforms[-1]
    val_norm = val.transforms[-1]
    check(
        "the train pipeline normalises with the measured statistics",
        (train_norm.mean, train_norm.std) == (expected_mean, expected_std),
        repr(train_norm),
    )
    check(
        "the validation pipeline normalises with the measured statistics",
        (val_norm.mean, val_norm.std) == (expected_mean, expected_std),
        repr(val_norm),
    )
    check(
        "train and validation resolve the SAME frozen preset",
        (train_norm.mean, train_norm.std) == (val_norm.mean, val_norm.std),
        "a divergence here would make the metric measure a different distribution",
    )

    # End to end on synthetic pixels: the composed pipeline must equal the definition
    # (x/255 - mean) / std, not merely contain a Normalize that says so.
    rng = np.random.default_rng(0)
    array = rng.integers(0, 256, size=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    image = Image.fromarray(array, mode="RGB")

    reference = torch.from_numpy(array).permute(2, 0, 1).to(torch.float32).div(255.0)
    reference = (
        reference - torch.tensor(expected_mean, dtype=torch.float32).view(-1, 1, 1)
    ) / torch.tensor(expected_std, dtype=torch.float32).view(-1, 1, 1)

    produced = val(image)
    check(
        "the validation pipeline output equals (x/255 - mean) / std exactly",
        torch.equal(produced, reference),
        f"max |delta| = {float((produced - reference).abs().max()):.3e}",
    )
    check(
        "output is float32 [3, 96, 96]",
        produced.dtype == torch.float32 and tuple(produced.shape) == (3, IMAGE_SIZE, IMAGE_SIZE),
        f"{produced.dtype}, {tuple(produced.shape)}",
    )
    check(
        "the validation pipeline is deterministic across repeated calls",
        torch.equal(val(image), produced) and torch.equal(val(image), produced),
        "three calls, identical output",
    )

    # A patch whose pixels sit exactly at the measured mean must map to zero. This is the
    # one check that would catch a mean and std that are self-consistent but swapped.
    at_mean = np.stack(
        [np.full((IMAGE_SIZE, IMAGE_SIZE), round(m * 255)) for m in expected_mean], axis=-1
    ).astype(np.uint8)
    centred = val(Image.fromarray(at_mean, mode="RGB"))
    check(
        "a patch at the measured mean normalises to approximately zero",
        float(centred.abs().max()) < 0.01,
        f"max |z| = {float(centred.abs().max()):.5f}",
    )


def check_d4_policy_unchanged() -> None:
    section("D4 AUGMENTATION POLICY IS UNCHANGED AND STILL LOSSLESS")

    # Built with the identity preset so this measures the augmentation alone: any pixel
    # value that changes here is a change in the augmentation, not in normalisation.
    train = build_train_transform("unit")
    rng = np.random.default_rng(7)
    array = rng.integers(0, 256, size=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    image = Image.fromarray(array, mode="RGB")
    base = ToTensor()(image)
    reference_sorted = torch.sort(base.flatten()).values

    torch.manual_seed(42)
    orientations: set[bytes] = set()
    lossless = True
    shape_preserved = True
    for _ in range(256):
        out = train(image)
        shape_preserved = shape_preserved and out.shape == base.shape
        lossless = lossless and torch.equal(torch.sort(out.flatten()).values, reference_sorted)
        orientations.add(out.numpy().tobytes())

    check("augmented output keeps the [3, 96, 96] shape", shape_preserved, str(tuple(base.shape)))
    check(
        "every augmented sample is a permutation of the original pixels",
        lossless,
        "256 draws; no interpolation, padding, or value change",
    )
    check(
        "the augmentation generates exactly the 8 orientations of the square",
        len(orientations) == D4_ORIENTATIONS,
        f"{len(orientations)} distinct outputs over 256 seeded draws",
    )

    # The validation path must not be touched by any of this.
    val = build_val_transform("unit")
    check(
        "the validation pipeline applies no augmentation at all",
        torch.equal(val(image), base),
        "identity under the unit preset",
    )


def check_config_binding(config_path: Path, artifact: dict) -> None:
    section("THE CONFIGURED PRESET RESOLVES TO THE MEASURED STATISTICS")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    configured = config.get("data", {}).get("normalization")
    experiment = config.get("experiment", {}).get("name")
    print(f"  configs/config.yaml: experiment.name={experiment!r} "
          f"data.normalization={configured!r}")

    check(
        "the configured normalization names a preset that exists",
        configured in NORMALIZATION_PRESETS,
        f"{configured!r}",
    )
    if configured != PRESET_NAME:
        # Deliberately not a failure: this script must keep passing for a later experiment
        # that legitimately configures a different preset.
        print(f"  NOTE  the config selects {configured!r}, not {PRESET_NAME!r}; "
              "the artifact-to-preset checks above still applied")
        return
    check(
        "the configured preset resolves to the measured mean and std",
        resolve_normalization(configured)
        == (tuple(float(v) for v in artifact["mean"]), tuple(float(v) for v in artifact["std"])),
        "config -> preset -> artifact",
    )


def main() -> int:
    paths = get_paths(Path(__file__).parent)
    artifact_path = paths.data_dir / ARTIFACT_NAME

    print("=" * 78)
    print("NORMALIZATION VERIFICATION (synthetic pixels + the committed artifact)")
    print("=" * 78)
    print(f"  numpy {np.__version__}   torch {torch.__version__}")
    print(f"  artifact  : {artifact_path}")
    print("  no image is read, no model is built, no GPU is touched")

    check_known_small_array()
    check_known_std()
    check_channel_order()
    check_batch_combination()
    check_no_uint8_overflow()
    check_malformed_inputs()

    if not artifact_path.is_file():
        section("ARTIFACT IS THE CANONICAL, TRAIN-ONLY MEASUREMENT")
        check("artifact exists", False, str(artifact_path))
    else:
        artifact = load_artifact(artifact_path)
        check_artifact_scope(artifact_path, artifact)
        check_artifact_arithmetic(artifact)
        check_preset_matches_artifact(artifact)
        check_incumbent_presets_unchanged()
        check_transform_builders(artifact)
        check_d4_policy_unchanged()
        check_config_binding(paths.config_file, artifact)

    section("RESULT")
    total = len(passes) + len(failures)
    if failures:
        print(f"{len(failures)} of {total} check(s) FAILED:")
        for name in failures:
            print(f"  - {name}")
        return 1
    print(f"All {total} normalization checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
