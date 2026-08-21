"""Measure per-channel RGB statistics over the fixed TRAINING split only.

Phase 4 will test dataset-specific normalisation against ImageNet statistics. This script
produces the numbers that experiment would use, and it exists as a separate step because
those numbers are an input to a controlled comparison: they must be fixed, provenanced,
and reviewable before any training is configured.

Leakage control is the whole point
----------------------------------
Normalisation statistics are fitted parameters. Estimating them over the full dataset
would let validation pixels influence the transform applied to the training images, which
is quiet, small, and exactly the kind of leak that makes a validation score optimistic for
reasons unrelated to the model. So:

- the ID list comes from ``data/train_split.csv`` and nothing else;
- ``data/val_split.csv`` is never opened, not even to count its rows;
- the Kaggle ``test/`` directory is never touched;
- labels take no part in the arithmetic.

The resulting statistics are later applied to *both* the train and validation transforms.
That is correct and is not leakage: the estimator saw only training pixels, and applying a
fixed, already-frozen transform to held-out data is what deployment does too.

The cached EDA scan is deliberately not reused. ``data/scan_train.csv`` covers all 220,025
images in ``train/`` and records no per-channel standard deviation, so it can answer
neither half of the question.

Canonical run:
    .\\.venv\\Scripts\\python.exe scripts\\compute_normalization_stats.py

Debug run over a handful of images, which can never write the canonical artifact:
    .\\.venv\\Scripts\\python.exe scripts\\compute_normalization_stats.py --limit 512 \\
        --output data\\_scratch_stats.json
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import PIL  # noqa: E402

from src.normalization_stats import (  # noqa: E402
    CHANNEL_ORDER,
    PIXEL_SCALE,
    ChannelStats,
    ChannelStatsAccumulator,
    image_path_for,
    load_rgb_array,
)
from src.split import ID_COLUMN  # noqa: E402
from src.utils import IMAGE_CHANNELS, IMAGE_SIZE, ProjectPaths, get_paths  # noqa: E402

CANONICAL_ARTIFACT_NAME = "train_normalization_stats.json"

# Hard-coded rather than read from split_metadata.json alone, so a corrupted or
# regenerated split cannot quietly redefine what "the training split" means. Both sources
# are checked and must agree.
EXPECTED_TRAIN_IMAGES = 176_020
EXPECTED_PIXELS_PER_CHANNEL = EXPECTED_TRAIN_IMAGES * IMAGE_SIZE * IMAGE_SIZE

ALGORITHM_DESCRIPTION = (
    "Read ids from data/train_split.csv; sort ascending; decode each <id>.tif to a "
    "96x96x3 uint8 array, requiring PIL mode 'RGB'; accumulate exact per-channel uint64 "
    "sums and squared sums, widening to uint64 before squaring; derive "
    "mean = sum / (N * 255) and variance = sumsq / (N * 255^2) - mean^2 in exact rational "
    "arithmetic, then convert once to float. Integer accumulation is associative, so the "
    "result is independent of chunk size, worker count, and arrival order."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Destination JSON. Defaults to data/{CANONICAL_ARTIFACT_NAME}.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Debug only: scan the first N ids. Requires an explicit --output that is not "
            "the canonical artifact, and marks the result partial."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing output file instead of refusing.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Decode threads. Decoding dominates; the arithmetic is exact either way.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=256,
        help="Images per accumulation batch. Affects peak memory only, never the result.",
    )
    parser.add_argument("--progress-every", type=int, default=20_000)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def peak_working_set_bytes() -> int | None:
    """Peak resident memory of this process, or None where it cannot be read.

    Uses the Win32 API through ctypes rather than adding psutil, since no new dependency
    is permitted and this is reporting only.
    """
    if platform.system() != "Windows":
        return None

    class _Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("PageFaultCount", ctypes.c_uint32),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    try:
        kernel32 = ctypes.WinDLL("kernel32")
        psapi = ctypes.WinDLL("psapi")
        # Signatures must be declared. HANDLE is 64-bit here and the pseudo-handle
        # GetCurrentProcess returns is -1, which ctypes would otherwise narrow to a
        # 32-bit int and the call would simply fail.
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_Counters),
            ctypes.c_uint32,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int

        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        return int(counters.PeakWorkingSetSize) if ok else None
    except Exception:  # noqa: BLE001 - reporting only; never fail the scan over this
        return None


def resolve_output(paths: ProjectPaths, args: argparse.Namespace) -> Path:
    """Decide where to write, enforcing that a limited run cannot touch the canonical file."""
    canonical = paths.data_dir / CANONICAL_ARTIFACT_NAME
    if args.limit is None:
        return Path(args.output) if args.output is not None else canonical

    if args.output is None:
        raise SystemExit(
            "--limit is a debug mode and must not produce the canonical artifact. "
            "Pass an explicit --output path."
        )
    output = Path(args.output).resolve()
    if output == canonical.resolve():
        raise SystemExit(
            f"--limit may not write the canonical artifact ({canonical.name}). "
            "Choose a different --output."
        )
    return Path(args.output)


def load_training_ids(paths: ProjectPaths, limit: int | None) -> list[str]:
    """Read the training ids, in ascending order, validating the count.

    ``src.split.load_split`` is deliberately not used: it opens val_split.csv too, and the
    guarantee this script makes is easier to audit if the validation file is never read at
    all.
    """
    frame = pd.read_csv(paths.train_split, dtype={ID_COLUMN: str})
    if ID_COLUMN not in frame.columns:
        raise ValueError(f"{paths.train_split.name} has no {ID_COLUMN!r} column")

    ids = [str(v) for v in frame[ID_COLUMN].tolist()]
    unique = sorted(set(ids))
    if len(unique) != len(ids):
        raise ValueError(
            f"{paths.train_split.name} contains {len(ids) - len(unique)} duplicate ids"
        )

    if limit is None and len(unique) != EXPECTED_TRAIN_IMAGES:
        raise ValueError(
            f"Expected exactly {EXPECTED_TRAIN_IMAGES:,} unique training ids, "
            f"found {len(unique):,} in {paths.train_split.name}. Refusing to continue: "
            "the fixed split must not have changed."
        )
    return unique[:limit] if limit is not None else unique


def chunks(sequence: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    for start in range(0, len(sequence), size):
        yield sequence[start : start + size]


def scan(
    ids: Sequence[str],
    image_dir: Path,
    *,
    workers: int,
    chunk_size: int,
    progress_every: int,
) -> ChannelStats:
    """Stream every id through the accumulator, in the order given."""
    accumulator = ChannelStatsAccumulator(
        channels=IMAGE_CHANNELS, height=IMAGE_SIZE, width=IMAGE_SIZE
    )
    total = len(ids)

    def decode(image_id: str) -> np.ndarray:
        return load_rgb_array(image_path_for(image_id, image_dir))

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for chunk in chunks(ids, chunk_size):
            # pool.map preserves input order, so accumulation order is deterministic even
            # though exact integer addition makes the result order-independent anyway.
            batch = np.stack(list(pool.map(decode, chunk)))
            done += accumulator.update(batch)
            if progress_every and done % progress_every < chunk_size:
                print(f"  {done:,}/{total:,} images", flush=True)

    if accumulator.image_count != total:
        raise RuntimeError(
            f"Accumulated {accumulator.image_count:,} images but was given {total:,}"
        )
    return accumulator.result()


def build_artifact(
    stats: ChannelStats,
    *,
    paths: ProjectPaths,
    partial: bool,
    requested: int,
) -> dict:
    split_metadata = json.loads(paths.split_metadata.read_text(encoding="utf-8"))
    manifest_path = paths.data_dir / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    return {
        "artifact": "train_normalization_stats",
        "partial": partial,
        "scope": (
            "Fixed TRAINING split only. Validation images and Kaggle test images take no "
            "part in this estimate; labels are not used."
        ),
        "intended_use": (
            "Applied to both the train and validation transforms in a later experiment. "
            "Fitting on train only and applying to both is the point of the split."
        ),
        "image_count": stats.image_count,
        "requested_image_count": requested,
        "height": stats.height,
        "width": stats.width,
        "channels": stats.channels,
        "pixels_per_channel": stats.pixels_per_channel,
        "channel_order": list(CHANNEL_ORDER),
        "scaling": {
            "convention": "value / 255",
            "divisor": PIXEL_SCALE,
            "matches": "src.transforms.ToTensor",
        },
        "std_definition": "population standard deviation, ddof=0",
        "mean": list(stats.mean()),
        "std": list(stats.std()),
        "variance": list(stats.variance()),
        "raw_channel_sums": list(stats.sums),
        "raw_channel_squared_sums": list(stats.squared_sums),
        "algorithm": ALGORITHM_DESCRIPTION,
        "traversal": "ids sorted ascending; deterministic and independent of directory order",
        "provenance": {
            "id_source_file": paths.train_split.name,
            "id_source_sha256": file_sha256(paths.train_split),
            "split_metadata_file": paths.split_metadata.name,
            "split_metadata_sha256": file_sha256(paths.split_metadata),
            "split_seed": split_metadata.get("seed"),
            "split_validation_fraction": split_metadata.get("validation_fraction"),
            "split_train_samples": split_metadata.get("train_samples"),
            "split_validation_samples": split_metadata.get("validation_samples"),
            "split_source_file": split_metadata.get("source_file"),
            "split_source_sha256": split_metadata.get("source_sha256"),
            "dataset_manifest_file": manifest_path.name,
            "train_labels_sha256": manifest.get("train_labels_sha256"),
            "train_dir_file_count": manifest.get("train_dir", {}).get("file_count"),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "pillow": str(PIL.__version__),
        },
    }


def main() -> int:
    args = parse_args()
    paths = get_paths(Path(__file__).parent)
    paths.require_dataset()
    paths.require_split()

    output = resolve_output(paths, args)
    if output.exists() and not args.force:
        print(f"\nRefusing to overwrite existing artifact: {output}")
        print("Pass --force to recompute it, or --output to write elsewhere.")
        return 1

    partial = args.limit is not None
    ids = load_training_ids(paths, args.limit)

    print("=" * 78)
    print("TRAIN-SPLIT NORMALIZATION STATISTICS" + ("  [PARTIAL / DEBUG]" if partial else ""))
    print("=" * 78)
    print(f"  ids from      : {paths.train_split.relative_to(paths.root)}")
    print(f"  images        : {len(ids):,}")
    print(f"  image dir     : {paths.train_images.relative_to(paths.root)}")
    print(f"  workers       : {args.workers}   chunk: {args.chunk_size}")
    print(f"  output        : {output}")
    print("  validation and test images are not read", flush=True)

    started = time.perf_counter()
    stats = scan(
        ids,
        paths.train_images,
        workers=args.workers,
        chunk_size=args.chunk_size,
        progress_every=args.progress_every,
    )
    elapsed = time.perf_counter() - started

    if not partial:
        if stats.image_count != EXPECTED_TRAIN_IMAGES:
            raise RuntimeError(
                f"Expected {EXPECTED_TRAIN_IMAGES:,} images, processed {stats.image_count:,}"
            )
        if stats.pixels_per_channel != EXPECTED_PIXELS_PER_CHANNEL:
            raise RuntimeError(
                f"Expected {EXPECTED_PIXELS_PER_CHANNEL:,} pixels per channel, "
                f"got {stats.pixels_per_channel:,}"
            )

    mean = stats.mean()
    std = stats.std()
    for index, value in enumerate(std):
        if not value > 0:
            raise RuntimeError(
                f"Channel {CHANNEL_ORDER[index]} produced a non-positive std ({value!r}); "
                "a constant channel cannot be normalised."
            )

    artifact = build_artifact(stats, paths=paths, partial=partial, requested=len(ids))
    output.parent.mkdir(parents=True, exist_ok=True)
    # No timestamp anywhere in the payload: rerunning an unchanged scan must produce a
    # byte-identical file, so the artifact can be diffed rather than merely inspected.
    output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")

    peak = peak_working_set_bytes()
    print()
    print("=" * 78)
    print("RESULT" + ("  [PARTIAL / DEBUG -- NOT CANONICAL]" if partial else ""))
    print("=" * 78)
    print(f"  images            : {stats.image_count:,}")
    print(f"  pixels per channel: {stats.pixels_per_channel:,}")
    for index, name in enumerate(CHANNEL_ORDER):
        print(f"  {name}: mean {mean[index]!r}  std {std[index]!r}")
    print()
    for index, name in enumerate(CHANNEL_ORDER):
        print(f"  {name}: sum {stats.sums[index]:,}  sumsq {stats.squared_sums[index]:,}")
    print()
    print(f"  runtime           : {elapsed / 60:.2f} min ({elapsed:.1f} s)")
    if peak is not None:
        print(f"  peak working set  : {peak / 1024**2:.0f} MiB")
    print(f"  wrote             : {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
