"""Smoke test for the Phase 2 data pipeline.

Verifies the split invariants, the Dataset contract, the transform contract, and
DataLoader batching. Trains nothing and writes nothing except a dataset integrity
manifest under ``data/``.

    .\\.venv\\Scripts\\python.exe scripts\\verify_data_pipeline.py

Exit codes:
    0  every check passed
    1  at least one check failed
    2  every executed check passed, but some were skipped (e.g. torch not installed)

The torch-dependent checks degrade to SKIP rather than crashing, so the split half of
the pipeline can still be verified before PyTorch is installed. A skip is never reported
as a pass.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.split import load_split  # noqa: E402
from src.utils import IMAGE_CHANNELS, IMAGE_SIZE, get_paths  # noqa: E402

EXPECTED_SHAPE = (IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
BATCH_SIZE = 8


class Report:
    """Collects PASS / FAIL / SKIP results and prints them as they happen."""

    def __init__(self) -> None:
        self.passed: list[str] = []
        self.failed: list[tuple[str, str]] = []
        self.skipped: list[tuple[str, str]] = []

    def check(self, name: str, fn) -> bool:
        """Run ``fn``; it should return True, or a (bool, detail) pair."""
        try:
            result = fn()
            detail = ""
            if isinstance(result, tuple):
                result, detail = result
            if result:
                self.passed.append(name)
                print(f"  PASS  {name}" + (f"  [{detail}]" if detail else ""))
                return True
            self.failed.append((name, detail or "returned False"))
            print(f"  FAIL  {name}" + (f"  [{detail}]" if detail else ""))
            return False
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self.failed.append((name, message))
            print(f"  FAIL  {name}  [{message}]")
            traceback.print_exc(limit=3)
            return False

    def skip(self, name: str, reason: str) -> None:
        self.skipped.append((name, reason))
        print(f"  SKIP  {name}  [{reason}]")

    def summary(self) -> int:
        total = len(self.passed) + len(self.failed) + len(self.skipped)
        print()
        print("=" * 74)
        print(f"RESULT: {len(self.passed)} passed, {len(self.failed)} failed, "
              f"{len(self.skipped)} skipped, {total} total")
        print("=" * 74)
        if self.failed:
            print("FAILED:")
            for name, reason in self.failed:
                print(f"  - {name}: {reason}")
        if self.skipped:
            print("SKIPPED (not verified, not a pass):")
            for name, reason in self.skipped:
                print(f"  - {name}: {reason}")
        if self.failed:
            return 1
        return 2 if self.skipped else 0


def section(title: str) -> None:
    print()
    print(f"--- {title} ---")


# --------------------------------------------------------------------------------------
# Dataset integrity manifest
# --------------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _directory_fingerprint(directory: Path) -> dict:
    count = 0
    total = 0
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_file():
                count += 1
                total += entry.stat().st_size
    return {"file_count": count, "total_bytes": total}


def build_manifest(paths) -> dict:
    return {
        "train_labels_sha256": _sha256(paths.train_labels),
        "sample_submission_sha256": _sha256(paths.sample_submission),
        "train_dir": _directory_fingerprint(paths.train_images),
        "test_dir": _directory_fingerprint(paths.test_images),
    }


def check_dataset_unmodified(paths, report: Report) -> None:
    manifest_path = paths.data_dir / "dataset_manifest.json"
    current = build_manifest(paths)

    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        report.check(
            "raw dataset baseline recorded",
            lambda: (True, f"created {manifest_path.name}; future runs compare against it"),
        )
        return

    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    differences = [key for key in current if stored.get(key) != current[key]]
    report.check(
        "raw dataset files unmodified",
        lambda: (not differences, "matches manifest" if not differences
                 else f"changed: {differences}"),
    )


# --------------------------------------------------------------------------------------
# Split checks (no torch required)
# --------------------------------------------------------------------------------------


def run_split_checks(paths, report: Report):
    section("Split")

    paths.require_split()
    train_df, val_df = load_split(paths.train_split, paths.val_split)
    original = pd.read_csv(paths.train_labels, dtype={"id": str})
    metadata = json.loads(paths.split_metadata.read_text(encoding="utf-8"))

    report.check(
        "split files load",
        lambda: (True, f"train={len(train_df):,} val={len(val_df):,}"),
    )
    report.check(
        "split metadata loads and matches row counts",
        lambda: (
            metadata["train_samples"] == len(train_df)
            and metadata["validation_samples"] == len(val_df),
            f"seed={metadata['seed']} fraction={metadata['validation_fraction']}",
        ),
    )

    train_ids, val_ids = set(train_df["id"]), set(val_df["id"])
    overlap = train_ids & val_ids
    report.check(
        "train and validation IDs do not overlap",
        lambda: (not overlap, f"{len(overlap)} shared IDs"),
    )
    report.check(
        "split covers every training sample",
        lambda: (
            (train_ids | val_ids) == set(original["id"]),
            f"{len(train_ids | val_ids):,} of {len(original):,}",
        ),
    )
    report.check(
        "row counts sum to the original total",
        lambda: (
            len(train_df) + len(val_df) == len(original),
            f"{len(train_df):,} + {len(val_df):,} = {len(train_df) + len(val_df):,}",
        ),
    )

    full_pct = original["label"].value_counts(normalize=True).sort_index() * 100
    train_pct = train_df["label"].value_counts(normalize=True).sort_index() * 100
    val_pct = val_df["label"].value_counts(normalize=True).sort_index() * 100
    max_drift = max(
        abs(half.get(c, 0.0) - full_pct.get(c, 0.0))
        for half in (train_pct, val_pct)
        for c in full_pct.index
    )
    report.check(
        "class distribution preserved in both halves",
        lambda: (max_drift < 0.05, f"max drift {max_drift:.4f} percentage points"),
    )

    return train_df, val_df


# --------------------------------------------------------------------------------------
# Torch-dependent checks
# --------------------------------------------------------------------------------------


def run_torch_checks(paths, train_df, val_df, report: Report) -> None:
    section("Dataset and DataLoader")

    try:
        import torch
    except ImportError as exc:
        reason = f"PyTorch is not installed ({exc.__class__.__name__})"
        for name in (
            "dataset length matches the split",
            "single sample loads",
            f"sample tensor shape is {list(EXPECTED_SHAPE)}",
            "sample tensor dtype is float32",
            "label dtype and value are correct",
            "unreadable image raises instead of returning fake data",
            "train DataLoader produces a batch",
            "validation DataLoader produces a batch",
            "train batch shape is [B, 3, 96, 96]",
            "validation batch shape is [B, 3, 96, 96]",
            "batch labels contain only 0 and 1",
            "validation transform is deterministic",
            "train transform is stochastic",
            "DataLoader works with num_workers > 0",
        ):
            report.skip(name, reason)
        return

    from src.dataset import HistopathologyDataset, ImageLoadError, build_dataloader
    from src.transforms import build_train_transform, build_val_transform

    print(f"  (torch {torch.__version__}, CUDA available: {torch.cuda.is_available()})")

    train_transform = build_train_transform()
    val_transform = build_val_transform()

    train_ds = HistopathologyDataset(train_df, paths.train_images, train_transform)
    val_ds = HistopathologyDataset(val_df, paths.train_images, val_transform)

    report.check(
        "dataset length matches the split",
        lambda: (
            len(train_ds) == len(train_df) and len(val_ds) == len(val_df),
            f"train={len(train_ds):,} val={len(val_ds):,}",
        ),
    )

    image, label = val_ds[0]
    report.check("single sample loads", lambda: (True, f"id={val_ds.ids[0][:12]}..."))
    report.check(
        f"sample tensor shape is {list(EXPECTED_SHAPE)}",
        lambda: (tuple(image.shape) == EXPECTED_SHAPE, f"got {tuple(image.shape)}"),
    )
    report.check(
        "sample tensor dtype is float32",
        lambda: (image.dtype == torch.float32, f"got {image.dtype}"),
    )
    report.check(
        "label dtype and value are correct",
        lambda: (
            label.dtype == torch.float32
            and tuple(label.shape) == (1,)
            and label.item() in (0.0, 1.0),
            f"dtype={label.dtype} shape={tuple(label.shape)} value={label.item()}",
        ),
    )

    def missing_file_raises():
        bad = pd.DataFrame({"id": ["definitely_not_a_real_image_id"], "label": [0]})
        bad_ds = HistopathologyDataset(bad, paths.train_images, val_transform)
        try:
            bad_ds[0]
        except ImageLoadError as exc:
            return True, f"raised {type(exc).__name__}"
        return False, "no exception raised for a missing file"

    report.check("unreadable image raises instead of returning fake data", missing_file_raises)

    # num_workers=0 keeps the smoke test fast; worker spawning is checked separately.
    train_loader = build_dataloader(
        train_ds, shuffle=True, batch_size=BATCH_SIZE, num_workers=0, seed=42
    )
    val_loader = build_dataloader(
        val_ds, shuffle=False, batch_size=BATCH_SIZE, num_workers=0
    )

    train_images, train_labels = next(iter(train_loader))
    val_images, val_labels = next(iter(val_loader))

    report.check("train DataLoader produces a batch", lambda: (True, f"batch={BATCH_SIZE}"))
    report.check("validation DataLoader produces a batch", lambda: (True, f"batch={BATCH_SIZE}"))

    expected_batch = (BATCH_SIZE, *EXPECTED_SHAPE)
    report.check(
        "train batch shape is [B, 3, 96, 96]",
        lambda: (tuple(train_images.shape) == expected_batch, f"got {tuple(train_images.shape)}"),
    )
    report.check(
        "validation batch shape is [B, 3, 96, 96]",
        lambda: (
            tuple(val_images.shape) == expected_batch
            and tuple(val_images.shape) == tuple(train_images.shape),
            f"got {tuple(val_images.shape)}",
        ),
    )

    all_labels = torch.cat([train_labels, val_labels]).unique()
    report.check(
        "batch labels contain only 0 and 1",
        lambda: (
            bool(((all_labels == 0) | (all_labels == 1)).all()),
            f"unique values {all_labels.tolist()}",
        ),
    )

    def val_transform_deterministic():
        from PIL import Image

        with Image.open(val_ds.path_for(0)) as raw:
            raw = raw.convert("RGB")
        outputs = [val_transform(raw) for _ in range(5)]
        identical = all(torch.equal(outputs[0], other) for other in outputs[1:])
        return identical, "5 repeated applications are bit-identical"

    report.check("validation transform is deterministic", val_transform_deterministic)

    def train_transform_stochastic():
        from PIL import Image

        with Image.open(train_ds.path_for(0)) as raw:
            raw = raw.convert("RGB")
        torch.manual_seed(0)
        outputs = [train_transform(raw) for _ in range(40)]
        n_differ = sum(1 for out in outputs[1:] if not torch.equal(out, outputs[0]))
        # Augmentation must actually fire, and being a pure permutation of pixels it must
        # leave both the shape and the sum of pixel values untouched.
        shapes_ok = all(tuple(o.shape) == EXPECTED_SHAPE for o in outputs)
        sums_ok = all(torch.isclose(o.sum(), outputs[0].sum(), rtol=1e-4) for o in outputs)
        return (
            n_differ > 0 and shapes_ok and sums_ok,
            f"{n_differ}/39 draws differ from the first; shape and pixel-sum preserved "
            f"(lossless D4 symmetry)",
        )

    report.check("train transform is stochastic", train_transform_stochastic)

    def workers_spawn():
        loader = build_dataloader(
            val_ds, shuffle=False, batch_size=BATCH_SIZE, num_workers=2
        )
        images, _ = next(iter(loader))
        return tuple(images.shape) == expected_batch, "num_workers=2 produced a valid batch"

    report.check("DataLoader works with num_workers > 0", workers_spawn)


def main() -> int:
    paths = get_paths(Path(__file__).parent)
    paths.require_dataset()

    print("=" * 74)
    print("DATA PIPELINE VERIFICATION")
    print("=" * 74)
    print(f"repository root: {paths.root}")

    report = Report()

    train_df, val_df = run_split_checks(paths, report)
    run_torch_checks(paths, train_df, val_df, report)

    section("Raw dataset integrity")
    check_dataset_unmodified(paths, report)

    return report.summary()


if __name__ == "__main__":
    raise SystemExit(main())
