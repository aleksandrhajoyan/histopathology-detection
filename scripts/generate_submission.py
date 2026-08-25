"""Generate a Kaggle submission CSV from a frozen checkpoint and the unlabelled test set.

    .\\.venv\\Scripts\\python.exe scripts\\generate_submission.py
    .\\.venv\\Scripts\\python.exe scripts\\generate_submission.py --limit 128

Reads ``sample_submission.csv`` for id order, scores every matching ``test/<id>.tif``,
and writes positive-class probabilities. Dummy labels in the sample file are ignored.
No metric is computed: the test set has no labels here.

This is not model selection and not threshold tuning. Do not use the Kaggle score to
pick a checkpoint or a threshold.

Default checkpoint: ``outputs/checkpoints/pretrained_resnet18_best.pt``.
Default output: ``outputs/submissions/pretrained_resnet18_submission.csv``.
The CSV is git-ignored. Existing output is refused unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.dataset import HistopathologyDataset, build_dataloader  # noqa: E402
from src.predict import PredictionError, load_inference  # noqa: E402
from src.submission import (  # noqa: E402
    LABEL_COLUMN,
    SubmissionError,
    collect_positive_probabilities,
    load_sample_ids,
    missing_test_images,
    write_submission_csv,
)
from src.trainer import load_checkpoint, resolve_device  # noqa: E402
from src.transforms import build_val_transform  # noqa: E402
from src.utils import deterministic_cudnn, get_paths, set_seed  # noqa: E402

DEFAULT_CHECKPOINT_NAME = "pretrained_resnet18_best.pt"
DEFAULT_OUTPUT_NAME = "pretrained_resnet18_submission.csv"
SMOKE_OUTPUT_NAME = "pretrained_resnet18_submission_smoke.csv"


def display_path(path: Path, root: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(root))
    except ValueError:
        return str(resolved)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint path. Default: outputs/checkpoints/pretrained_resnet18_best.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination CSV. Default: outputs/submissions/pretrained_resnet18_submission.csv",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override checkpoint batch size. Default: the value stored in the checkpoint.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override checkpoint DataLoader workers.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Score only the first N sample_submission ids. Not a valid Kaggle file.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing output CSV.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = get_paths(Path(__file__).parent)
    paths.require_dataset()
    paths.ensure_output_dirs()

    checkpoint_path = args.checkpoint or (paths.checkpoints_dir / DEFAULT_CHECKPOINT_NAME)
    if args.output is not None:
        output_path = args.output
    elif args.limit is not None:
        output_path = paths.submissions_dir / SMOKE_OUTPUT_NAME
    else:
        output_path = paths.submissions_dir / DEFAULT_OUTPUT_NAME

    if args.limit is not None and args.limit < 1:
        print("limit must be >= 1", file=sys.stderr)
        return 1
    if output_path.exists() and not args.force:
        print(
            f"Refusing to overwrite existing {display_path(output_path, paths.root)}. "
            "Pass --force to replace it.",
            file=sys.stderr,
        )
        return 1

    try:
        device = resolve_device(args.device)
        loaded = load_inference(checkpoint_path, device=device)
    except (PredictionError, FileNotFoundError, RuntimeError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    set_seed(loaded.seed)
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]
    batch_size = args.batch_size or int(config["batch_size"])
    num_workers = (
        args.num_workers if args.num_workers is not None else int(config["num_workers"])
    )
    if batch_size < 1:
        print("batch-size must be >= 1", file=sys.stderr)
        return 1

    try:
        ids = load_sample_ids(paths.sample_submission)
        if args.limit is not None:
            ids = ids[: args.limit]
        missing = missing_test_images(ids, paths.test_images)
        if missing:
            preview = ", ".join(str(path.name) for path in missing[:5])
            extra = f" (and {len(missing) - 5} more)" if len(missing) > 5 else ""
            raise SubmissionError(
                f"{len(missing)} test image(s) missing under {paths.test_images}: "
                f"{preview}{extra}"
            )
    except SubmissionError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    # Dummy sample_submission labels are required by HistopathologyDataset and then
    # discarded. They are not ground truth.
    test_frame = pd.DataFrame({"id": ids, LABEL_COLUMN: 0.0})
    test_ds = HistopathologyDataset(
        test_frame,
        paths.test_images,
        build_val_transform(loaded.normalization),
    )
    test_loader = build_dataloader(
        test_ds,
        shuffle=False,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=False,
    )

    print("=" * 78)
    print("KAGGLE TEST SUBMISSION")
    print("=" * 78)
    print(f"  checkpoint    : {display_path(checkpoint_path, paths.root)}")
    print(f"  sha256        : {loaded.checkpoint_sha256}")
    print(f"  model         : {loaded.model_name} (epoch {loaded.epoch})")
    print(f"  normalization : {loaded.normalization}")
    print(f"  device        : {device}")
    print(f"  batch size    : {batch_size}")
    print(f"  test images   : {len(ids):,}")
    if args.limit is not None:
        print("  limit         : this CSV is NOT a valid Kaggle submission")
    print(f"  output        : {display_path(output_path, paths.root)}")
    print()
    print("Scoring unlabelled test images (deterministic cuDNN)...")
    print("Dummy sample_submission labels are ignored. No test metric is computed.")

    started = time.perf_counter()
    try:
        with deterministic_cudnn():
            probabilities = collect_positive_probabilities(
                loaded.model, test_loader, device
            )
        if len(probabilities) != len(ids):
            raise SubmissionError(
                f"got {len(probabilities)} scores for {len(ids)} ids"
            )
        write_submission_csv(output_path, ids, probabilities)
    except SubmissionError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - started
    rate_at_half = float((probabilities >= 0.5).mean())
    print()
    print(f"  wrote         : {display_path(output_path, paths.root)}")
    print(f"  rows          : {len(ids):,}")
    print(f"  seconds       : {elapsed:.1f}")
    print(f"  score range   : [{float(probabilities.min()):.4f}, {float(probabilities.max()):.4f}]")
    print(f"  share >= 0.5  : {rate_at_half * 100:.2f}%  (sanity only; not a test metric)")
    print()
    print("Upload this CSV on the Kaggle competition Submit page.")
    print("The leaderboard AUC is not local validation ROC-AUC and is not used for")
    print("checkpoint or threshold selection.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
