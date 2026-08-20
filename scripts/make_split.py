"""Generate the deterministic stratified train/validation split artifacts.

Reads ``train_labels.csv`` (read-only) and writes three derived files into ``data/``:
``train_split.csv``, ``val_split.csv``, and ``split_metadata.json``.

Re-running with the same seed and fraction reproduces byte-identical CSVs.

    .\\.venv\\Scripts\\python.exe scripts\\make_split.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.split import (  # noqa: E402
    DEFAULT_SEED,
    DEFAULT_VALIDATION_FRACTION,
    build_split_metadata,
    make_stratified_split,
    verify_split,
    write_split,
)
from src.utils import get_paths  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing split artifacts instead of refusing.",
    )
    args = parser.parse_args()

    paths = get_paths(Path(__file__).parent)
    paths.require_dataset()
    paths.data_dir.mkdir(parents=True, exist_ok=True)

    existing = [p for p in (paths.train_split, paths.val_split, paths.split_metadata) if p.exists()]
    if existing and not args.force:
        print("Split artifacts already exist; pass --force to regenerate:")
        for path in existing:
            print("  ", path.relative_to(paths.root))
        return 1

    labels = pd.read_csv(paths.train_labels, dtype={"id": str})
    print(f"Read {len(labels):,} rows from {paths.train_labels.name}")

    train, validation = make_stratified_split(
        labels,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )

    checks = verify_split(train, validation, labels)
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    if not all(checks.values()):
        print("Split failed its invariants; nothing written.")
        return 1

    metadata = build_split_metadata(
        train,
        validation,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        source_file=paths.train_labels,
    )
    write_split(
        train,
        validation,
        metadata,
        train_path=paths.train_split,
        val_path=paths.val_split,
        metadata_path=paths.split_metadata,
    )

    print()
    print(f"train      : {len(train):,}  classes={metadata['train_class_counts']} "
          f"pct={metadata['train_class_percentages']}")
    print(f"validation : {len(validation):,}  classes={metadata['validation_class_counts']} "
          f"pct={metadata['validation_class_percentages']}")
    print()
    for path in (paths.train_split, paths.val_split, paths.split_metadata):
        print(f"wrote {path.relative_to(paths.root)} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
