"""Deterministic, auditable stratified train/validation split.

Implemented with pandas and NumPy only. scikit-learn is available in this project
(``src/metrics.py`` uses it for ROC-AUC), but ``train_test_split`` would hide the
assignment inside its own RNG. The procedure below is written out so that the exact
per-class permutation is auditable and reproducible from the recorded seed alone.

Why stratified
--------------
Phase 1 measured a 59.50 / 40.50 class balance. Stratifying keeps that ratio identical
in both halves, so validation metrics are comparable to training metrics and to the
full-dataset prior. Without it, a random split's class ratio drifts by a small but
non-zero amount, which shifts the decision threshold and makes runs harder to compare.

Why a fixed seed of 42
----------------------
Model comparisons are only meaningful against an identical validation set. Fixing the
seed means every experiment in this project scores against exactly the same images, so
a metric change reflects the model rather than a re-rolled split. The value itself is
arbitrary; that it never changes is the point. It is recorded in the split metadata so
a reviewer can confirm which split produced a given result.

What this split cannot do
-------------------------
Phase 1 established that the dataset ships only ``id`` and ``label``: there is no slide,
patient, or coordinate metadata, so a whole-slide-image-grouped split is impossible.
Whether patches cut from the same WSI land on both sides therefore cannot be checked
either way. Because that metadata is unavailable, the random patch split may produce an
optimistic validation estimate, and it does not measure independent cross-slide
generalisation. Exact duplicates were measured at zero, so that particular leakage path
is closed.

Splitting procedure (auditable, order-independent)
--------------------------------------------------
1. Rows are sorted by ``id`` ascending. This makes the result independent of the order
   rows happen to appear in ``train_labels.csv``.
2. Each class is handled separately, in ascending class order.
3. For class ``c``, an independent generator ``np.random.default_rng([seed, c])`` is
   created. Deriving a generator per class means the assignment of one class does not
   depend on the size or contents of the other.
4. That generator permutes the class's positional indices.
5. The first ``round(n_c * validation_fraction)`` permuted rows become validation, the
   remainder become training.
6. The per-class parts are concatenated and each side is re-sorted by ``id`` so the
   emitted files have a canonical, diff-friendly order.

Step 5 uses round-half-to-even (Python's ``round``), so the per-class validation size is
the closest integer to the requested fraction and the class ratio is preserved as
closely as arithmetic allows.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SEED = 42
DEFAULT_VALIDATION_FRACTION = 0.20

ID_COLUMN = "id"
LABEL_COLUMN = "label"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def make_stratified_split(
    labels: pd.DataFrame,
    *,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    seed: int = DEFAULT_SEED,
    id_column: str = ID_COLUMN,
    label_column: str = LABEL_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``labels`` into (train, validation), stratified by ``label_column``.

    See the module docstring for the exact procedure. The input frame is never mutated.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError(f"validation_fraction must be in (0, 1), got {validation_fraction}")
    for column in (id_column, label_column):
        if column not in labels.columns:
            raise ValueError(f"Input frame is missing required column {column!r}")
    if labels[id_column].duplicated().any():
        raise ValueError("Input frame contains duplicate IDs; refusing to split")

    ordered = labels.sort_values(id_column, kind="stable").reset_index(drop=True)

    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []

    for class_value in sorted(ordered[label_column].unique()):
        class_rows = ordered[ordered[label_column] == class_value]
        n_class = len(class_rows)

        rng = np.random.default_rng([seed, int(class_value)])
        permutation = rng.permutation(n_class)

        n_val = int(round(n_class * validation_fraction))
        val_positions = permutation[:n_val]
        train_positions = permutation[n_val:]

        val_parts.append(class_rows.iloc[val_positions])
        train_parts.append(class_rows.iloc[train_positions])

    train = (
        pd.concat(train_parts)
        .sort_values(id_column, kind="stable")
        .reset_index(drop=True)[[id_column, label_column]]
    )
    validation = (
        pd.concat(val_parts)
        .sort_values(id_column, kind="stable")
        .reset_index(drop=True)[[id_column, label_column]]
    )
    return train, validation


def build_split_metadata(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    seed: int,
    validation_fraction: float,
    source_file: Path | None = None,
    label_column: str = LABEL_COLUMN,
) -> dict:
    """Assemble the JSON-serialisable description of a split.

    Deliberately contains counts and provenance only: no image data and no ID lists,
    which live in the accompanying CSV files.
    """

    def class_counts(frame: pd.DataFrame) -> dict[str, int]:
        return {str(k): int(v) for k, v in frame[label_column].value_counts().sort_index().items()}

    def class_percentages(frame: pd.DataFrame) -> dict[str, float]:
        counts = frame[label_column].value_counts().sort_index()
        return {str(k): round(float(v) / len(frame) * 100, 4) for k, v in counts.items()}

    metadata = {
        "seed": int(seed),
        "validation_fraction": float(validation_fraction),
        "total_samples": int(len(train) + len(validation)),
        "train_samples": int(len(train)),
        "validation_samples": int(len(validation)),
        "train_class_counts": class_counts(train),
        "validation_class_counts": class_counts(validation),
        "train_class_percentages": class_percentages(train),
        "validation_class_percentages": class_percentages(validation),
        "stratified": True,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "procedure": (
            "sort by id; per class, permute positional indices with "
            "np.random.default_rng([seed, class]); take round(n_class * "
            "validation_fraction) as validation; re-sort each side by id"
        ),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }

    if source_file is not None:
        metadata["source_file"] = source_file.name
        metadata["source_sha256"] = _file_sha256(source_file)

    return metadata


def write_split(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    metadata: dict,
    *,
    train_path: Path,
    val_path: Path,
    metadata_path: Path,
) -> None:
    """Write the two ID/label CSVs and the metadata JSON."""
    train_path.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(train_path, index=False)
    validation.to_csv(val_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def load_split(train_path: Path, val_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the split CSVs back, forcing ``id`` to remain a string."""
    dtypes = {ID_COLUMN: str, LABEL_COLUMN: "int64"}
    return (
        pd.read_csv(train_path, dtype=dtypes),
        pd.read_csv(val_path, dtype=dtypes),
    )


def verify_split(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    original: pd.DataFrame,
    *,
    id_column: str = ID_COLUMN,
) -> dict[str, bool]:
    """Check the invariants a split must satisfy. Returns a name -> passed mapping."""
    train_ids = set(train[id_column])
    val_ids = set(validation[id_column])
    original_ids = set(original[id_column])

    return {
        "no_id_overlap": not (train_ids & val_ids),
        "union_equals_original": (train_ids | val_ids) == original_ids,
        "counts_sum_to_total": len(train) + len(validation) == len(original),
        "no_duplicate_train_ids": len(train_ids) == len(train),
        "no_duplicate_val_ids": len(val_ids) == len(validation),
    }
