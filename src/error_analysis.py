"""Error analysis for a frozen checkpoint on the validation split.

This module is policy-free on training: it never builds an optimiser, never downloads
pretrained weights, and does not change ``HistopathologyDataset``. The analysis Dataset
wraps that class so each sample carries its ``id`` next to the tensor. Aggregate metrics
cannot prove that pairing; Gate S does.

Phase 6 is descriptive analysis of the model-selection split, not a new test set and not
threshold tuning.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.dataset import HistopathologyDataset
from src.metrics import compute_binary_metrics
from src.utils import IMAGE_SIZE, ProjectPaths

THRESHOLD = 0.5
LOW_TEXTURE_CUTOFF = 20.0
CENTER_SLICE = slice(32, 64)
GALLERY_N = 16
CSV_FLOAT_FORMAT = "%.17g"
PROBABILITY_BIN_WIDTH = 0.05
ZOOM_HALF_WIDTH = 0.05
ZOOM_BIN_WIDTH = 0.01
NEAR_THRESHOLD_CUTS = (0.0001, 0.001, 0.01, 0.05)
PIXEL_STD_BINS = 30
# Same-shape replay of the original inference batch. Not a loosened batch=1 check.
SENTINEL_SAME_SHAPE_TOLERANCE = 1e-7
# Diagnostic only: batch=1 may select a different deterministic kernel. Does not PASS/FAIL.
SENTINEL_BATCH1_LOGIT_SANITY = 1e-2
SENTINEL_BATCH1_PROB_SANITY = 1e-4
DEFAULT_ANALYSIS_BATCH_SIZE = 64
GATE0_COUNT_EXACT = True
GATE0_METRIC_TOLERANCE = 1e-12
GATE0_LOSS_IN_MEMORY_TOLERANCE = 1e-10
GATE0_LOSS_CSV_TOLERANCE = 1e-7
CANONICAL_TAG = "pretrained_resnet18"

PREDICTION_COLUMNS: tuple[str, ...] = (
    "id",
    "label",
    "logit",
    "probability",
    "prediction",
    "error_type",
    "margin",
    "predicted_class_score",
    "pixel_mean",
    "pixel_std",
    "center_mean",
    "center_std",
    "border_mean",
    "border_std",
    "low_texture",
    "pixel_sha256",
)

FIGURE_STEMS: tuple[str, ...] = (
    "confusion",
    "p_by_label",
    "p_by_error_type",
    "margin_correct_vs_error",
    "p_zoom_near_threshold",
    "pixel_std_by_label",
    "center_border_2x2",
    "gallery_fn_confident",
    "gallery_fp_confident",
    "gallery_fn_boundary",
    "gallery_fp_boundary",
)

ERROR_TYPES = ("TN", "FP", "FN", "TP")


class ErrorAnalysisError(RuntimeError):
    """Named failure for protocol violations and failed gates."""


def pixel_sha256(array: np.ndarray) -> str:
    """Checksum of the decoded uint8 RGB buffer, not the TIFF bytes on disk."""
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def raw_pixel_stats(array: np.ndarray) -> dict[str, Any]:
    """Centre/border/global stats on a decoded RGB uint8 patch, matching EDA ``array.std()``."""
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB array, got shape {array.shape}")
    if array.shape[0] != IMAGE_SIZE or array.shape[1] != IMAGE_SIZE:
        raise ValueError(f"expected {IMAGE_SIZE}x{IMAGE_SIZE}, got {array.shape[:2]}")

    center = array[CENTER_SLICE, CENTER_SLICE]
    border_mask = np.ones(array.shape[:2], dtype=bool)
    border_mask[CENTER_SLICE, CENTER_SLICE] = False
    border = array[border_mask]
    std = float(array.std())
    return {
        "pixel_mean": float(array.mean()),
        "pixel_std": std,
        "center_mean": float(center.mean()),
        "center_std": float(center.std()),
        "border_mean": float(border.mean()),
        "border_std": float(border.std()),
        "low_texture": bool(std < LOW_TEXTURE_CUTOFF),
        "pixel_sha256": pixel_sha256(array),
    }


def error_type(label: int, prediction: int) -> str:
    if label not in (0, 1) or prediction not in (0, 1):
        raise ValueError(f"label/prediction must be 0 or 1, got {label}, {prediction}")
    if label == 0 and prediction == 0:
        return "TN"
    if label == 0 and prediction == 1:
        return "FP"
    if label == 1 and prediction == 0:
        return "FN"
    return "TP"


def predicted_class_score(probability: float) -> float:
    """Score of the predicted class. Not a calibrated probability."""
    p = float(probability)
    return max(p, 1.0 - p)


def assign_columns(frame: pd.DataFrame, *, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Fill derived columns. ``id``, ``logit``, and ``probability`` must already exist.

    Probability is not recomputed from the logit here: the inference loop stores
    ``torch.sigmoid`` output so Gate 0 matches ``evaluate_baseline.py``.
    """
    out = frame.copy()
    out["label"] = out["label"].astype(int)
    if "probability" not in out.columns:
        raise ErrorAnalysisError("probability must be stored from torch.sigmoid, not recomputed")
    out["prediction"] = (out["probability"] >= threshold).astype(int)
    out["error_type"] = [
        error_type(int(label), int(pred))
        for label, pred in zip(out["label"], out["prediction"], strict=True)
    ]
    out["margin"] = (out["probability"] - threshold).abs()
    out["predicted_class_score"] = [
        predicted_class_score(float(p)) for p in out["probability"]
    ]
    out["low_texture"] = out["low_texture"].astype(int)
    return out


def sentinel_indices(n: int) -> tuple[int, int, int]:
    """first / middle / last of a split in load_split order, not CSV id-sort order."""
    if n < 1:
        raise ValueError("cannot pick sentinels from an empty split")
    return 0, n // 2, n - 1


def batch_window(
    index: int, n: int, batch_size: int = DEFAULT_ANALYSIS_BATCH_SIZE
) -> tuple[int, int, int]:
    """Map a split index to (batch_start, in-batch position, this batch's size).

    The last window is the actual remainder, which may be smaller than ``batch_size``.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not 0 <= index < n:
        raise ValueError(f"index {index} is outside [0, {n})")
    start = (index // batch_size) * batch_size
    this_size = min(batch_size, n - start)
    return start, index - start, this_size


def describe_values(values: np.ndarray) -> dict[str, float | int | None]:
    data = np.asarray(values, dtype=float).ravel()
    if data.size == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "q25": None, "q75": None}
    return {
        "n": int(data.size),
        "mean": float(data.mean()),
        "std": float(data.std(ddof=0)),
        "median": float(np.median(data)),
        "q25": float(np.quantile(data, 0.25)),
        "q75": float(np.quantile(data, 0.75)),
    }


def _two_rate_ratio(
    n_a: int,
    k_a: int,
    n_b: int,
    k_b: int,
    *,
    empty_both: str,
    empty_a: str,
    empty_b: str,
    both_zero: str,
    infinite: str,
) -> tuple[float | None, float | None, float | None, str, str]:
    """Risk ratio of k/n in group a vs group b. Zero denominators are recorded, not crashes."""
    rate_a = (k_a / n_a) if n_a else None
    rate_b = (k_b / n_b) if n_b else None
    if rate_a is None or rate_b is None:
        if n_a == 0 and n_b == 0:
            return rate_a, rate_b, None, "undefined", empty_both
        if n_a == 0:
            return rate_a, rate_b, None, "undefined", empty_a
        return rate_a, rate_b, None, "undefined", empty_b
    if rate_b == 0.0 and rate_a == 0.0:
        return rate_a, rate_b, None, "undefined", both_zero
    if rate_b == 0.0:
        return rate_a, rate_b, None, "infinite", infinite
    return rate_a, rate_b, float(rate_a / rate_b), "finite", ""


def low_texture_negative_rates(frame: pd.DataFrame) -> dict[str, Any]:
    """FP rates inside label=0 and FN rates inside label=1, split by the EDA cutoff.

    Positive FN rates are a descriptive follow-up to the preregistered low-texture
    counts. They are not a significance test and not proof of shortcut learning.
    The low-texture positive total is not an FN count.

    A zero denominator is not a pipeline failure: counts and defined rates are kept,
    and the risk ratio is recorded as null or infinite with an explicit note.
    """
    negatives = frame.loc[frame["label"] == 0]
    lt_neg = negatives.loc[negatives["low_texture"] == 1]
    not_lt_neg = negatives.loc[negatives["low_texture"] == 0]
    n_lt_neg = int(len(lt_neg))
    n_not_neg = int(len(not_lt_neg))
    fp_lt = int((lt_neg["error_type"] == "FP").sum())
    fp_not = int((not_lt_neg["error_type"] == "FP").sum())
    fp_rate_lt, fp_rate_not, fp_ratio, fp_kind, fp_note = _two_rate_ratio(
        n_lt_neg,
        fp_lt,
        n_not_neg,
        fp_not,
        empty_both="no negatives in this frame",
        empty_a="zero low-texture negatives; numerator rate undefined",
        empty_b="zero non-low-texture negatives; denominator rate undefined",
        both_zero="both FP rates are 0 (0/0)",
        infinite="denominator FP rate is 0 while the low-texture FP rate is positive",
    )

    positives = frame.loc[frame["label"] == 1]
    lt_pos = positives.loc[positives["low_texture"] == 1]
    not_lt_pos = positives.loc[positives["low_texture"] == 0]
    n_lt_pos = int(len(lt_pos))
    n_not_pos = int(len(not_lt_pos))
    fn_lt = int((lt_pos["error_type"] == "FN").sum())
    tp_lt = int((lt_pos["error_type"] == "TP").sum())
    fn_not = int((not_lt_pos["error_type"] == "FN").sum())
    tp_not = int((not_lt_pos["error_type"] == "TP").sum())
    n_fn = int((frame["error_type"] == "FN").sum())
    n_tp = int((frame["error_type"] == "TP").sum())
    if fn_lt + tp_lt != n_lt_pos:
        raise RuntimeError(
            "low-texture positives do not partition into FN+TP: "
            f"fn_low_texture={fn_lt} + tp_low_texture={tp_lt} "
            f"!= n_low_texture_positives={n_lt_pos}"
        )
    if fn_not + tp_not != n_not_pos:
        raise RuntimeError(
            "non-low-texture positives do not partition into FN+TP: "
            f"fn_not_low_texture={fn_not} + tp_not_low_texture={tp_not} "
            f"!= n_not_low_texture_positives={n_not_pos}"
        )
    if fn_lt + fn_not != n_fn:
        raise RuntimeError(
            "positive low-texture split does not recover total FN: "
            f"fn_low_texture={fn_lt} + fn_not_low_texture={fn_not} != FN={n_fn}"
        )
    if tp_lt + tp_not != n_tp:
        raise RuntimeError(
            "positive low-texture split does not recover total TP: "
            f"tp_low_texture={tp_lt} + tp_not_low_texture={tp_not} != TP={n_tp}"
        )
    if n_lt_pos + n_not_pos != n_fn + n_tp:
        raise RuntimeError(
            "positive groups do not recover FN+TP: "
            f"n_low_texture_positives={n_lt_pos} + n_not_low_texture_positives={n_not_pos} "
            f"!= FN+TP={n_fn + n_tp}"
        )

    fn_rate_lt, fn_rate_not, fn_ratio, fn_kind, fn_note = _two_rate_ratio(
        n_lt_pos,
        fn_lt,
        n_not_pos,
        fn_not,
        empty_both="no positives in this frame",
        empty_a="zero low-texture positives; numerator rate undefined",
        empty_b="zero non-low-texture positives; denominator rate undefined",
        both_zero="both FN rates are 0 (0/0)",
        infinite="denominator FN rate is 0 while the low-texture FN rate is positive",
    )
    return {
        "cutoff": f"pixel_std < {LOW_TEXTURE_CUTOFF:g}",
        "n_low_texture_negatives": n_lt_neg,
        "n_not_low_texture_negatives": n_not_neg,
        "fp_low_texture": fp_lt,
        "fp_not_low_texture": fp_not,
        "fp_rate_given_low_texture": fp_rate_lt,
        "fp_rate_given_not_low_texture": fp_rate_not,
        "fp_risk_ratio": fp_ratio,
        "fp_risk_ratio_kind": fp_kind,
        "fp_risk_ratio_note": fp_note,
        "n_low_texture_positives": n_lt_pos,
        "fn_low_texture": fn_lt,
        "tp_low_texture": tp_lt,
        "n_not_low_texture_positives": n_not_pos,
        "fn_not_low_texture": fn_not,
        "tp_not_low_texture": tp_not,
        "fn_rate_given_low_texture_positive": fn_rate_lt,
        "fn_rate_given_not_low_texture_positive": fn_rate_not,
        "fn_risk_ratio": fn_ratio,
        "fn_risk_ratio_kind": fn_kind,
        "fn_risk_ratio_note": fn_note,
        "positive_fn_rates_note": (
            "Descriptive follow-up to the preregistered low-texture counts. "
            "Not a significance test and not proof of shortcut learning."
        ),
    }


def center_border_by_label(frame: pd.DataFrame) -> dict[str, Any]:
    """Within-class centre vs border summaries. Does not pool the four error types."""
    frame = frame.copy()
    frame["delta_mean"] = frame["center_mean"] - frame["border_mean"]
    frame["delta_std"] = frame["center_std"] - frame["border_std"]

    def _pair(label: int, error_a: str, error_b: str) -> dict[str, Any]:
        group = frame.loc[frame["label"] == label]
        out: dict[str, Any] = {}
        for name in (error_a, error_b):
            subset = group.loc[group["error_type"] == name]
            out[name] = {
                "center_mean": describe_values(subset["center_mean"].to_numpy()),
                "border_mean": describe_values(subset["border_mean"].to_numpy()),
                "delta_mean": describe_values(subset["delta_mean"].to_numpy()),
                "center_std": describe_values(subset["center_std"].to_numpy()),
                "border_std": describe_values(subset["border_std"].to_numpy()),
                "delta_std": describe_values(subset["delta_std"].to_numpy()),
            }
        return out

    return {
        "positives_fn_vs_tp": _pair(1, "FN", "TP"),
        "negatives_fp_vs_tn": _pair(0, "FP", "TN"),
    }


def near_threshold_counts(frame: pd.DataFrame) -> dict[str, Any]:
    rows = []
    for cut in NEAR_THRESHOLD_CUTS:
        close = frame["margin"] < cut
        n = int(close.sum())
        n_err = int((close & ~frame["error_type"].isin(("TP", "TN"))).sum())
        rows.append({"cut": cut, "n": n, "n_errors": n_err})
    return {"cuts": rows}


def rank_gallery(frame: pd.DataFrame, error: str, *, descending_margin: bool) -> pd.DataFrame:
    subset = frame.loc[frame["error_type"] == error]
    ordered = subset.sort_values(
        by=["margin", "id"],
        ascending=[not descending_margin, True],
        kind="mergesort",
    )
    return ordered.head(GALLERY_N)


def reconstruction_loss(logits: np.ndarray, labels: np.ndarray) -> float:
    """CPU float32 mean BCE-with-logits; used for the CSV-side Gate 0 loss check."""
    logit_t = torch.tensor(np.asarray(logits, dtype=np.float32).reshape(-1, 1))
    label_t = torch.tensor(np.asarray(labels, dtype=np.float32).reshape(-1, 1))
    return float(nn.BCEWithLogitsLoss()(logit_t, label_t).item())


class IdentifiedAnalysisDataset(Dataset):
    """One RGB decode: pixel stats from uint8, then the validation transform.

    ``HistopathologyDataset`` still returns ``(image, label)`` for train/evaluate.
    This wrapper exists so the analysis DataLoader cannot drop the id.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: Path | str,
        transform: Any,
    ) -> None:
        self.inner = HistopathologyDataset(dataframe, image_dir, transform=None)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, index: int) -> tuple[str, torch.Tensor, torch.Tensor, dict[str, Any]]:
        image, label = self.inner[index]
        array = np.asarray(image)
        stats = raw_pixel_stats(array)
        tensor = self.transform(image) if self.transform is not None else image
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("analysis transform must return a tensor")
        return self.inner.ids[index], tensor, label, stats


def collate_analysis_batch(
    batch: Sequence[tuple[str, torch.Tensor, torch.Tensor, dict[str, Any]]],
) -> tuple[list[str], torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    ids, images, labels, stats = zip(*batch, strict=True)
    return list(ids), torch.stack(list(images)), torch.stack(list(labels)), list(stats)


def build_analysis_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=collate_analysis_batch,
        persistent_workers=False,
    )


def figure_path(paths: ProjectPaths, tag: str, stem: str) -> Path:
    return paths.figures_dir / f"{tag}_error_{stem}.png"


def protected_analysis_artifacts(paths: ProjectPaths, tag: str) -> list[Path]:
    files = [
        paths.metrics_dir / f"{tag}_predictions.csv",
        paths.metrics_dir / f"{tag}_error_summary.json",
    ]
    files.extend(figure_path(paths, tag, stem) for stem in FIGURE_STEMS)
    return files


def enforce_analysis_guard(paths: ProjectPaths, tag: str, *, force: bool) -> bool:
    existing = [path for path in protected_analysis_artifacts(paths, tag) if path.exists()]
    if not existing:
        return True
    if not force:
        print(f"\nRefusing to overwrite existing error-analysis artifacts for tag {tag!r}:")
        for path in existing:
            print(f"  - {path.relative_to(paths.root)}")
        print("\nPass --force to delete these, or --tag to write a different name.")
        return False
    print(f"\n--force: deleting {len(existing)} stale error-analysis artifact(s) for {tag!r}")
    for path in existing:
        path.unlink()
        print(f"  removed {path.relative_to(paths.root)}")
    return True


def write_predictions_csv(frame: pd.DataFrame, path: Path) -> None:
    """Rectangular CSV, no comment preamble. Provenance lives in the summary JSON."""
    missing = [column for column in PREDICTION_COLUMNS if column not in frame.columns]
    if missing:
        raise ErrorAnalysisError(f"predictions frame missing columns {missing}")
    extra = [column for column in frame.columns if column not in PREDICTION_COLUMNS]
    if extra:
        raise ErrorAnalysisError(f"predictions frame has unexpected columns {extra}")
    ordered = frame.loc[:, list(PREDICTION_COLUMNS)].sort_values("id", kind="mergesort")
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered.to_csv(path, index=False, float_format=CSV_FLOAT_FORMAT)


def read_predictions_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        dtype={"id": str, "error_type": str, "pixel_sha256": str},
        keep_default_na=False,
    )
    frame["id"] = frame["id"].astype(str)
    if list(frame.columns) != list(PREDICTION_COLUMNS):
        raise ErrorAnalysisError(
            f"CSV columns {list(frame.columns)} != {list(PREDICTION_COLUMNS)}"
        )
    if any(str(column).startswith("#") for column in frame.columns):
        raise ErrorAnalysisError("predictions CSV must not use a # preamble")
    return frame


def compare_gate0(
    *,
    reference: Mapping[str, Any],
    metrics: Any,
    val_loss: float,
    predicted_positive_rate: float,
    loss_tolerance: float,
    metric_tolerance: float,
) -> list[str]:
    """Return a list of failure strings; empty means pass."""
    failures: list[str] = []
    ref_metrics = reference["metrics"]
    for key in ("tn", "fp", "fn", "tp", "n_samples"):
        got = int(getattr(metrics, key))
        expected = int(ref_metrics[key])
        if got != expected:
            failures.append(f"{key}: {got} != {expected}")
    if float(metrics.threshold) != float(ref_metrics["threshold"]):
        failures.append(
            f"threshold: {metrics.threshold} != {ref_metrics['threshold']}"
        )
    for key in ("roc_auc", "accuracy", "precision", "recall", "f1"):
        got = float(getattr(metrics, key))
        expected = float(ref_metrics[key])
        delta = abs(got - expected)
        if delta > metric_tolerance:
            failures.append(f"{key}: |{got} - {expected}| = {delta} > {metric_tolerance}")
    rate_delta = abs(float(predicted_positive_rate) - float(reference["predicted_positive_rate"]))
    if rate_delta > metric_tolerance:
        failures.append(
            f"predicted_positive_rate: delta {rate_delta} > {metric_tolerance}"
        )
    loss_delta = abs(float(val_loss) - float(reference["val_loss"]))
    if loss_delta > loss_tolerance:
        failures.append(
            f"val_loss: |{val_loss} - {reference['val_loss']}| = {loss_delta} "
            f"> {loss_tolerance}"
        )
    return failures


def overlay_center_box(array: np.ndarray) -> np.ndarray:
    """Copy the patch and draw a 1-pixel red rectangle on the labelled 32x32 region."""
    display = np.array(array, copy=True)
    y0, y1, x0, x1 = 32, 64, 32, 64
    red = np.array([255, 0, 0], dtype=display.dtype)
    display[y0, x0:x1] = red
    display[y1 - 1, x0:x1] = red
    display[y0:y1, x0] = red
    display[y0:y1, x1 - 1] = red
    return display


def _use_agg() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_confusion_figure(frame: pd.DataFrame, path: Path) -> None:
    plt = _use_agg()
    counts = np.array(
        [
            [
                int((frame["error_type"] == "TN").sum()),
                int((frame["error_type"] == "FP").sum()),
            ],
            [
                int((frame["error_type"] == "FN").sum()),
                int((frame["error_type"] == "TP").sum()),
            ],
        ],
        dtype=int,
    )
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(counts, cmap="Blues")
    ax.set_xticks([0, 1], labels=["predicted 0", "predicted 1"])
    ax.set_yticks([0, 1], labels=["actual 0", "actual 1"])
    for (row, col), value in np.ndenumerate(counts):
        ax.text(col, row, f"{value:,}", ha="center", va="center", color="black")
    ax.set_title(f"Confusion at threshold {THRESHOLD:g} (n={len(frame):,})")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_probability_by_label(frame: pd.DataFrame, path: Path) -> None:
    plt = _use_agg()
    bins = np.arange(0.0, 1.0 + PROBABILITY_BIN_WIDTH, PROBABILITY_BIN_WIDTH)
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, name in ((0, "label 0"), (1, "label 1")):
        ax.hist(
            frame.loc[frame["label"] == label, "probability"],
            bins=bins,
            histtype="step",
            label=name,
            linewidth=1.4,
        )
    ax.set_xlabel("probability")
    ax.set_ylabel("count")
    ax.legend()
    ax.set_title("Predicted probability by true label")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_probability_by_error_type(frame: pd.DataFrame, path: Path) -> None:
    plt = _use_agg()
    bins = np.arange(0.0, 1.0 + PROBABILITY_BIN_WIDTH, PROBABILITY_BIN_WIDTH)
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True)
    for ax, name in zip(axes.ravel(), ERROR_TYPES, strict=True):
        ax.hist(frame.loc[frame["error_type"] == name, "probability"], bins=bins, color="0.3")
        ax.set_title(name)
        ax.set_ylabel("count")
    axes[1, 0].set_xlabel("probability")
    axes[1, 1].set_xlabel("probability")
    fig.suptitle("Predicted probability by error type")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_margin_correct_vs_error(frame: pd.DataFrame, path: Path) -> None:
    plt = _use_agg()
    correct = frame["error_type"].isin(("TP", "TN"))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(frame.loc[correct, "margin"], bins=40, histtype="step", label="correct")
    ax.hist(frame.loc[~correct, "margin"], bins=40, histtype="step", label="error")
    ax.set_xlabel("|p - 0.5|")
    ax.set_ylabel("count")
    ax.legend()
    ax.set_title("Margin: correct vs error")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_near_threshold_zoom(frame: pd.DataFrame, path: Path) -> None:
    plt = _use_agg()
    zoom = frame.loc[frame["margin"] < ZOOM_HALF_WIDTH]
    bins = np.arange(
        0.5 - ZOOM_HALF_WIDTH, 0.5 + ZOOM_HALF_WIDTH + ZOOM_BIN_WIDTH, ZOOM_BIN_WIDTH
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(zoom["probability"], bins=bins, color="0.3")
    ax.axvline(THRESHOLD, color="0.2", linewidth=0.8)
    ax.set_xlabel("probability")
    ax.set_ylabel("count")
    ax.set_title(f"Zoom |p - 0.5| < {ZOOM_HALF_WIDTH:g} (n={len(zoom):,})")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_pixel_std_by_label(frame: pd.DataFrame, path: Path) -> None:
    """Within-group fraction per fixed bin. Raw counts hide the error groups."""
    plt = _use_agg()
    values_all = frame["pixel_std"].to_numpy(dtype=float)
    if values_all.size == 0 or float(np.min(values_all)) == float(np.max(values_all)):
        bins: int | np.ndarray = PIXEL_STD_BINS
    else:
        bins = np.linspace(float(np.min(values_all)), float(np.max(values_all)), PIXEL_STD_BINS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, label, title in (
        (axes[0], 1, "positives (FN vs TP)"),
        (axes[1], 0, "negatives (FP vs TN)"),
    ):
        group = frame.loc[frame["label"] == label]
        errors = ("FN", "TP") if label == 1 else ("FP", "TN")
        for name in errors:
            values = group.loc[group["error_type"] == name, "pixel_std"].to_numpy(dtype=float)
            n = int(values.size)
            if n == 0:
                ax.plot([], [], label=f"{name} (n=0)")
                continue
            weights = np.full(n, 1.0 / n)
            ax.hist(
                values,
                bins=bins,
                weights=weights,
                histtype="step",
                label=f"{name} (n={n})",
            )
        ax.axvline(LOW_TEXTURE_CUTOFF, color="0.2", linewidth=0.8, linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("pixel_std")
        ax.legend()
    axes[0].set_ylabel("within-group fraction per bin")
    fig.suptitle("Pixel std within label")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_center_border_2x2(frame: pd.DataFrame, path: Path) -> None:
    """2x2: rows = positives / negatives; columns = mean delta / std delta."""
    plt = _use_agg()
    work = frame.copy()
    work["delta_mean"] = work["center_mean"] - work["border_mean"]
    work["delta_std"] = work["center_std"] - work["border_std"]
    specs = (
        (0, 0, 1, "FN", "TP", "delta_mean", "positives: center_mean - border_mean"),
        (0, 1, 1, "FN", "TP", "delta_std", "positives: center_std - border_std"),
        (1, 0, 0, "FP", "TN", "delta_mean", "negatives: center_mean - border_mean"),
        (1, 1, 0, "FP", "TN", "delta_std", "negatives: center_std - border_std"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for row, col, label, a, b, column, title in specs:
        ax = axes[row, col]
        group = work.loc[work["label"] == label]
        data = [
            group.loc[group["error_type"] == a, column].to_numpy(),
            group.loc[group["error_type"] == b, column].to_numpy(),
        ]
        data = [arr if arr.size else np.array([np.nan]) for arr in data]
        ax.boxplot(data, tick_labels=[a, b], showfliers=False)
        ax.set_title(title)
        ax.axhline(0.0, color="0.5", linewidth=0.6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_gallery(
    rows: pd.DataFrame,
    image_dir: Path,
    path: Path,
    *,
    title: str,
    extension: str = ".tif",
) -> None:
    plt = _use_agg()
    from PIL import Image

    n = len(rows)
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat:
        ax.axis("off")
    for ax, (_, row) in zip(axes_flat, rows.iterrows(), strict=False):
        image_path = image_dir / f"{row['id']}{extension}"
        with Image.open(image_path) as image:
            array = np.asarray(image.convert("RGB"))
        ax.imshow(overlay_center_box(array))
        ax.set_title(
            f"{row['id'][:8]}…  p={float(row['probability']):.4f}\n"
            f"m={float(row['margin']):.4f}  std={float(row['pixel_std']):.1f}",
            fontsize=7,
        )
        ax.axis("off")
    fig.suptitle(f"{title} (n={n}, max {GALLERY_N})")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_all_figures(frame: pd.DataFrame, paths: ProjectPaths, tag: str) -> list[str]:
    writers = {
        "confusion": lambda p: save_confusion_figure(frame, p),
        "p_by_label": lambda p: save_probability_by_label(frame, p),
        "p_by_error_type": lambda p: save_probability_by_error_type(frame, p),
        "margin_correct_vs_error": lambda p: save_margin_correct_vs_error(frame, p),
        "p_zoom_near_threshold": lambda p: save_near_threshold_zoom(frame, p),
        "pixel_std_by_label": lambda p: save_pixel_std_by_label(frame, p),
        "center_border_2x2": lambda p: save_center_border_2x2(frame, p),
        "gallery_fn_confident": lambda p: save_gallery(
            rank_gallery(frame, "FN", descending_margin=True),
            paths.train_images,
            p,
            title="FN confident (margin descending)",
        ),
        "gallery_fp_confident": lambda p: save_gallery(
            rank_gallery(frame, "FP", descending_margin=True),
            paths.train_images,
            p,
            title="FP confident (margin descending)",
        ),
        "gallery_fn_boundary": lambda p: save_gallery(
            rank_gallery(frame, "FN", descending_margin=False),
            paths.train_images,
            p,
            title="FN boundary (margin ascending)",
        ),
        "gallery_fp_boundary": lambda p: save_gallery(
            rank_gallery(frame, "FP", descending_margin=False),
            paths.train_images,
            p,
            title="FP boundary (margin ascending)",
        ),
    }
    written: list[str] = []
    for stem, writer in writers.items():
        out = figure_path(paths, tag, stem)
        writer(out)
        written.append(str(out.relative_to(paths.root)))
    return written

