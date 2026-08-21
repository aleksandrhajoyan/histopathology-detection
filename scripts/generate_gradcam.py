"""Generate preregistered Phase 10 positive-logit Grad-CAM artifacts.

Canonical execution is intentionally explicit:

    .\\.venv\\Scripts\\python.exe scripts\\generate_gradcam.py --mode canonical

Verification uses ``--mode smoke --tag ... --output-dir ... --limit-per-group 1``.
Smoke output is noncanonical by construction and cannot target the canonical directories.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import PIL  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from torch import nn  # noqa: E402

from src.error_analysis import (  # noqa: E402
    CANONICAL_TAG,
    CSV_FLOAT_FORMAT,
    DEFAULT_ANALYSIS_BATCH_SIZE,
    GALLERY_N,
    SENTINEL_SAME_SHAPE_TOLERANCE,
    batch_window,
    pixel_sha256,
    rank_gallery,
    read_predictions_csv,
)
from src.gradcam import CAMDescriptors, describe_cam, generate_gradcam  # noqa: E402
from src.model import (  # noqa: E402
    RESNET18_BINARY_PARAMETER_COUNT,
    architecture_kwargs,
    build_model,
    count_parameters,
)
from src.split import load_split  # noqa: E402
from src.trainer import load_checkpoint, resolve_device  # noqa: E402
from src.transforms import build_val_transform  # noqa: E402
from src.utils import (  # noqa: E402
    DEFAULT_SEED,
    IMAGE_EXTENSION,
    ProjectPaths,
    deterministic_cudnn,
    get_paths,
    set_seed,
    sha256_file,
)

LOCKED_PREDICTIONS_SHA256 = "5d3a2f1c87dbf0eca5ef1ef1803e809f444f96273f9e0ba746200db72e2394f4"
LOCKED_CHECKPOINT_SHA256 = "f388fdec7cfea69c05fd30b24b2164edb1a9d16cce1302776c3285a50f052dcf"
LOCKED_SPLIT_SHA256 = "76c3787660b5cac4da63cf09c15163ab2854ba5b6b40c5aa1060efe97071559d"
LOCKED_EVALUATION_SHA256 = "2bc97976f852dd719b7ed3236e968951bb8c73d42bb69ddfef30adecf9429579"

GROUP_SPECS: tuple[tuple[str, str, bool], ...] = (
    ("fn_confident", "FN", True),
    ("fn_boundary", "FN", False),
    ("fp_confident", "FP", True),
    ("fp_boundary", "FP", False),
    ("tp_confident", "TP", True),
    ("tp_boundary", "TP", False),
    ("tn_confident", "TN", True),
    ("tn_boundary", "TN", False),
)
LAYER_SPECS: tuple[tuple[str, str, tuple[int, int]], ...] = (
    ("primary", "layer3[-1].conv2", (6, 6)),
    ("sensitivity", "layer4[-1].conv2", (3, 3)),
)
METRIC_COLUMNS: tuple[str, ...] = (
    "id",
    "group",
    "rank",
    "selection_rule",
    "label",
    "prediction",
    "error_type",
    "probability",
    "margin",
    "locked_logit",
    "target_logit",
    "layer_role",
    "layer_path",
    "feature_height",
    "feature_width",
    "cam_zero",
    "center_mass_fraction",
    "border_mass_fraction",
    "center_area_baseline",
    "center_mass_enrichment",
    "peak_y",
    "peak_x",
    "peak_in_center",
    "pixel_sha256",
    "cam_sha256",
    "split_index",
    "batch_start",
    "in_batch_position",
    "replay_batch_size",
)


class GradCAMProtocolError(RuntimeError):
    """Named failure when a locked Phase 10 contract is violated."""


@dataclass(frozen=True)
class ArtifactPaths:
    metrics: Path
    summary: Path
    galleries: tuple[Path, ...]
    presentation: Path

    def all(self) -> tuple[Path, ...]:
        return (self.metrics, self.summary, *self.galleries, self.presentation)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("canonical", "smoke"), required=True)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--limit-per-group", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def resolve_artifacts(
    paths: ProjectPaths,
    *,
    mode: str,
    tag: str,
    output_dir: Path | None,
) -> ArtifactPaths:
    stems = tuple(f"{tag}_gradcam_gallery_{group}.png" for group, _, _ in GROUP_SPECS[:4])
    if mode == "canonical":
        if tag != CANONICAL_TAG or output_dir is not None:
            raise GradCAMProtocolError(
                "canonical mode requires tag pretrained_resnet18 and canonical output directories"
            )
        return ArtifactPaths(
            paths.metrics_dir / f"{tag}_gradcam_metrics.csv",
            paths.metrics_dir / f"{tag}_gradcam_summary.json",
            tuple(paths.figures_dir / stem for stem in stems),
            paths.figures_dir / f"{tag}_gradcam_presentation_rank1.png",
        )
    if tag == CANONICAL_TAG or output_dir is None:
        raise GradCAMProtocolError(
            "smoke mode requires a noncanonical --tag and explicit --output-dir"
        )
    resolved = output_dir.resolve()
    if paths.metrics_dir.resolve() in (resolved, *resolved.parents) or paths.figures_dir.resolve() in (
        resolved,
        *resolved.parents,
    ):
        raise GradCAMProtocolError("smoke output directory must be outside canonical output trees")
    return ArtifactPaths(
        resolved / f"{tag}_gradcam_metrics.csv",
        resolved / f"{tag}_gradcam_summary.json",
        tuple(resolved / stem for stem in stems),
        resolved / f"{tag}_gradcam_presentation_rank1.png",
    )


def enforce_artifact_guard(artifacts: ArtifactPaths, *, force: bool) -> None:
    existing = [path for path in artifacts.all() if path.exists()]
    if existing and not force:
        names = "\n".join(f"  - {path}" for path in existing)
        raise GradCAMProtocolError(f"refusing to overwrite Grad-CAM artifacts:\n{names}")
    if force:
        for path in existing:
            path.unlink()


def _stable_selection(
    predictions: pd.DataFrame,
    error_type: str,
    *,
    descending_margin: bool,
    n: int,
) -> pd.DataFrame:
    selected = predictions.loc[predictions["error_type"] == error_type].sort_values(
        ["margin", "id"],
        ascending=[not descending_margin, True],
        kind="mergesort",
    )
    if len(selected) < n:
        raise GradCAMProtocolError(f"group {error_type} has only {len(selected)} rows, needs {n}")
    return selected.head(n).copy()


def derive_selections(
    predictions: pd.DataFrame,
    *,
    limit_per_group: int | None = None,
) -> pd.DataFrame:
    """Derive all canonical IDs first, then optionally truncate each group for smoke."""
    groups: list[pd.DataFrame] = []
    for group, error, descending in GROUP_SPECS:
        canonical = _stable_selection(
            predictions, error, descending_margin=descending, n=GALLERY_N
        )
        if error in ("FN", "FP"):
            locked = rank_gallery(predictions, error, descending_margin=descending)
            if canonical["id"].tolist() != locked["id"].tolist():
                raise GradCAMProtocolError(f"{group} does not reproduce Phase 9 rank_gallery")
        canonical.insert(0, "rank", np.arange(1, len(canonical) + 1, dtype=int))
        canonical.insert(0, "group", group)
        direction = "descending" if descending else "ascending"
        canonical.insert(
            2,
            "selection_rule",
            f"error_type={error}; margin {direction}; full id ascending; stable mergesort",
        )
        groups.append(canonical.head(limit_per_group) if limit_per_group else canonical)
    selected = pd.concat(groups, ignore_index=True)
    expected = (limit_per_group or GALLERY_N) * len(GROUP_SPECS)
    if len(selected) != expected or selected["id"].nunique() != expected:
        raise GradCAMProtocolError("selected IDs are not unique across the eight locked groups")
    return selected


def resolve_target_layer(model: nn.Module, path: str) -> nn.Module:
    if path == "layer3[-1].conv2":
        return model.layer3[-1].conv2  # type: ignore[attr-defined, no-any-return]
    if path == "layer4[-1].conv2":
        return model.layer4[-1].conv2  # type: ignore[attr-defined, no-any-return]
    raise KeyError(path)


def rebuild_model(checkpoint: dict[str, Any]) -> tuple[nn.Module, dict[str, Any]]:
    config = checkpoint["config"]
    model_cfg = config["model"]
    kwargs = checkpoint.get("model_kwargs")
    if not isinstance(kwargs, dict):
        kwargs = config.get("model_kwargs")
    if not isinstance(kwargs, dict):
        kwargs = architecture_kwargs(str(model_cfg["name"]), model_cfg)
    if kwargs != {"num_classes": 1}:
        raise GradCAMProtocolError(f"unexpected architecture kwargs: {kwargs}")
    model = build_model(str(model_cfg["name"]), **kwargs)
    result = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise GradCAMProtocolError(
            f"state_dict mismatch: {result.missing_keys}, {result.unexpected_keys}"
        )
    _, total = count_parameters(model)
    if total != RESNET18_BINARY_PARAMETER_COUNT:
        raise GradCAMProtocolError(
            f"parameter count {total} != {RESNET18_BINARY_PARAMETER_COUNT}"
        )
    return model, kwargs


def _load_window(
    val_df: pd.DataFrame,
    image_dir: Path,
    transform: Any,
    *,
    start: int,
    size: int,
) -> tuple[list[str], torch.Tensor, list[np.ndarray], list[int]]:
    ids: list[str] = []
    tensors: list[torch.Tensor] = []
    arrays: list[np.ndarray] = []
    labels: list[int] = []
    for index in range(start, start + size):
        row = val_df.iloc[index]
        image_id = str(row["id"])
        image_path = image_dir / f"{image_id}{IMAGE_EXTENSION}"
        if not image_path.is_file():
            raise FileNotFoundError(f"selected replay image not found: {image_path}")
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
            array = np.array(rgb, dtype=np.uint8)
            tensor = transform(rgb)
        ids.append(image_id)
        tensors.append(tensor)
        arrays.append(array)
        labels.append(int(row["label"]))
    return ids, torch.stack(tensors), arrays, labels


def _metric_row(
    selected: pd.Series,
    descriptors: CAMDescriptors,
    *,
    target_logit: float,
    layer_role: str,
    layer_path: str,
    feature_shape: tuple[int, int],
    split_index: int,
    start: int,
    position: int,
    replay_size: int,
) -> dict[str, Any]:
    return {
        "id": str(selected["id"]),
        "group": str(selected["group"]),
        "rank": int(selected["rank"]),
        "selection_rule": str(selected["selection_rule"]),
        "label": int(selected["label"]),
        "prediction": int(selected["prediction"]),
        "error_type": str(selected["error_type"]),
        "probability": float(selected["probability"]),
        "margin": float(selected["margin"]),
        "locked_logit": float(selected["logit"]),
        "target_logit": target_logit,
        "layer_role": layer_role,
        "layer_path": layer_path,
        "feature_height": feature_shape[0],
        "feature_width": feature_shape[1],
        **descriptors.to_dict(),
        "pixel_sha256": str(selected["pixel_sha256"]),
        "split_index": split_index,
        "batch_start": start,
        "in_batch_position": position,
        "replay_batch_size": replay_size,
    }


def generate_rows(
    selected: pd.DataFrame,
    val_df: pd.DataFrame,
    paths: ProjectPaths,
    model: nn.Module,
    device: torch.device,
    transform: Any,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    index_by_id = {str(image_id): int(index) for index, image_id in enumerate(val_df["id"])}
    if len(index_by_id) != len(val_df):
        raise GradCAMProtocolError("validation split contains duplicate IDs")
    rows: list[dict[str, Any]] = []
    primary_cams: dict[str, np.ndarray] = {}
    raw_images: dict[str, np.ndarray] = {}
    replay_checks: list[dict[str, Any]] = []

    for _, selected_row in selected.iterrows():
        image_id = str(selected_row["id"])
        if image_id not in index_by_id:
            raise GradCAMProtocolError(f"selected ID absent from validation split: {image_id}")
        split_index = index_by_id[image_id]
        start, position, replay_size = batch_window(
            split_index, len(val_df), DEFAULT_ANALYSIS_BATCH_SIZE
        )
        ids, batch, arrays, labels = _load_window(
            val_df, paths.train_images, transform, start=start, size=replay_size
        )
        if ids[position] != image_id or labels[position] != int(selected_row["label"]):
            raise GradCAMProtocolError(f"ID/label mismatch in replay window for {image_id}")
        array = arrays[position]
        decoded_hash = pixel_sha256(array)
        if decoded_hash != str(selected_row["pixel_sha256"]):
            raise GradCAMProtocolError(f"decoded pixel SHA mismatch for {image_id}")
        raw_images[image_id] = array
        device_batch = batch.to(device)

        for layer_role, layer_path, expected_shape in LAYER_SPECS:
            result = generate_gradcam(
                model, resolve_target_layer(model, layer_path), device_batch, position
            )
            probability = float(torch.sigmoid(torch.tensor(result.score)).item())
            logit_delta = abs(result.score - float(selected_row["logit"]))
            probability_delta = abs(probability - float(selected_row["probability"]))
            if (
                logit_delta > SENTINEL_SAME_SHAPE_TOLERANCE
                or probability_delta > SENTINEL_SAME_SHAPE_TOLERANCE
            ):
                raise GradCAMProtocolError(
                    f"locked logit/probability mismatch for {image_id}: "
                    f"{logit_delta=}, {probability_delta=}"
                )
            if (
                result.activation_shape[0] != replay_size
                or result.gradient_shape[0] != replay_size
            ):
                raise GradCAMProtocolError(
                    f"activation/gradient batch {result.activation_shape[0]}/"
                    f"{result.gradient_shape[0]} != replay window {replay_size}"
                )
            if result.feature_shape != expected_shape:
                raise GradCAMProtocolError(
                    f"{layer_path} shape {result.feature_shape} != {expected_shape}"
                )
            descriptors = describe_cam(result.cam)
            if descriptors.cam_zero != result.cam_zero:
                raise GradCAMProtocolError(f"zero-CAM disagreement for {image_id}")
            rows.append(
                _metric_row(
                    selected_row,
                    descriptors,
                    target_logit=result.score,
                    layer_role=layer_role,
                    layer_path=layer_path,
                    feature_shape=result.feature_shape,
                    split_index=split_index,
                    start=start,
                    position=position,
                    replay_size=replay_size,
                )
            )
            replay_checks.append(
                {
                    "id": image_id,
                    "layer": layer_path,
                    "logit_delta": logit_delta,
                    "probability_delta": probability_delta,
                    "pixel_sha256_ok": True,
                    "feature_shape_ok": True,
                }
            )
            if layer_role == "primary":
                primary_cams[image_id] = result.cam
        del device_batch
    frame = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    return frame, primary_cams, raw_images, replay_checks


def summarize_groups(metrics: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for layer_role, _, _ in LAYER_SPECS:
        layer_frame = metrics.loc[metrics["layer_role"] == layer_role]
        layer_summary: dict[str, Any] = {}
        for group, _, _ in GROUP_SPECS:
            subset = layer_frame.loc[layer_frame["group"] == group]
            nonzero = subset.loc[subset["cam_zero"] == 0]
            values = nonzero["center_mass_fraction"].to_numpy(dtype=float)
            peaks = nonzero["peak_in_center"].to_numpy(dtype=float)
            layer_summary[group] = {
                "n": int(len(subset)),
                "zero_count": int(subset["cam_zero"].sum()),
                "nonzero_n": int(len(nonzero)),
                "center_mass_median": float(np.median(values)) if values.size else None,
                "center_mass_q25": float(np.quantile(values, 0.25)) if values.size else None,
                "center_mass_q75": float(np.quantile(values, 0.75)) if values.size else None,
                "peak_in_center_fraction": float(peaks.mean()) if peaks.size else None,
            }
        summary[layer_role] = layer_summary
    return summary


def _plot_pair(ax_raw: Any, ax_cam: Any, image: np.ndarray, cam: np.ndarray, title: str) -> None:
    for axis in (ax_raw, ax_cam):
        axis.axis("off")
        axis.add_patch(
            Rectangle((31.5, 31.5), 32, 32, fill=False, edgecolor="cyan", linewidth=0.8)
        )
    ax_raw.imshow(image)
    ax_raw.set_title(f"raw\n{title}", fontsize=6)
    ax_cam.imshow(image)
    ax_cam.imshow(cam, cmap="magma", alpha=0.45, vmin=0.0, vmax=1.0)
    ax_cam.set_title(f"positive-logit Grad-CAM\n{title}", fontsize=6)


def save_gallery(
    rows: pd.DataFrame,
    raw_images: dict[str, np.ndarray],
    cams: dict[str, np.ndarray],
    path: Path,
) -> None:
    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    for axis in axes.ravel():
        axis.axis("off")
    for rank, (_, row) in enumerate(rows.iterrows()):
        image_id = str(row["id"])
        title = (
            f"{image_id[:8]}… rank={int(row['rank'])}\n"
            f"y={int(row['label'])} pred={int(row['prediction'])} "
            f"p={float(row['probability']):.4f}\n"
            f"m={float(row['margin']):.4f} {row['group']}"
        )
        row_index, pair_index = divmod(rank, 4)
        _plot_pair(
            axes[row_index, pair_index * 2],
            axes[row_index, pair_index * 2 + 1],
            raw_images[image_id],
            cams[image_id],
            title,
        )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)


def save_presentation(
    selected: pd.DataFrame,
    raw_images: dict[str, np.ndarray],
    cams: dict[str, np.ndarray],
    path: Path,
) -> None:
    rows = selected.loc[
        selected["group"].isin([group for group, _, _ in GROUP_SPECS[:4]])
        & (selected["rank"] == 1)
    ]
    fig, axes = plt.subplots(4, 2, figsize=(7, 12))
    for row_index, (_, row) in enumerate(rows.iterrows()):
        image_id = str(row["id"])
        title = (
            f"{image_id}  y={int(row['label'])} pred={int(row['prediction'])}\n"
            f"p={float(row['probability']):.4f} m={float(row['margin']):.4f} {row['group']}"
        )
        _plot_pair(axes[row_index, 0], axes[row_index, 1], raw_images[image_id], cams[image_id], title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)


def write_figures(
    selected: pd.DataFrame,
    raw_images: dict[str, np.ndarray],
    cams: dict[str, np.ndarray],
    artifacts: ArtifactPaths,
) -> None:
    for (group, _, _), path in zip(GROUP_SPECS[:4], artifacts.galleries, strict=True):
        save_gallery(selected.loc[selected["group"] == group], raw_images, cams, path)
    save_presentation(selected, raw_images, cams, artifacts.presentation)


def _versions() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": str(np.__version__),
        "pillow": str(PIL.__version__),
        "matplotlib": str(matplotlib.__version__),
        "cuda_runtime": str(torch.version.cuda),
        "cudnn": int(torch.backends.cudnn.version() or 0),
    }


def main() -> int:
    args = parse_args()
    paths = get_paths(Path(__file__).parent)
    tag = args.tag or CANONICAL_TAG
    if args.mode == "canonical" and args.limit_per_group is not None:
        raise GradCAMProtocolError("canonical mode cannot use --limit-per-group")
    if args.mode == "smoke" and (
        args.limit_per_group is None or not 1 <= args.limit_per_group <= GALLERY_N
    ):
        raise GradCAMProtocolError("smoke mode requires --limit-per-group in [1, 16]")
    artifacts = resolve_artifacts(
        paths, mode=args.mode, tag=tag, output_dir=args.output_dir
    )
    enforce_artifact_guard(artifacts, force=args.force)

    predictions_path = paths.metrics_dir / f"{CANONICAL_TAG}_predictions.csv"
    checkpoint_path = args.checkpoint or paths.checkpoints_dir / f"{CANONICAL_TAG}_best.pt"
    evaluation_path = paths.metrics_dir / f"{CANONICAL_TAG}_evaluation.json"
    error_summary_path = paths.metrics_dir / f"{CANONICAL_TAG}_error_summary.json"
    expected_hashes = {
        checkpoint_path: LOCKED_CHECKPOINT_SHA256,
        predictions_path: LOCKED_PREDICTIONS_SHA256,
        paths.val_split: LOCKED_SPLIT_SHA256,
        evaluation_path: LOCKED_EVALUATION_SHA256,
    }
    for path, expected in expected_hashes.items():
        actual = sha256_file(path)
        if actual != expected:
            raise GradCAMProtocolError(f"locked input hash mismatch for {path}: {actual}")

    predictions = read_predictions_csv(predictions_path)
    selected = derive_selections(predictions, limit_per_group=args.limit_per_group)
    _, val_df = load_split(paths.train_split, paths.val_split)
    counts = val_df["id"].astype(str).value_counts()
    if any(int(counts.get(image_id, 0)) != 1 for image_id in selected["id"]):
        raise GradCAMProtocolError("every selected ID must occur exactly once in validation split")

    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    model, model_kwargs = rebuild_model(checkpoint)
    seed = int(checkpoint["seed"])
    if seed != DEFAULT_SEED:
        raise GradCAMProtocolError(f"checkpoint seed {seed} != {DEFAULT_SEED}")
    set_seed(seed)
    device = resolve_device(args.device)
    model.to(device)
    transform = build_val_transform(checkpoint["config"]["data"]["normalization"])

    with deterministic_cudnn():
        metrics, cams, raw_images, replay_checks = generate_rows(
            selected, val_df, paths, model, device, transform
        )
    expected_rows = len(selected) * len(LAYER_SPECS)
    if len(metrics) != expected_rows:
        raise GradCAMProtocolError(f"metrics has {len(metrics)} rows, expected {expected_rows}")

    for path in artifacts.all():
        path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(
        artifacts.metrics,
        index=False,
        columns=METRIC_COLUMNS,
        float_format=CSV_FLOAT_FORMAT,
        lineterminator="\n",
    )
    write_figures(selected, raw_images, cams, artifacts)
    artifact_hashes = {
        path.name: sha256_file(path)
        for path in (artifacts.metrics, *artifacts.galleries, artifacts.presentation)
    }
    summary = {
        "tag": tag,
        "mode": args.mode,
        "canonical": args.mode == "canonical",
        "n_samples": int(len(selected)),
        "n_sample_layer_rows": int(len(metrics)),
        "ordered_selections": [
            {
                "id": str(row["id"]),
                "group": str(row["group"]),
                "rank": int(row["rank"]),
                "selection_rule": str(row["selection_rule"]),
            }
            for _, row in selected.iterrows()
        ],
        "group_summaries": summarize_groups(metrics),
        "provenance": {
            "seed": seed,
            "model_kwargs": model_kwargs,
            "parameter_count": RESNET18_BINARY_PARAMETER_COUNT,
            "target": "positive-class raw logit for every sample",
            "layers": [
                {"role": role, "path": path, "raw_feature_shape": list(shape)}
                for role, path, shape in LAYER_SPECS
            ],
            "gradcam": {
                "weights": "spatial mean of activation gradients per channel",
                "combination": "ReLU(weighted channel sum)",
                "zero_rule": "finite low-resolution maximum <= 0 becomes explicit all-zero CAM",
                "normalization": "divide nonzero low-resolution CAM by its maximum",
                "interpolation": "bilinear to 96x96",
                "align_corners": False,
                "clamp": "[0,1]",
                "cam_sha256_contract": (
                    "SHA-256 of row-major contiguous little-endian float32 96x96 CAM bytes"
                ),
            },
            "center": {
                "slice": "[32:64,32:64]",
                "area_baseline": 1.0 / 9.0,
                "zero_descriptors": "undefined fields serialize as JSON null / empty CSV",
                "peak": "numpy argmax, deterministic row-major first maximum",
            },
            "batch_replay": (
                "exact contiguous validation split window at batch size 64; final window 37; "
                "separate forward/backward for every selected sample and layer"
            ),
            "display": {"cmap": "magma", "alpha": 0.45, "vmin": 0.0, "vmax": 1.0},
            "determinism": {"cudnn_deterministic": True, "cudnn_benchmark": False},
            "input_hashes": {
                "checkpoint": sha256_file(checkpoint_path),
                "predictions_csv": sha256_file(predictions_path),
                "validation_split": sha256_file(paths.val_split),
                "evaluation_json": sha256_file(evaluation_path),
                "error_summary_json": sha256_file(error_summary_path),
            },
            "software": _versions(),
            "csv_float_format": CSV_FLOAT_FORMAT,
        },
        "verification_gates": {
            "selection_unique_and_locked": True,
            "strict_checkpoint_rebuild": True,
            "all_replay_checks_passed": all(
                row["logit_delta"] <= SENTINEL_SAME_SHAPE_TOLERANCE
                and row["probability_delta"] <= SENTINEL_SAME_SHAPE_TOLERANCE
                for row in replay_checks
            ),
            "all_cam_properties_passed": True,
            "replay_checks": replay_checks,
        },
        "artifact_hashes": artifact_hashes,
    }
    artifacts.summary.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"PASS: wrote {len(metrics)} non-training Grad-CAM rows ({args.mode})")
    for path in artifacts.all():
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
