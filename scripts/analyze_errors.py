"""Phase 6 error analysis of a frozen checkpoint on the validation split.

Trains nothing. Does not download ImageNet weights. Does not tune the threshold.

Full canonical run (Gate 0 against the committed evaluation JSON):

    .\\.venv\\Scripts\\python.exe scripts\\analyze_errors.py --tag pretrained_resnet18

Partial smoke (non-canonical; Gate 0 skipped and marked):

    .\\.venv\\Scripts\\python.exe scripts\\analyze_errors.py --tag smoke_error_analysis \\
        --limit-val 257 --force

``--limit-val`` with ``--tag pretrained_resnet18`` is refused. A full validation pass
under any other tag is also refused: Gate 0 is mandatory for the complete split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from src.error_analysis import (  # noqa: E402
    CANONICAL_TAG,
    CSV_FLOAT_FORMAT,
    GALLERY_N,
    GATE0_LOSS_CSV_TOLERANCE,
    GATE0_LOSS_IN_MEMORY_TOLERANCE,
    GATE0_METRIC_TOLERANCE,
    LOW_TEXTURE_CUTOFF,
    NEAR_THRESHOLD_CUTS,
    PREDICTION_COLUMNS,
    PROBABILITY_BIN_WIDTH,
    SENTINEL_BATCH1_LOGIT_SANITY,
    SENTINEL_BATCH1_PROB_SANITY,
    SENTINEL_SAME_SHAPE_TOLERANCE,
    THRESHOLD,
    ZOOM_BIN_WIDTH,
    ZOOM_HALF_WIDTH,
    IdentifiedAnalysisDataset,
    assign_columns,
    batch_window,
    build_analysis_dataloader,
    center_border_by_label,
    compare_gate0,
    enforce_analysis_guard,
    low_texture_negative_rates,
    near_threshold_counts,
    read_predictions_csv,
    reconstruction_loss,
    sentinel_indices,
    write_all_figures,
    write_predictions_csv,
)
from src.metrics import compute_binary_metrics  # noqa: E402
from src.model import architecture_kwargs, build_model, count_parameters  # noqa: E402
from src.split import load_split  # noqa: E402
from src.trainer import load_checkpoint, resolve_device  # noqa: E402
from src.transforms import build_val_transform  # noqa: E402
from src.utils import (  # noqa: E402
    deterministic_cudnn,
    get_paths,
    set_seed,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tag",
        type=str,
        required=True,
        help="Output prefix. Canonical analysis must use pretrained_resnet18.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Defaults to outputs/checkpoints/pretrained_resnet18_best.pt.",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None, help="Smoke test only.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete existing error-analysis artifacts for this tag and rerun.",
    )
    return parser.parse_args()


def resolve_mode(tag: str, limit_val: int | None) -> str:
    if limit_val is not None:
        if tag == CANONICAL_TAG:
            raise SystemExit(
                "Refusing --limit-val with --tag pretrained_resnet18: a subset cannot "
                "satisfy canonical Gate 0. Use a smoke tag such as smoke_error_analysis."
            )
        return "smoke"
    if tag != CANONICAL_TAG:
        raise SystemExit(
            "A full validation analysis must use --tag pretrained_resnet18 so Gate 0 "
            "can run against the committed evaluation JSON."
        )
    return "canonical"


def rebuild_model(checkpoint: dict) -> tuple[nn.Module, dict]:
    config = checkpoint["config"]
    model_cfg = config["model"]
    model_kwargs = checkpoint.get("model_kwargs")
    if not isinstance(model_kwargs, dict):
        model_kwargs = config.get("model_kwargs")
    if not isinstance(model_kwargs, dict):
        model_kwargs = architecture_kwargs(str(model_cfg["name"]), model_cfg)
    model = build_model(str(model_cfg["name"]), **model_kwargs)
    missing, unexpected = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing={missing} unexpected={unexpected}")
    return model, model_kwargs


def collect_predictions(
    model: nn.Module,
    loader,
    device: torch.device,
) -> tuple[pd.DataFrame, float]:
    """Run eval inference. Returns the unsorted frame in loader order, plus GPU val loss."""
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    ids: list[str] = []
    logits: list[float] = []
    probabilities: list[float] = []
    labels: list[int] = []
    stats_rows: list[dict] = []
    running_loss = 0.0
    n_seen = 0
    with torch.no_grad():
        for batch_ids, images, targets, batch_stats in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            batch_logits = model(images)
            loss = criterion(batch_logits, targets)
            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            n_seen += batch_size
            ids.extend(batch_ids)
            logits.extend(batch_logits.detach().float().cpu().numpy().ravel().tolist())
            probabilities.extend(
                torch.sigmoid(batch_logits).detach().float().cpu().numpy().ravel().tolist()
            )
            labels.extend(targets.detach().float().cpu().numpy().ravel().astype(int).tolist())
            stats_rows.extend(batch_stats)
    frame = pd.DataFrame(
        {
            "id": ids,
            "label": labels,
            "logit": logits,
            "probability": probabilities,
            "pixel_mean": [row["pixel_mean"] for row in stats_rows],
            "pixel_std": [row["pixel_std"] for row in stats_rows],
            "center_mean": [row["center_mean"] for row in stats_rows],
            "center_std": [row["center_std"] for row in stats_rows],
            "border_mean": [row["border_mean"] for row in stats_rows],
            "border_std": [row["border_std"] for row in stats_rows],
            "low_texture": [int(row["low_texture"]) for row in stats_rows],
            "pixel_sha256": [row["pixel_sha256"] for row in stats_rows],
        }
    )
    frame = assign_columns(frame, threshold=THRESHOLD)
    return frame, running_loss / max(n_seen, 1)


def _forward_logits(
    model: nn.Module, batch: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = model(batch)
    probabilities = torch.sigmoid(logits)
    return logits.detach().float().cpu().reshape(-1), probabilities.detach().float().cpu().reshape(
        -1
    )


def run_sentinels(
    dataset: IdentifiedAnalysisDataset,
    model: nn.Module,
    device: torch.device,
    reference_frame: pd.DataFrame,
    *,
    batch_size: int,
) -> list[dict]:
    """Same-shape batch replay is the acceptance gate; batch=1 is diagnostic only."""
    n = len(dataset)
    records = []
    by_id = reference_frame.set_index("id", drop=False)
    model.eval()
    with torch.no_grad():
        for index in sentinel_indices(n):
            start, position, this_size = batch_window(index, n, batch_size)
            replay_ids: list[str] = []
            tensors: list[torch.Tensor] = []
            labels: list[torch.Tensor] = []
            stats_list: list[dict] = []
            for offset in range(this_size):
                image_id, tensor, label, stats = dataset[start + offset]
                replay_ids.append(image_id)
                tensors.append(tensor)
                labels.append(label)
                stats_list.append(stats)
            original_inference_batch_size = int(this_size)
            replay_batch_size = int(this_size)
            if original_inference_batch_size != replay_batch_size:
                raise RuntimeError(
                    "same-shape replay size mismatch: "
                    f"original_inference_batch_size={original_inference_batch_size} "
                    f"!= replay_batch_size={replay_batch_size}"
                )
            stacked = torch.stack(tensors).to(device)
            replay_logits, replay_probs = _forward_logits(model, stacked)
            image_id = replay_ids[position]
            stats = stats_list[position]
            label = labels[position]
            same_logit = float(replay_logits[position].item())
            same_prob = float(replay_probs[position].item())

            single = tensors[position].unsqueeze(0).to(device)
            one_logits, one_probs = _forward_logits(model, single)
            one_logit = float(one_logits[0].item())
            one_prob = float(one_probs[0].item())

            row = by_id.loc[image_id]
            if isinstance(row, pd.DataFrame):
                raise RuntimeError(f"duplicate id in predictions frame: {image_id}")
            ref_logit = float(row["logit"])
            ref_prob = float(row["probability"])
            id_ok = str(row["id"]) == str(image_id)
            label_ok = int(row["label"]) == int(label.item())
            pixel_ok = str(row["pixel_sha256"]) == str(stats["pixel_sha256"])
            same_logit_delta = abs(ref_logit - same_logit)
            same_prob_delta = abs(ref_prob - same_prob)
            one_logit_delta = abs(ref_logit - one_logit)
            one_prob_delta = abs(ref_prob - one_prob)
            passed = (
                id_ok
                and label_ok
                and pixel_ok
                and same_logit_delta <= SENTINEL_SAME_SHAPE_TOLERANCE
                and same_prob_delta <= SENTINEL_SAME_SHAPE_TOLERANCE
            )
            records.append(
                {
                    "split_index": int(index),
                    "id": str(image_id),
                    "batch_start": int(start),
                    "in_batch_position": int(position),
                    "configured_batch_size": int(batch_size),
                    "original_inference_batch_size": original_inference_batch_size,
                    "replay_batch_size": replay_batch_size,
                    "label_ok": bool(id_ok and label_ok),
                    "pixel_sha256_ok": bool(pixel_ok),
                    "same_shape_logit_delta": same_logit_delta,
                    "same_shape_probability_delta": same_prob_delta,
                    "same_shape_tolerance": SENTINEL_SAME_SHAPE_TOLERANCE,
                    "batch1_logit_delta": one_logit_delta,
                    "batch1_probability_delta": one_prob_delta,
                    "batch1_is_diagnostic_only": True,
                    "batch1_sanity_logit": SENTINEL_BATCH1_LOGIT_SANITY,
                    "batch1_sanity_probability": SENTINEL_BATCH1_PROB_SANITY,
                    "batch1_within_optional_sanity": bool(
                        one_logit_delta <= SENTINEL_BATCH1_LOGIT_SANITY
                        and one_prob_delta <= SENTINEL_BATCH1_PROB_SANITY
                    ),
                    "passed": bool(passed),
                }
            )
    return records


def provenance_block(
    *,
    checkpoint_path: Path,
    evaluation_path: Path | None,
    val_split_path: Path,
    csv_path: Path,
    mode: str,
    gate0: dict,
    gate_s: dict,
) -> dict:
    evaluation_sha = sha256_file(evaluation_path) if evaluation_path and evaluation_path.is_file() else None
    return {
        "mode": mode,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "evaluation_json_sha256": evaluation_sha,
        "val_split_sha256": sha256_file(val_split_path),
        "predictions_csv_sha256": sha256_file(csv_path),
        "threshold": THRESHOLD,
        "normalization": "imagenet",
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "low_texture_cutoff": f"pixel_std < {LOW_TEXTURE_CUTOFF:g}",
        "center_slice": "[32:64,32:64]",
        "gallery_n": GALLERY_N,
        "probability_bin_width": PROBABILITY_BIN_WIDTH,
        "zoom_half_width": ZOOM_HALF_WIDTH,
        "zoom_bin_width": ZOOM_BIN_WIDTH,
        "near_threshold_cuts": list(NEAR_THRESHOLD_CUTS),
        "csv_float_format": CSV_FLOAT_FORMAT,
        "prediction_columns": list(PREDICTION_COLUMNS),
        "gate0": gate0,
        "gate_s": gate_s,
    }


def main() -> int:
    args = parse_args()
    mode = resolve_mode(args.tag, args.limit_val)
    paths = get_paths(Path(__file__).parent)
    paths.require_dataset()
    paths.require_split()

    if not enforce_analysis_guard(paths, args.tag, force=args.force):
        return 1

    checkpoint_path = args.checkpoint or (
        paths.checkpoints_dir / f"{CANONICAL_TAG}_best.pt"
    )
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]
    data_cfg = config["data"]
    seed = int(checkpoint["seed"])
    set_seed(seed)
    device = resolve_device("auto")
    batch_size = args.batch_size or int(config["batch_size"])
    num_workers = (
        args.num_workers if args.num_workers is not None else int(config["num_workers"])
    )

    print("=" * 78)
    print(f"ERROR ANALYSIS  [{args.tag}]  mode={mode}")
    print("=" * 78)
    if mode == "smoke":
        print("  NON-CANONICAL: Gate 0 skipped (subset)")
    print(f"  checkpoint    : {checkpoint_path.relative_to(paths.root)}")
    print(f"  device        : {device}")
    print(f"  threshold     : {THRESHOLD}")
    print("  initialization: not applied (rebuild from model_kwargs + state_dict)")

    model, model_kwargs = rebuild_model(checkpoint)
    model.to(device)
    trainable, _ = count_parameters(model)
    print(f"  model         : {config['model']['name']} ({trainable:,} trainable)")
    print(f"  model_kwargs  : {model_kwargs}")

    _, val_df = load_split(paths.train_split, paths.val_split)
    if args.limit_val is not None:
        val_df = val_df.head(args.limit_val)
    dataset = IdentifiedAnalysisDataset(
        val_df, paths.train_images, build_val_transform(data_cfg["normalization"])
    )
    loader = build_analysis_dataloader(
        dataset, batch_size=batch_size, num_workers=num_workers
    )
    print(f"  val samples   : {len(dataset):,}")

    print("\nRunning inference (deterministic cuDNN, ids in-batch)...")
    csv_path = paths.metrics_dir / f"{args.tag}_predictions.csv"
    with deterministic_cudnn():
        frame, gpu_loss = collect_predictions(model, loader, device)
        sentinel_records = run_sentinels(
            dataset, model, device, frame, batch_size=batch_size
        )

    metrics = compute_binary_metrics(
        frame["label"].to_numpy(), frame["probability"].to_numpy(), threshold=THRESHOLD
    )
    pred_rate = float((frame["probability"] >= THRESHOLD).mean())
    print(f"  {metrics.format_summary()}")
    print(metrics.format_confusion())

    gate0: dict = {
        "ran": False,
        "skipped_reason": None,
        "in_memory_ok": None,
        "csv_ok": None,
        "failures": [],
    }
    if mode == "canonical":
        evaluation_path = paths.metrics_dir / f"{CANONICAL_TAG}_evaluation.json"
        reference = json.loads(evaluation_path.read_text(encoding="utf-8"))
        mem_fail = compare_gate0(
            reference=reference,
            metrics=metrics,
            val_loss=gpu_loss,
            predicted_positive_rate=pred_rate,
            loss_tolerance=GATE0_LOSS_IN_MEMORY_TOLERANCE,
            metric_tolerance=GATE0_METRIC_TOLERANCE,
        )
        gate0 = {
            "ran": True,
            "skipped_reason": None,
            "in_memory_ok": not mem_fail,
            "csv_ok": None,
            "failures": list(mem_fail),
            "in_memory_val_loss": gpu_loss,
            "csv_val_loss": None,
        }
        if mem_fail:
            print("GATE 0 FAILED (in-memory):")
            for item in mem_fail:
                print(f"  - {item}")
            return 1
        print("  Gate 0 in-memory PASS")
    else:
        gate0["skipped_reason"] = "NON-CANONICAL: Gate 0 skipped (subset)"
        print(f"  {gate0['skipped_reason']}")

    failed_sentinels = [row for row in sentinel_records if not row["passed"]]
    gate_s = {
        "ran": True,
        "canonical": mode == "canonical",
        "n_sentinels": len(sentinel_records),
        "passed": not failed_sentinels,
        "acceptance": (
            "same-shape replay of the original inference batch; "
            "id/label/checksum exact; logit and probability |delta| <= 1e-7"
        ),
        "batch1_note": (
            "batch=1 is diagnostic only and does not decide PASS/FAIL. "
            "Different batch shapes may select different deterministic cuDNN kernels."
        ),
        "records": sentinel_records,
    }
    if failed_sentinels:
        print("GATE S FAILED:")
        for row in failed_sentinels:
            print(f"  - {row}")
        return 1
    print(
        "  Gate S PASS (same-shape replay; id/label/checksum exact; "
        "p/logit <= 1e-7). batch=1 is diagnostic only."
    )
    for row in sentinel_records:
        print(
            f"    split_index={row['split_index']} "
            f"replay_batch_size={row['replay_batch_size']} "
            f"in_batch_position={row['in_batch_position']} "
            f"same_shape logit_delta={row['same_shape_logit_delta']:.3e} "
            f"p_delta={row['same_shape_probability_delta']:.3e} "
            f"| batch1 diagnostic logit_delta={row['batch1_logit_delta']:.3e} "
            f"p_delta={row['batch1_probability_delta']:.3e}"
        )

    write_predictions_csv(frame, csv_path)
    reloaded = read_predictions_csv(csv_path)
    csv_metrics = compute_binary_metrics(
        reloaded["label"].to_numpy(),
        reloaded["probability"].to_numpy(),
        threshold=THRESHOLD,
    )
    csv_loss = reconstruction_loss(reloaded["logit"].to_numpy(), reloaded["label"].to_numpy())
    csv_rate = float((reloaded["probability"] >= THRESHOLD).mean())

    if mode == "canonical":
        csv_fail = compare_gate0(
            reference=reference,
            metrics=csv_metrics,
            val_loss=csv_loss,
            predicted_positive_rate=csv_rate,
            loss_tolerance=GATE0_LOSS_CSV_TOLERANCE,
            metric_tolerance=GATE0_METRIC_TOLERANCE,
        )
        gate0["csv_ok"] = not csv_fail
        gate0["csv_val_loss"] = csv_loss
        gate0["failures"] = list(gate0["failures"]) + [f"csv:{item}" for item in csv_fail]
        if csv_fail:
            print("GATE 0 FAILED (CSV round-trip):")
            for item in csv_fail:
                print(f"  - {item}")
            return 1
        print("  Gate 0 CSV PASS")
        print("  Gate 0 PASS")

    figures = write_all_figures(reloaded, paths, args.tag)
    evaluation_path = paths.metrics_dir / f"{CANONICAL_TAG}_evaluation.json"
    summary = {
        "tag": args.tag,
        "mode": mode,
        "n_samples": int(len(reloaded)),
        "metrics": csv_metrics.to_dict(),
        "predicted_positive_rate": csv_rate,
        "low_texture": low_texture_negative_rates(reloaded),
        "center_border": center_border_by_label(reloaded),
        "near_threshold": near_threshold_counts(reloaded),
        "figures": figures,
        "provenance": provenance_block(
            checkpoint_path=checkpoint_path,
            evaluation_path=evaluation_path if evaluation_path.is_file() else None,
            val_split_path=paths.val_split,
            csv_path=csv_path,
            mode=mode,
            gate0=gate0,
            gate_s=gate_s,
        ),
    }
    # predictions SHA is in provenance; rewrite after summary? SHA of CSV is already
    # computed after the CSV was finished and does not include the summary.
    summary_path = paths.metrics_dir / f"{args.tag}_error_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"  wrote {csv_path.relative_to(paths.root)}")
    print(f"  wrote {summary_path.relative_to(paths.root)}")
    for relative in figures:
        print(f"  wrote {relative}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
