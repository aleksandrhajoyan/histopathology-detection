"""Train the baseline CNN.

Reads hyperparameters from configs/config.yaml, trains for the configured number of
epochs, validates after each one, keeps the checkpoint with the best validation ROC-AUC,
and writes a per-epoch history CSV.

Full baseline run:
    .\\.venv\\Scripts\\python.exe scripts\\train_baseline.py

One-epoch smoke test on a subset, writing to separate artifact names:
    .\\.venv\\Scripts\\python.exe scripts\\train_baseline.py --epochs 1 \\
        --limit-train 8000 --limit-val 4000 --tag smoke

The ``--limit-*`` flags subsample the split reproducibly (stratification is preserved by
sampling per class with the run's seed). They exist for smoke testing only; the full
experiment uses every row.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from src.dataset import HistopathologyDataset, build_dataloader  # noqa: E402
from src.metrics import compute_binary_metrics  # noqa: E402
from src.model import build_model, count_parameters  # noqa: E402
from src.split import load_split  # noqa: E402
from src.trainer import (  # noqa: E402
    resolve_device,
    save_checkpoint,
    train_one_epoch,
    validate_one_epoch,
)
from src.transforms import build_train_transform, build_val_transform  # noqa: E402
from src.utils import get_paths, load_config, set_seed  # noqa: E402

HISTORY_COLUMNS = [
    "epoch",
    "train_loss",
    "val_loss",
    "val_roc_auc",
    "val_accuracy",
    "val_precision",
    "val_recall",
    "val_f1",
    "learning_rate",
    "train_seconds",
    "val_seconds",
    "val_tn",
    "val_fp",
    "val_fn",
    "val_tp",
]


def stratified_subsample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Take ``n`` rows while preserving the class ratio, deterministically."""
    if n >= len(frame):
        return frame
    fraction = n / len(frame)
    parts = [
        group.sample(n=max(1, round(len(group) * fraction)), random_state=seed)
        for _, group in frame.groupby("label", sort=True)
    ]
    return pd.concat(parts).sort_values("id").reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--limit-train", type=int, default=None, help="Smoke test only.")
    parser.add_argument("--limit-val", type=int, default=None, help="Smoke test only.")
    parser.add_argument("--tag", type=str, default="baseline_cnn", help="Artifact name prefix.")
    parser.add_argument("--log-every", type=int, default=200)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = get_paths(Path(__file__).parent)
    paths.require_dataset()
    paths.require_split()

    config = load_config(args.config or paths.config_file)
    training_cfg = config["training"]
    model_cfg = config["model"]
    loader_cfg = config["loader"]
    data_cfg = config["data"]

    epochs = args.epochs if args.epochs is not None else int(training_cfg["epochs"])
    batch_size = args.batch_size or int(training_cfg["batch_size"])
    num_workers = args.num_workers if args.num_workers is not None else int(loader_cfg["num_workers"])
    seed = int(training_cfg["seed"])
    threshold = float(training_cfg.get("threshold", 0.5))

    set_seed(seed)
    device = resolve_device(training_cfg.get("device", "auto"))

    print("=" * 78)
    print(f"BASELINE TRAINING  [tag={args.tag}]")
    print("=" * 78)
    print(f"  device        : {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"  seed          : {seed}")
    print(f"  epochs        : {epochs}")
    print(f"  batch_size    : {batch_size}")
    print(f"  num_workers   : {num_workers}")
    print(f"  optimizer     : AdamW(lr={training_cfg['learning_rate']}, "
          f"weight_decay={training_cfg['weight_decay']})")
    print(f"  loss          : BCEWithLogitsLoss")
    print(f"  normalization : {data_cfg['normalization']}")

    # --- Data -------------------------------------------------------------------
    train_df, val_df = load_split(paths.train_split, paths.val_split)
    if args.limit_train:
        train_df = stratified_subsample(train_df, args.limit_train, seed)
    if args.limit_val:
        val_df = stratified_subsample(val_df, args.limit_val, seed)

    train_ds = HistopathologyDataset(
        train_df, paths.train_images, build_train_transform(data_cfg["normalization"])
    )
    val_ds = HistopathologyDataset(
        val_df, paths.train_images, build_val_transform(data_cfg["normalization"])
    )
    train_loader = build_dataloader(
        train_ds, shuffle=True, batch_size=batch_size, num_workers=num_workers,
        persistent_workers=bool(loader_cfg.get("persistent_workers", False)), seed=seed,
    )
    val_loader = build_dataloader(
        val_ds, shuffle=False, batch_size=batch_size, num_workers=num_workers,
        persistent_workers=bool(loader_cfg.get("persistent_workers", False)),
    )
    print(f"  train samples : {len(train_ds):,} ({len(train_loader):,} batches)")
    print(f"  val samples   : {len(val_ds):,} ({len(val_loader):,} batches)")

    # --- Model, loss, optimizer ---------------------------------------------------
    model = build_model(
        model_cfg["name"],
        in_channels=int(model_cfg["in_channels"]),
        num_classes=int(model_cfg["num_classes"]),
        dropout=float(model_cfg["dropout"]),
    ).to(device)
    trainable, total = count_parameters(model)
    print(f"  model         : {model_cfg['name']} ({trainable:,} trainable parameters)")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )

    # --- Output locations ---------------------------------------------------------
    paths.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    paths.metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = paths.checkpoints_dir / f"{args.tag}_best.pt"
    history_path = paths.metrics_dir / f"{args.tag}_history.csv"

    run_config = {
        "tag": args.tag,
        "epochs": epochs,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "seed": seed,
        "threshold": threshold,
        "learning_rate": float(training_cfg["learning_rate"]),
        "weight_decay": float(training_cfg["weight_decay"]),
        "optimizer": "AdamW",
        "loss": "BCEWithLogitsLoss",
        "model": dict(model_cfg),
        "data": dict(data_cfg),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "trainable_parameters": trainable,
    }

    # --- Epoch loop ---------------------------------------------------------------
    history: list[dict] = []
    best_auc = float("-inf")
    best_epoch = -1
    run_started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        print(f"\n--- epoch {epoch}/{epochs} ---", flush=True)
        train_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            epoch=epoch, log_every=args.log_every,
        )
        val_stats = validate_one_epoch(model, val_loader, criterion, device)
        metrics = compute_binary_metrics(
            val_stats["y_true"], val_stats["y_prob"], threshold=threshold
        )

        current_lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "train_loss": round(train_stats["loss"], 6),
            "val_loss": round(val_stats["loss"], 6),
            "val_roc_auc": round(metrics.roc_auc, 6),
            "val_accuracy": round(metrics.accuracy, 6),
            "val_precision": round(metrics.precision, 6),
            "val_recall": round(metrics.recall, 6),
            "val_f1": round(metrics.f1, 6),
            "learning_rate": current_lr,
            "train_seconds": round(train_stats["seconds"], 2),
            "val_seconds": round(val_stats["seconds"], 2),
            "val_tn": metrics.tn,
            "val_fp": metrics.fp,
            "val_fn": metrics.fn,
            "val_tp": metrics.tp,
        }
        history.append(row)

        print(f"  train_loss={row['train_loss']:.4f}  val_loss={row['val_loss']:.4f}  "
              f"{metrics.format_summary()}")
        print(f"  train {train_stats['seconds']:.1f}s | val {val_stats['seconds']:.1f}s")

        # History is rewritten every epoch, so a crashed run still leaves usable data.
        with open(history_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS)
            writer.writeheader()
            writer.writerows(history)

        if metrics.roc_auc > best_auc:
            best_auc = metrics.roc_auc
            best_epoch = epoch
            save_checkpoint(
                checkpoint_path,
                model=model, optimizer=optimizer, epoch=epoch,
                val_roc_auc=metrics.roc_auc, config=run_config, seed=seed,
                extra={"metrics": metrics.to_dict()},
            )
            print(f"  new best val_roc_auc={best_auc:.6f} -> saved "
                  f"{checkpoint_path.relative_to(paths.root)}")

        if device.type == "cuda":
            peak = torch.cuda.max_memory_reserved(device) / 1024**2
            print(f"  peak GPU memory reserved: {peak:.0f} MiB")

    total_seconds = time.perf_counter() - run_started

    print("\n" + "=" * 78)
    print("TRAINING COMPLETE")
    print("=" * 78)
    print(f"  total time        : {total_seconds / 60:.2f} min ({total_seconds:.1f} s)")
    print(f"  best val_roc_auc  : {best_auc:.6f} at epoch {best_epoch}")
    print(f"  checkpoint        : {checkpoint_path.relative_to(paths.root)}")
    print(f"  history           : {history_path.relative_to(paths.root)}")

    summary_path = paths.metrics_dir / f"{args.tag}_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "tag": args.tag,
                "best_val_roc_auc": best_auc,
                "best_epoch": best_epoch,
                "total_seconds": total_seconds,
                "config": run_config,
                "history": history,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"  summary           : {summary_path.relative_to(paths.root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
