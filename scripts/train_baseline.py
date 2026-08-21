"""Train the CNN experiment described by configs/config.yaml.

Reads hyperparameters from the config, trains up to the configured number of epochs,
validates after each one, keeps the checkpoint with the best validation ROC-AUC, and
writes a per-epoch history CSV. Optional cosine learning-rate annealing and early
stopping are driven entirely by the config, so switching experiments does not mean
switching training scripts.

Artifacts are named after ``experiment.name`` in the config, which is what keeps one
experiment from overwriting another. Before anything is loaded or allocated, the run
refuses to start if ANY artifact for its tag already exists -- checkpoint, history CSV,
summary JSON, or evaluation JSON. The metrics files are committed evidence and the
checkpoint is not, so guarding the checkpoint alone would leave the committed files
unprotected on a fresh clone. ``--force`` deletes the whole stale set and reruns.

Full run of the configured experiment:
    .\\.venv\\Scripts\\python.exe scripts\\train_baseline.py

Short smoke test on a subset, under a throwaway name:
    .\\.venv\\Scripts\\python.exe scripts\\train_baseline.py --epochs 3 \\
        --limit-train 4000 --limit-val 2000 --tag smoke_converged

The ``--limit-*`` flags subsample the split reproducibly (stratification is preserved by
sampling per class with the run's seed). They exist for smoke testing only; a real
experiment uses every row.

When the config sets an explicit ``t_max``, ``--epochs`` bounds the loop but deliberately
does NOT retarget the cosine schedule: a smoke run then walks the first few steps of the
real schedule rather than a compressed imitation of it. When ``t_max`` is omitted it
defaults to the effective epoch count, so ``--epochs`` does determine the schedule length
in that case.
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
from src.model import (  # noqa: E402
    apply_initialization,
    architecture_kwargs,
    build_model,
    count_parameters,
)
from src.split import load_split  # noqa: E402
from src.trainer import (  # noqa: E402
    EarlyStopping,
    resolve_device,
    save_checkpoint,
    train_one_epoch,
    validate_one_epoch,
)
from src.transforms import build_train_transform, build_val_transform  # noqa: E402
from src.utils import ProjectPaths, get_paths, load_config, set_seed  # noqa: E402

HISTORY_COLUMNS = [
    "epoch",
    "train_loss",
    "val_loss",
    "val_roc_auc",
    "val_accuracy",
    "val_precision",
    "val_recall",
    "val_f1",
    # The rate this epoch was trained at, sampled before the first optimizer step and so
    # before the scheduler advances. For the constant-LR baseline the distinction is moot;
    # under a schedule it is the difference between recording what happened and what will
    # happen next.
    "learning_rate",
    "train_seconds",
    "val_seconds",
    "val_tn",
    "val_fp",
    "val_fn",
    "val_tp",
    # Consecutive epochs since the last best ROC-AUC, so the stopping decision is
    # auditable after the fact rather than only visible in the console log.
    "epochs_without_improvement",
]


def build_scheduler(
    optimizer: torch.optim.Optimizer, scheduler_cfg: dict | None, epochs: int
):
    """Construct the learning-rate schedule named in the config, or None.

    Only cosine annealing is wired up, because that is the only schedule an experiment
    has called for so far. An unrecognised name raises rather than silently training at a
    constant rate, which would quietly turn a scheduled experiment into a rerun of the
    baseline.

    ``step_per`` is validated rather than merely recorded. The epoch loop below hard-codes
    one ``scheduler.step()`` per epoch, so any other cadence in the config would describe
    a run that did not happen; that is a config error, not a preference to ignore.

    ``t_max`` defaults to ``epochs`` when the config omits it, which means ``--epochs``
    does set the schedule length for a config without an explicit ``t_max``. When the
    config states ``t_max``, it wins and ``--epochs`` only bounds the loop.
    """
    if not scheduler_cfg:
        return None
    name = str(scheduler_cfg.get("name", "none")).lower()
    if name in ("none", "constant", ""):
        return None
    if name != "cosine_annealing":
        raise ValueError(
            f"Unknown scheduler {name!r}. Supported: 'cosine_annealing', 'none'."
        )

    step_per = str(scheduler_cfg.get("step_per", "epoch")).lower()
    if step_per != "epoch":
        raise ValueError(
            f"Unsupported scheduler step_per {step_per!r}. The loop steps the schedule "
            "once per epoch after validation, so 'epoch' is the only honest value."
        )

    t_max = int(scheduler_cfg.get("t_max", epochs))
    if t_max != epochs:
        # Not fatal: a smoke run legitimately stops early while keeping the real
        # schedule. But a full run with a mismatched t_max is almost always a mistake.
        print(
            f"  NOTE          : scheduler t_max={t_max} differs from epochs={epochs}; "
            "the cosine is defined over t_max, so this run covers only part of it."
        )
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=t_max, eta_min=float(scheduler_cfg.get("eta_min", 0.0))
    )


def protected_artifacts(paths: ProjectPaths, tag: str) -> list[Path]:
    """Every file a run under ``tag`` owns, in the order a reader expects them.

    ``<tag>_evaluation.json`` is in the list even though training never writes it: it is
    produced by ``evaluate_baseline.py`` from the checkpoint this run would replace, so
    leaving it behind after a retrain would pair new weights with stale metrics.
    """
    return [
        paths.checkpoints_dir / f"{tag}_best.pt",
        paths.metrics_dir / f"{tag}_history.csv",
        paths.metrics_dir / f"{tag}_summary.json",
        paths.metrics_dir / f"{tag}_evaluation.json",
    ]


def enforce_artifact_guard(paths: ProjectPaths, tag: str, *, force: bool) -> bool:
    """Refuse to start, or clear the way. Returns True when the run may proceed.

    Guarding the checkpoint alone was not enough. Checkpoints are git-ignored while the
    three metrics files are committed, so on a fresh clone the only artifacts present are
    exactly the ones a checkpoint-only guard cannot see, and a rerun with a stale tag
    would silently overwrite the committed evidence it was meant to protect.

    Nothing is deleted without ``--force``, and nothing at all is touched on the refusal
    path: this runs before the split, the datasets, the model, and CUDA, so a refused run
    costs a few milliseconds and leaves the tree byte-identical.
    """
    existing = [path for path in protected_artifacts(paths, tag) if path.exists()]
    if not existing:
        return True

    if not force:
        print(f"\nRefusing to overwrite existing artifacts for tag {tag!r}:")
        for path in existing:
            print(f"  - {path.relative_to(paths.root)}")
        print("\nPass --force to delete these and redo the run, or --tag to name a "
              "different experiment.")
        return False

    print(f"\n--force: deleting {len(existing)} stale artifact(s) for tag {tag!r}")
    for path in existing:
        path.unlink()
        print(f"  removed {path.relative_to(paths.root)}")
    print("  NOTE: the deterministic evaluation must be rerun after training, via")
    print(f"        scripts\\evaluate_baseline.py --tag {tag}")
    return True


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
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Artifact name prefix. Defaults to experiment.name in the config.",
    )
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete every existing artifact for this tag and rerun, instead of refusing.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = get_paths(Path(__file__).parent)

    config = load_config(args.config or paths.config_file)
    training_cfg = config["training"]
    model_cfg = config["model"]
    loader_cfg = config["loader"]
    data_cfg = config["data"]
    scheduler_cfg = training_cfg.get("scheduler") or {}
    early_cfg = training_cfg.get("early_stopping") or {}

    tag = args.tag or str(config.get("experiment", {}).get("name", "experiment"))

    # Before require_dataset(), deliberately. A fresh clone carries the committed metrics
    # but not the raw images, so a guard placed after the dataset check would be
    # unreachable in exactly the situation it exists to cover.
    if not enforce_artifact_guard(paths, tag, force=args.force):
        return 1

    paths.require_dataset()
    paths.require_split()

    epochs = args.epochs if args.epochs is not None else int(training_cfg["epochs"])
    batch_size = args.batch_size or int(training_cfg["batch_size"])
    num_workers = (
        args.num_workers if args.num_workers is not None else int(loader_cfg["num_workers"])
    )
    seed = int(training_cfg["seed"])
    threshold = float(training_cfg.get("threshold", 0.5))

    early_stopping = (
        EarlyStopping(int(early_cfg["patience"]))
        if early_cfg.get("enabled", False)
        else None
    )

    set_seed(seed)
    device = resolve_device(training_cfg.get("device", "auto"))

    print("=" * 78)
    print(f"TRAINING  [{tag}]")
    print("=" * 78)
    print(f"  device        : {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"  seed          : {seed}")
    print(f"  max epochs    : {epochs}")
    print(f"  batch_size    : {batch_size}")
    print(f"  num_workers   : {num_workers}")
    print(f"  optimizer     : AdamW(lr={training_cfg['learning_rate']}, "
          f"weight_decay={training_cfg['weight_decay']})")
    print("  loss          : BCEWithLogitsLoss")
    print(f"  normalization : {data_cfg['normalization']}")
    if scheduler_cfg and str(scheduler_cfg.get("name", "none")).lower() != "none":
        print(f"  scheduler     : {scheduler_cfg['name']}(T_max={scheduler_cfg.get('t_max')}, "
              f"eta_min={scheduler_cfg.get('eta_min')}) stepped per "
              f"{scheduler_cfg.get('step_per', 'epoch')}")
    else:
        print("  scheduler     : none (constant learning rate)")
    if early_stopping is not None:
        print(f"  early stopping: patience {early_stopping.patience} on val_roc_auc (max)")
    else:
        print("  early stopping: disabled")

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
    # architecture_kwargs strips training-only keys (initialization) so evaluation can
    # rebuild from model_kwargs without downloading pretrained weights.
    model_name = str(model_cfg["name"])
    model_kwargs = architecture_kwargs(model_name, model_cfg)
    model = build_model(model_name, **model_kwargs)
    initialization = apply_initialization(model, name=model_name, model_cfg=model_cfg)
    model = model.to(device)
    trainable, total = count_parameters(model)
    print(f"  model         : {model_name} ({trainable:,} trainable / {total:,} total)")
    init_scheme = str(initialization.get("scheme", "random"))
    if init_scheme == "imagenet_pretrained":
        print(
            f"  initialization: {initialization['weights_name']} "
            f"(backbone only; fc randomly initialised)"
        )
    else:
        print(f"  initialization: {init_scheme}")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )
    scheduler = build_scheduler(optimizer, scheduler_cfg, epochs)

    # --- Output locations ---------------------------------------------------------
    paths.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    paths.metrics_dir.mkdir(parents=True, exist_ok=True)
    # Both were cleared by enforce_artifact_guard() above, which is the only place a
    # rerun is allowed to remove a previous run's evidence.
    checkpoint_path = paths.checkpoints_dir / f"{tag}_best.pt"
    history_path = paths.metrics_dir / f"{tag}_history.csv"

    run_config = {
        "tag": tag,
        "experiment": tag,
        "epochs": epochs,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "seed": seed,
        "threshold": threshold,
        "learning_rate": float(training_cfg["learning_rate"]),
        "weight_decay": float(training_cfg["weight_decay"]),
        "optimizer": "AdamW",
        "loss": "BCEWithLogitsLoss",
        "scheduler": dict(scheduler_cfg) if scheduler is not None else None,
        "early_stopping": dict(early_cfg) if early_stopping is not None else None,
        "model": dict(model_cfg),
        "model_kwargs": model_kwargs,
        "initialization": initialization,
        "data": dict(data_cfg),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "trainable_parameters": trainable,
        "device": str(device),
        # Recorded because it determines whether these numbers reproduce bit-for-bit.
        "determinism": {
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        },
    }

    # --- Epoch loop ---------------------------------------------------------------
    history: list[dict] = []
    best_auc = float("-inf")
    best_epoch = -1
    run_started = time.perf_counter()

    stopped_early = False
    for epoch in range(1, epochs + 1):
        print(f"\n--- epoch {epoch}/{epochs} ---", flush=True)

        # Sampled before the first optimizer step, so it is the rate this epoch is
        # actually trained at rather than the one the scheduler will move to afterwards.
        epoch_lr = optimizer.param_groups[0]["lr"]
        print(f"  learning rate : {epoch_lr:.6g}", flush=True)

        train_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            epoch=epoch, log_every=args.log_every,
        )
        val_stats = validate_one_epoch(model, val_loader, criterion, device)
        metrics = compute_binary_metrics(
            val_stats["y_true"], val_stats["y_prob"], threshold=threshold
        )

        improved = (
            early_stopping.update(metrics.roc_auc, epoch)
            if early_stopping is not None
            else metrics.roc_auc > best_auc
        )
        if improved:
            best_auc = metrics.roc_auc
            best_epoch = epoch

        row = {
            "epoch": epoch,
            "train_loss": round(train_stats["loss"], 6),
            "val_loss": round(val_stats["loss"], 6),
            "val_roc_auc": round(metrics.roc_auc, 6),
            "val_accuracy": round(metrics.accuracy, 6),
            "val_precision": round(metrics.precision, 6),
            "val_recall": round(metrics.recall, 6),
            "val_f1": round(metrics.f1, 6),
            "learning_rate": epoch_lr,
            "train_seconds": round(train_stats["seconds"], 2),
            "val_seconds": round(val_stats["seconds"], 2),
            "val_tn": metrics.tn,
            "val_fp": metrics.fp,
            "val_fn": metrics.fn,
            "val_tp": metrics.tp,
            "epochs_without_improvement": (
                early_stopping.num_bad_epochs if early_stopping is not None else 0
            ),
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

        if improved:
            save_checkpoint(
                checkpoint_path,
                model=model, optimizer=optimizer, scheduler=scheduler, epoch=epoch,
                val_roc_auc=metrics.roc_auc, config=run_config, seed=seed,
                extra={
                    "experiment": tag,
                    "model_kwargs": model_kwargs,
                    "initialization": initialization,
                    "metrics": metrics.to_dict(),
                    "learning_rate": epoch_lr,
                    "early_stopping_state": (
                        early_stopping.state() if early_stopping is not None else None
                    ),
                },
            )
            print(f"  new best val_roc_auc={best_auc:.6f} -> saved "
                  f"{checkpoint_path.relative_to(paths.root)}")
        elif early_stopping is not None:
            print(f"  no improvement ({early_stopping.num_bad_epochs}"
                  f"/{early_stopping.patience} epochs since best "
                  f"{early_stopping.best:.6f} at epoch {early_stopping.best_epoch})")

        if device.type == "cuda":
            peak = torch.cuda.max_memory_reserved(device) / 1024**2
            print(f"  peak GPU memory reserved: {peak:.0f} MiB")

        # Stepped after validation so the rate recorded above is the one just used.
        if scheduler is not None:
            scheduler.step()

        if early_stopping is not None and early_stopping.should_stop:
            stopped_early = True
            print(f"\nEarly stopping: {early_stopping.num_bad_epochs} consecutive epochs "
                  f"without a new best val_roc_auc (patience {early_stopping.patience}).")
            break

    total_seconds = time.perf_counter() - run_started

    print("\n" + "=" * 78)
    print("TRAINING COMPLETE")
    print("=" * 78)
    print(f"  total time        : {total_seconds / 60:.2f} min ({total_seconds:.1f} s)")
    print(f"  epochs run        : {len(history)} of {epochs} allowed"
          + (" (stopped early)" if stopped_early else ""))
    print(f"  best val_roc_auc  : {best_auc:.6f} at epoch {best_epoch}")
    if scheduler is not None:
        print(f"  final learning rate: {optimizer.param_groups[0]['lr']:.6g}")
    print(f"  checkpoint        : {checkpoint_path.relative_to(paths.root)}")
    print(f"  history           : {history_path.relative_to(paths.root)}")

    summary_path = paths.metrics_dir / f"{tag}_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "tag": tag,
                "best_val_roc_auc": best_auc,
                "best_epoch": best_epoch,
                "epochs_run": len(history),
                "epochs_allowed": epochs,
                "stopped_early": stopped_early,
                "early_stopping_state": (
                    early_stopping.state() if early_stopping is not None else None
                ),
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
