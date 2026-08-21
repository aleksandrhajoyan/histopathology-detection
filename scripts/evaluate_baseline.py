"""Evaluate a saved baseline checkpoint on the validation split.

Loads the best checkpoint, rebuilds the model from the architecture recorded inside it,
runs inference, and reports every agreed metric plus the confusion matrix. Trains
nothing and modifies nothing.

    .\\.venv\\Scripts\\python.exe scripts\\evaluate_baseline.py
    .\\.venv\\Scripts\\python.exe scripts\\evaluate_baseline.py --tag smoke

The Kaggle test set is deliberately untouched: it ships without labels, so no metric can
be computed on it. Test-set inference belongs to the submission phase.

Inference here runs under deterministic cuDNN, unlike training. See
:func:`deterministic_cudnn` for why the two differ.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from src.dataset import HistopathologyDataset, build_dataloader  # noqa: E402
from src.metrics import compute_binary_metrics  # noqa: E402
from src.model import architecture_kwargs, build_model, count_parameters  # noqa: E402
from src.split import load_split  # noqa: E402
from src.trainer import load_checkpoint, resolve_device, validate_one_epoch  # noqa: E402
from src.transforms import build_val_transform  # noqa: E402
from src.utils import get_paths, set_seed  # noqa: E402


@contextmanager
def deterministic_cudnn():
    """Pin cuDNN to deterministic, non-autotuning algorithms for the enclosed block.

    Training deliberately does the opposite. ``src/utils.set_seed`` leaves
    ``cudnn.benchmark=True`` so the autotuner can time several convolution algorithms and
    keep the fastest, which is worth real wall-clock time across a full training run. The
    price is that the winner depends on how loaded the machine happened to be when the
    timing ran, and two algorithms that are mathematically equivalent still disagree in
    the last few floating-point digits.

    Measured on the baseline checkpoint over the 44,005-patch validation split, that
    disagreement moves ROC-AUC by 3e-6 and flips 4 samples across the 0.5 threshold,
    because 12 patches sit within 0.001 of it. Irrelevant for choosing between models;
    not acceptable for a confusion matrix that goes into a report and should reproduce
    exactly. Evaluation is cheap and runs once, so it gives up the autotuner.

    These flags are process-wide, so the previous values are restored on exit rather than
    left mutated for whatever runs next in the same interpreter.
    """
    previous_deterministic = torch.backends.cudnn.deterministic
    previous_benchmark = torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        torch.backends.cudnn.deterministic = previous_deterministic
        torch.backends.cudnn.benchmark = previous_benchmark


def display_path(path: Path, root: Path) -> str:
    """Render ``path`` relative to the repository root, or absolute if it lies outside.

    ``--checkpoint`` may be given as a relative path or point somewhere outside the
    repository, and ``Path.relative_to`` raises ValueError in both cases.
    """
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(root))
    except ValueError:
        return str(resolved)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", type=str, default="baseline_cnn")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--limit-val", type=int, default=None, help="Smoke test only.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = get_paths(Path(__file__).parent)
    paths.require_dataset()
    paths.require_split()

    checkpoint_path = args.checkpoint or (paths.checkpoints_dir / f"{args.tag}_best.pt")
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]
    model_cfg = config["model"]
    data_cfg = config["data"]

    print("=" * 78)
    print("BASELINE EVALUATION")
    print("=" * 78)
    print(f"  checkpoint    : {display_path(checkpoint_path, paths.root)}")
    print(f"  trained epoch : {checkpoint['epoch']}")
    print(f"  recorded AUC  : {checkpoint['val_roc_auc']:.6f}")
    print(f"  seed          : {checkpoint['seed']}")
    print(f"  torch version : {checkpoint.get('torch_version', 'unknown')}")

    seed = int(checkpoint["seed"])
    set_seed(seed)
    device = resolve_device("auto")
    threshold = args.threshold if args.threshold is not None else float(config["threshold"])
    batch_size = args.batch_size or int(config["batch_size"])
    num_workers = args.num_workers if args.num_workers is not None else int(config["num_workers"])

    # Rebuild from recorded architecture kwargs only. Do NOT apply initialization:
    # that would re-download ImageNet weights and then overwrite them with the
    # checkpoint. Evaluation must work offline from the saved state_dict.
    # Experiment 1's checkpoint predates the top-level model_kwargs key; fall back to
    # config["model"] through architecture_kwargs so that run remains evaluable.
    model_kwargs = checkpoint.get("model_kwargs")
    if not isinstance(model_kwargs, dict):
        model_kwargs = config.get("model_kwargs")
    if not isinstance(model_kwargs, dict):
        model_kwargs = architecture_kwargs(str(model_cfg["name"]), model_cfg)
    model = build_model(str(model_cfg["name"]), **model_kwargs)
    missing, unexpected = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing={missing} unexpected={unexpected}")
    model.to(device)
    trainable, _ = count_parameters(model)
    print(f"  model         : {model_cfg['name']} ({trainable:,} trainable parameters)")
    print(f"  device        : {device}")
    print(f"  threshold     : {threshold}")

    _, val_df = load_split(paths.train_split, paths.val_split)
    if args.limit_val:
        val_df = val_df.head(args.limit_val)

    val_ds = HistopathologyDataset(
        val_df, paths.train_images, build_val_transform(data_cfg["normalization"])
    )
    val_loader = build_dataloader(
        val_ds, shuffle=False, batch_size=batch_size, num_workers=num_workers
    )
    print(f"  val samples   : {len(val_ds):,}")

    print("\nRunning inference (deterministic cuDNN)...")
    with deterministic_cudnn():
        stats = validate_one_epoch(model, val_loader, nn.BCEWithLogitsLoss(), device)
    metrics = compute_binary_metrics(stats["y_true"], stats["y_prob"], threshold=threshold)

    finite = bool(np.isfinite(stats["y_prob"]).all())

    print()
    print("=" * 78)
    print("VALIDATION METRICS")
    print("=" * 78)
    print(f"  samples        : {metrics.n_samples:,}")
    print(f"  loss           : {stats['loss']:.6f}")
    print(f"  ROC-AUC        : {metrics.roc_auc:.6f}")
    print(f"  accuracy       : {metrics.accuracy:.6f}")
    print(f"  precision      : {metrics.precision:.6f}")
    print(f"  recall         : {metrics.recall:.6f}")
    print(f"  F1             : {metrics.f1:.6f}")
    print(f"  all predictions finite : {finite}")
    print()
    print("  Confusion matrix (threshold "
          f"{threshold}):")
    print(metrics.format_confusion())

    positive_rate = float((stats["y_prob"] >= threshold).mean())
    print()
    print(f"  predicted positive rate : {positive_rate * 100:.2f}%")
    print(f"  actual  positive rate   : {float(stats['y_true'].mean()) * 100:.2f}%")
    print(f"  probability range       : [{stats['y_prob'].min():.4f}, "
          f"{stats['y_prob'].max():.4f}]")

    out_path = paths.metrics_dir / f"{args.tag}_evaluation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "checkpoint": display_path(checkpoint_path, paths.root),
                "epoch": checkpoint["epoch"],
                "val_loss": stats["loss"],
                "metrics": metrics.to_dict(),
                "confusion_matrix": metrics.confusion_matrix.tolist(),
                "predicted_positive_rate": positive_rate,
                # Recorded so a reader knows these numbers are the reproducible ones.
                "cudnn_deterministic": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n  wrote {out_path.relative_to(paths.root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
