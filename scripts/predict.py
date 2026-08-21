"""CLI for Phase 8 standalone inference of one local 96x96 TIFF.

    .\\.venv\\Scripts\\python.exe scripts\\predict.py path\\to\\patch.tif
    .\\.venv\\Scripts\\python.exe scripts\\predict.py path\\to\\patch.tif --json

Default checkpoint is ``outputs/checkpoints/pretrained_resnet18_best.pt``. There is no
threshold override, no config YAML path, and no output file. Errors go to stderr.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.predict import (  # noqa: E402
    PredictionError,
    PredictionResult,
    load_inference,
    predict_image,
    result_to_dict,
)
from src.trainer import resolve_device  # noqa: E402
from src.utils import get_paths  # noqa: E402

DEFAULT_CHECKPOINT_NAME = "pretrained_resnet18_best.pt"
CLI_JSON_KEYS: tuple[str, ...] = (
    "batch_size",
    "checkpoint",
    "checkpoint_sha256",
    "device",
    "disclaimers",
    "epoch",
    "image",
    "logit",
    "margin",
    "model_name",
    "normalization",
    "positive_probability",
    "predicted_class_score",
    "prediction",
    "prediction_description",
    "prediction_name",
    "threshold",
)


def display_path(path: Path, root: Path) -> str:
    """Render ``path`` relative to the repository root, or absolute if it lies outside."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(root))
    except ValueError:
        return str(resolved)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to one .tif / .tiff patch.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint path. Default: outputs/checkpoints/pretrained_resnet18_best.pt",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Device: auto, cpu, or cuda (default: auto).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON only to stdout. Errors still go to stderr.",
    )
    return parser.parse_args()


def format_human(
    result: PredictionResult,
    *,
    image_display: str,
    checkpoint_display: str,
) -> str:
    lines = [
        f"image                         : {image_display}",
        f"checkpoint                    : {checkpoint_display}",
        f"checkpoint sha256             : {result.checkpoint_sha256}",
        f"model                         : {result.model_name}",
        f"epoch                         : {result.epoch}",
        f"normalization                 : {result.normalization}",
        f"device                        : {result.device}",
        f"batch size                    : {result.batch_size}",
        f"logit                         : {result.logit:.17g}",
        f"positive-class model score    : {result.positive_probability:.17g}",
        f"threshold                     : {result.threshold:.17g}",
        f"prediction                    : {result.prediction_name}",
        f"description                   : {result.prediction_description}",
        f"predicted-class score (uncalibrated) : {result.predicted_class_score:.17g}",
        f"margin                        : {result.margin:.17g}",
        "",
        "Disclaimers:",
    ]
    lines.extend(f"- {item}" for item in result_to_dict(result)["disclaimers"])
    return "\n".join(lines) + "\n"


def cli_payload(
    result: PredictionResult,
    *,
    image_path: Path,
    checkpoint_path: Path,
) -> dict[str, object]:
    payload = result_to_dict(result)
    payload["image"] = str(image_path.resolve())
    payload["checkpoint"] = str(checkpoint_path.resolve())
    if set(payload) != set(CLI_JSON_KEYS):
        raise PredictionError(f"CLI JSON key set drifted: {sorted(payload)}")
    return payload


def main() -> int:
    args = parse_args()
    paths = get_paths(Path(__file__).parent)
    checkpoint_path = args.checkpoint or (paths.checkpoints_dir / DEFAULT_CHECKPOINT_NAME)
    try:
        device = resolve_device(args.device)
        loaded = load_inference(checkpoint_path, device=device)
        result = predict_image(loaded, args.image)
        if args.json:
            sys.stdout.write(
                json.dumps(
                    cli_payload(
                        result,
                        image_path=Path(args.image),
                        checkpoint_path=checkpoint_path,
                    ),
                    sort_keys=True,
                    ensure_ascii=True,
                )
                + "\n"
            )
        else:
            sys.stdout.write(
                format_human(
                    result,
                    image_display=display_path(Path(args.image), paths.root),
                    checkpoint_display=display_path(checkpoint_path, paths.root),
                )
            )
        return 0
    except (PredictionError, FileNotFoundError, RuntimeError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
