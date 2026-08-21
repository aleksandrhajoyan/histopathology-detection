"""Standalone inference for one local 96x96 histopathology TIFF.

Side-effect-free library: no argparse, no printing on import, no ``__main__``, no
repository path assumptions, and no config YAML loading. Callers supply an explicit
checkpoint path and image path.

Batch size 1 is the canonical standalone semantics. Phase 6 measured small deterministic
numerical differences between batch size 1 and the validation windows (64; last remainder
37), because different shapes may select different deterministic cuDNN kernels. A result
here is therefore deterministic for fixed batch size 1 and must not be claimed
byte-identical to the locked Phase 6 predictions CSV.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from PIL import Image
from torch import nn

from src.model import architecture_kwargs, build_model, count_parameters
from src.trainer import load_checkpoint
from src.transforms import build_val_transform
from src.utils import IMAGE_CHANNELS, IMAGE_SIZE, deterministic_cudnn, sha256_file

ALLOWED_IMAGE_SUFFIXES = {".tif", ".tiff"}
EXPECTED_PIL_SIZE = (IMAGE_SIZE, IMAGE_SIZE)
EXPECTED_CHW = (IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
EXPECTED_BCHW = (1, IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
EXPECTED_LOGIT_SHAPE = (1, 1)
BATCH_SIZE = 1

POSITIVE_NAME = "positive"
NEGATIVE_NAME = "negative"
POSITIVE_DESCRIPTION = "metastatic tissue predicted in central 32x32 region"
NEGATIVE_DESCRIPTION = "metastatic tissue not predicted in central 32x32 region"

SCORE_DISCLAIMER = "Model scores are not calibrated clinical probabilities."
BATCH_SHAPE_DISCLAIMER = (
    "Batch-size-1 scores need not be byte-identical to validation batch-64/37 scores."
)

RESULT_JSON_KEYS: tuple[str, ...] = (
    "batch_size",
    "checkpoint_sha256",
    "device",
    "disclaimers",
    "epoch",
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

REQUIRED_CHECKPOINT_FIELDS = ("config", "model_state_dict", "epoch", "seed")


class PredictionError(RuntimeError):
    """Named failure when a standalone-inference contract is violated."""


@dataclass(frozen=True)
class LoadedInference:
    """Checkpoint-derived model, preprocessing, and reporting contract."""

    model: nn.Module
    device: torch.device
    model_name: str
    model_kwargs: Mapping[str, Any]
    epoch: int
    seed: int
    threshold: float
    normalization: str
    n_parameters: int
    checkpoint_path: Path
    checkpoint_sha256: str


@dataclass(frozen=True)
class PredictionResult:
    """Deterministic batch-size-1 inference result. No ``confidence`` field."""

    logit: float
    positive_probability: float
    threshold: float
    prediction: int
    prediction_name: str
    prediction_description: str
    predicted_class_score: float
    margin: float
    batch_size: int
    model_name: str
    epoch: int
    normalization: str
    device: str
    checkpoint_sha256: str


def result_disclaimers(threshold: float) -> list[str]:
    """Deterministic disclaimer list for human and JSON output.

    The threshold sentence uses the checkpoint value, formatted with ``.17g``.
    Canonical 0.5 therefore still displays as ``0.5``.
    """
    rendered = format(float(threshold), ".17g")
    return [
        SCORE_DISCLAIMER,
        (
            f"Threshold {rendered} is taken from the checkpoint and is not claimed "
            "optimal."
        ),
        BATCH_SHAPE_DISCLAIMER,
    ]


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PredictionError(f"checkpoint {name} must be a mapping")
    return value


def _require_finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise PredictionError(f"{name} is not finite: {value!r}")
    return value


def _require_int(value: Any, name: str, path: Path) -> int:
    if isinstance(value, bool):
        raise PredictionError(f"checkpoint {path} has invalid {name}: {value!r}")
    try:
        converted = int(value)
    except (TypeError, ValueError) as exc:
        raise PredictionError(
            f"checkpoint {path} has invalid {name}: {value!r}"
        ) from exc
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return converted
    if as_float != float(converted):
        raise PredictionError(f"checkpoint {path} has invalid {name}: {value!r}")
    return converted


def sigmoid_logit(logit: float) -> float:
    """Stable scalar sigmoid matching ``torch.sigmoid`` on a single finite logit."""
    if logit >= 0.0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def classify_probability(
    probability: float,
    threshold: float,
    *,
    logit: float,
    model_name: str,
    epoch: int,
    normalization: str,
    device: str,
    checkpoint_sha256: str,
) -> PredictionResult:
    """Build a result from a finite probability using ``p >= threshold``."""
    p = _require_finite(float(probability), "positive_probability")
    t = _require_finite(float(threshold), "threshold")
    if not 0.0 <= t <= 1.0:
        raise PredictionError(f"threshold {t} is outside [0, 1]")
    if not 0.0 <= p <= 1.0:
        raise PredictionError(f"positive_probability {p} is outside [0, 1]")
    _require_finite(float(logit), "logit")
    prediction = int(p >= t)
    if prediction == 1:
        name = POSITIVE_NAME
        description = POSITIVE_DESCRIPTION
        predicted_class_score = p
    else:
        name = NEGATIVE_NAME
        description = NEGATIVE_DESCRIPTION
        predicted_class_score = 1.0 - p
    return PredictionResult(
        logit=float(logit),
        positive_probability=p,
        threshold=t,
        prediction=prediction,
        prediction_name=name,
        prediction_description=description,
        predicted_class_score=float(predicted_class_score),
        margin=abs(p - t),
        batch_size=BATCH_SIZE,
        model_name=str(model_name),
        epoch=int(epoch),
        normalization=str(normalization),
        device=str(device),
        checkpoint_sha256=str(checkpoint_sha256),
    )


def classify_logit(
    logit: float,
    threshold: float,
    *,
    model_name: str,
    epoch: int,
    normalization: str,
    device: str,
    checkpoint_sha256: str,
) -> PredictionResult:
    """Reject non-finite logits, then classify ``sigmoid(logit)``."""
    finite_logit = _require_finite(float(logit), "logit")
    probability = sigmoid_logit(finite_logit)
    return classify_probability(
        probability,
        threshold,
        logit=finite_logit,
        model_name=model_name,
        epoch=epoch,
        normalization=normalization,
        device=device,
        checkpoint_sha256=checkpoint_sha256,
    )


def resolve_model_kwargs(
    checkpoint: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Same fallback as evaluation: checkpoint, then config, then architecture_kwargs."""
    model_cfg = _require_mapping(config.get("model"), "config.model")
    model_name = str(model_cfg.get("name", ""))
    if not model_name:
        raise PredictionError("checkpoint config.model.name is missing")
    model_kwargs = checkpoint.get("model_kwargs")
    if not isinstance(model_kwargs, dict):
        model_kwargs = config.get("model_kwargs")
    if not isinstance(model_kwargs, dict):
        try:
            model_kwargs = architecture_kwargs(model_name, model_cfg)
        except Exception as exc:
            raise PredictionError(
                f"cannot resolve architecture kwargs for {model_name!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
    return dict(model_kwargs)


def load_inference(checkpoint_path: Path | str, *, device: torch.device) -> LoadedInference:
    """Load a local checkpoint, rebuild architecture-only, and apply ``strict=True``.

    Rebuild architecture only from the checkpoint and load the saved state dict.
    ImageNet initialisation is never applied, so this path stays offline.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise PredictionError(f"checkpoint not found: {path}")
    digest = sha256_file(path)
    try:
        checkpoint = load_checkpoint(path, map_location="cpu")
    except PredictionError:
        raise
    except Exception as exc:
        raise PredictionError(
            f"failed to load checkpoint {path}: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(checkpoint, dict):
        raise PredictionError(f"checkpoint {path} did not unpickle as a mapping")
    missing_fields = [name for name in REQUIRED_CHECKPOINT_FIELDS if name not in checkpoint]
    if missing_fields:
        raise PredictionError(f"checkpoint {path} missing fields {missing_fields}")

    config = _require_mapping(checkpoint["config"], "config")
    model_cfg = _require_mapping(config.get("model"), "config.model")
    data_cfg = _require_mapping(config.get("data"), "config.data")
    model_name = str(model_cfg.get("name", ""))
    if not model_name:
        raise PredictionError(f"checkpoint {path} has empty config.model.name")
    normalization = str(data_cfg.get("normalization", ""))
    if not normalization:
        raise PredictionError(f"checkpoint {path} has empty config.data.normalization")
    try:
        threshold = float(config["threshold"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PredictionError(f"checkpoint {path} has an invalid threshold") from exc
    _require_finite(threshold, "threshold")
    if not 0.0 <= threshold <= 1.0:
        raise PredictionError(f"checkpoint threshold {threshold} is outside [0, 1]")
    try:
        epoch = _require_int(checkpoint["epoch"], "epoch", path)
        seed = _require_int(checkpoint["seed"], "seed", path)
    except PredictionError:
        raise
    except (TypeError, ValueError, RuntimeError) as exc:
        raise PredictionError(
            f"checkpoint {path} has invalid epoch/seed: {type(exc).__name__}: {exc}"
        ) from exc

    model_kwargs = resolve_model_kwargs(checkpoint, config)
    try:
        model = build_model(model_name, **model_kwargs)
    except (TypeError, ValueError, RuntimeError, KeyError) as exc:
        raise PredictionError(
            f"failed to rebuild {model_name!r} from {path}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    state_dict = checkpoint["model_state_dict"]
    if not isinstance(state_dict, dict):
        raise PredictionError(
            f"checkpoint {path} model_state_dict is not a mapping"
        )
    try:
        load_result = model.load_state_dict(state_dict, strict=True)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise PredictionError(
            f"failed to load state_dict from {path}: {type(exc).__name__}: {exc}"
        ) from exc
    missing_keys = list(getattr(load_result, "missing_keys", ()))
    unexpected_keys = list(getattr(load_result, "unexpected_keys", ()))
    if missing_keys or unexpected_keys:
        raise PredictionError(
            f"state_dict mismatch for {path}: missing={missing_keys} "
            f"unexpected={unexpected_keys}"
        )
    model.to(device)
    model.eval()
    _, n_parameters = count_parameters(model)
    return LoadedInference(
        model=model,
        device=device,
        model_name=model_name,
        model_kwargs=model_kwargs,
        epoch=epoch,
        seed=seed,
        threshold=threshold,
        normalization=normalization,
        n_parameters=int(n_parameters),
        checkpoint_path=path,
        checkpoint_sha256=digest,
    )


def load_image_tensor(image_path: Path | str, transform: Any) -> torch.Tensor:
    """Decode one TIFF to RGB, require native 96x96, and apply the validation transform.

    Never resizes, crops, pads, or substitutes placeholder pixels.
    """
    path = Path(image_path)
    suffix = path.suffix.lower()
    if suffix not in ALLOWED_IMAGE_SUFFIXES:
        raise PredictionError(
            f"unsupported image extension {path.suffix!r} for {path}; "
            f"accepted suffixes: {sorted(ALLOWED_IMAGE_SUFFIXES)}"
        )
    if not path.is_file():
        raise PredictionError(f"image file not found: {path}")
    try:
        with Image.open(path) as image:
            converted = image.convert("RGB")
            size = converted.size
            if size != EXPECTED_PIL_SIZE:
                raise PredictionError(
                    f"image {path} has size {size}, expected {EXPECTED_PIL_SIZE}"
                )
            tensor = transform(converted)
    except PredictionError:
        raise
    except Exception as exc:
        raise PredictionError(
            f"failed to decode image {path}: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(tensor, torch.Tensor):
        raise PredictionError(f"transform did not return a tensor for {path}")
    if tensor.dtype != torch.float32:
        raise PredictionError(
            f"transformed tensor for {path} has dtype {tensor.dtype}, expected float32"
        )
    if tuple(tensor.shape) != EXPECTED_CHW:
        raise PredictionError(
            f"transformed tensor for {path} has shape {tuple(tensor.shape)}, "
            f"expected {EXPECTED_CHW}"
        )
    return tensor


def run_inference(loaded: LoadedInference, image_chw: torch.Tensor) -> PredictionResult:
    """Forward one CHW tensor at batch size 1 under ``deterministic_cudnn``."""
    if not isinstance(image_chw, torch.Tensor):
        raise PredictionError(
            f"inference input is {type(image_chw).__name__}, expected a tensor"
        )
    if image_chw.dtype != torch.float32:
        raise PredictionError(
            f"inference input has dtype {image_chw.dtype}, expected float32"
        )
    if tuple(image_chw.shape) != EXPECTED_CHW:
        raise PredictionError(
            f"inference input has shape {tuple(image_chw.shape)}, expected {EXPECTED_CHW}"
        )
    if not bool(torch.isfinite(image_chw).all().item()):
        raise PredictionError("inference input contains non-finite values")
    batch = image_chw.unsqueeze(0).to(loaded.device)
    if tuple(batch.shape) != EXPECTED_BCHW:
        raise PredictionError(
            f"batched input has shape {tuple(batch.shape)}, expected {EXPECTED_BCHW}"
        )
    loaded.model.eval()
    with deterministic_cudnn(), torch.inference_mode():
        logits = loaded.model(batch)
    if tuple(logits.shape) != EXPECTED_LOGIT_SHAPE:
        raise PredictionError(
            f"model emitted shape {tuple(logits.shape)}, expected {EXPECTED_LOGIT_SHAPE}"
        )
    logit = float(logits[0, 0].item())
    probability = float(torch.sigmoid(logits)[0, 0].item())
    return classify_probability(
        probability,
        loaded.threshold,
        logit=logit,
        model_name=loaded.model_name,
        epoch=loaded.epoch,
        normalization=loaded.normalization,
        device=str(loaded.device),
        checkpoint_sha256=loaded.checkpoint_sha256,
    )


def checkpoint_val_transform(loaded: LoadedInference) -> Any:
    """Build the checkpoint validation transform, wrapping policy failures."""
    try:
        return build_val_transform(loaded.normalization)
    except PredictionError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise PredictionError(
            f"checkpoint {loaded.checkpoint_path} has invalid normalization "
            f"{loaded.normalization!r}: {type(exc).__name__}: {exc}"
        ) from exc


def predict_image(loaded: LoadedInference, image_path: Path | str) -> PredictionResult:
    """Load one TIFF with the checkpoint transform and run batch-size-1 inference."""
    transform = checkpoint_val_transform(loaded)
    tensor = load_image_tensor(image_path, transform)
    return run_inference(loaded, tensor)


def result_to_dict(result: PredictionResult) -> dict[str, Any]:
    """JSON-safe mapping with a stable key set and no timestamp."""
    payload: dict[str, Any] = {
        "batch_size": int(result.batch_size),
        "checkpoint_sha256": str(result.checkpoint_sha256),
        "device": str(result.device),
        "disclaimers": result_disclaimers(result.threshold),
        "epoch": int(result.epoch),
        "logit": float(result.logit),
        "margin": float(result.margin),
        "model_name": str(result.model_name),
        "normalization": str(result.normalization),
        "predicted_class_score": float(result.predicted_class_score),
        "prediction": int(result.prediction),
        "prediction_description": str(result.prediction_description),
        "prediction_name": str(result.prediction_name),
        "positive_probability": float(result.positive_probability),
        "threshold": float(result.threshold),
    }
    if set(payload) != set(RESULT_JSON_KEYS):
        raise PredictionError(
            f"result JSON key set drifted: {sorted(payload)} != {list(RESULT_JSON_KEYS)}"
        )
    return payload


def result_to_json(result: PredictionResult) -> str:
    """Deterministic JSON: sorted keys, no timestamp, trailing newline."""
    return json.dumps(result_to_dict(result), sort_keys=True, ensure_ascii=True) + "\n"
