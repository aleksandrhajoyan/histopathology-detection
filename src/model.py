"""Model registry for histopathologic cancer detection.

Two architectures live here. ``BaselineCNN`` is the from-scratch reference (93,601
parameters). ``resnet18`` is the Phase 5 transfer-learning system: an unmodified
torchvision ResNet18 whose 1000-class ``fc`` is replaced by a single raw logit.

Both emit one raw logit per image and never apply a sigmoid. Training uses
``BCEWithLogitsLoss``, which fuses the sigmoid into the loss via the log-sum-exp trick
and is numerically stable for large-magnitude logits; a separate ``Sigmoid`` +
``BCELoss`` can underflow to a zero gradient. Anything needing probabilities (metrics,
inference) applies ``torch.sigmoid`` to the output explicitly.

Checkpoint contract
-------------------
``build_model`` constructs architecture only. It never downloads or applies ImageNet
weights. Training may then call ``apply_initialization`` to load
``ResNet18_Weights.IMAGENET1K_V1`` into the backbone. Evaluation rebuilds from the
checkpoint's ``model_kwargs`` and loads the saved ``state_dict`` with ``strict=True``.
That split exists so deterministic evaluation cannot silently hit the network.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import torch
from torch import nn

BASELINE_DROPOUT = 0.2
BASELINE_WIDTHS: tuple[int, ...] = (32, 64, 128)

# torchvision ResNet-18 with the 1000-class fc (513,000 params) replaced by Linear(512, 1)
# (513 params): 11,689,512 - 513,000 + 513. Verified at construction time, not assumed.
RESNET18_BINARY_PARAMETER_COUNT = 11_177_025

RESNET18_WEIGHTS_ENUM = "IMAGENET1K_V1"

# Constructor kwargs that rebuild the architecture. Pretrained-weight keys are deliberately
# absent: they belong to apply_initialization, which evaluation must never call.
MODEL_ARCHITECTURE_KEYS: dict[str, tuple[tuple[str, Callable[[Any], Any]], ...]] = {
    "baseline_cnn": (
        ("in_channels", int),
        ("num_classes", int),
        ("dropout", float),
    ),
    "resnet18": (("num_classes", int),),
}


class PretrainedWeightError(RuntimeError):
    """Named failure when ImageNet weights cannot be resolved or do not fit the model."""


class ConvBlock(nn.Module):
    """Conv -> BatchNorm -> ReLU -> MaxPool, halving the spatial resolution.

    The convolution omits its bias term because the BatchNorm immediately after it
    subtracts a learned per-channel mean, which makes a convolution bias redundant: any
    constant it adds is cancelled before the activation. Dropping it removes parameters
    that could never influence the output.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineCNN(nn.Module):
    """Three-block CNN producing a single logit per image.

    This is deliberately a small, plain convolutional network trained from random
    initialisation. Its job is to be a reference point, not to be competitive: every later
    architecture is judged by how much it improves on the number this model produces.

    The three blocks each halve the spatial resolution, 96 -> 48 -> 24 -> 12, while
    doubling channel width 32 -> 64 -> 128. A global average pool then collapses the
    12x12 map to a single 128-vector, which keeps the classifier head at 129 parameters
    instead of the ~2.4M a flattened 128x12x12 linear layer would need.

    Args:
        in_channels: Input channels; 3 for the RGB patches.
        num_classes: Output logits. 1 for binary classification with BCEWithLogitsLoss.
        dropout: Dropout probability applied to the pooled feature vector.
        widths: Output channels of each convolutional block.

    Shape:
        input ``[B, 3, 96, 96]`` -> output ``[B, 1]`` of raw logits.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        dropout: float = BASELINE_DROPOUT,
        widths: tuple[int, ...] = BASELINE_WIDTHS,
    ) -> None:
        super().__init__()
        if not widths:
            raise ValueError("widths must contain at least one block width")

        blocks: list[nn.Module] = []
        channels = in_channels
        for width in widths:
            blocks.append(ConvBlock(channels, width))
            channels = width
        self.features = nn.Sequential(*blocks)

        # Global average pooling makes the head independent of input resolution, so the
        # same head still works if a later experiment changes the patch size.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)  # raw logits, no sigmoid


def build_resnet18(*, num_classes: int = 1, **kwargs: Any) -> nn.Module:
    """Unmodified torchvision ResNet18 with a single-logit head and no pretrained weights.

    The 7x7-stride-2 stem is left unchanged so ImageNet stem weights remain compatible.
    Extra kwargs (including ``weights``) are rejected: passing a Weights enum here would
    make evaluation download ImageNet checkpoints, which the rebuild path must not do.
    """
    if kwargs:
        raise TypeError(
            "resnet18 architecture rebuild does not accept "
            f"{sorted(kwargs)}. Pretrained weights are applied only by "
            "apply_initialization, never by build_model."
        )
    if int(num_classes) < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")

    from torchvision.models import resnet18

    backbone = resnet18(weights=None)
    in_features = int(backbone.fc.in_features)
    # Replace the 1000-class ImageNet head. No dropout: adding one would be an extra
    # architectural variable against BaselineCNN, whose 0.2 dropout is part of that
    # network's definition rather than a protocol to copy.
    backbone.fc = nn.Linear(in_features, int(num_classes))
    return backbone


def architecture_kwargs(name: str, model_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Extract constructor kwargs for ``build_model``.

    Ignores training-only keys such as ``initialization``. Missing required keys raise
    rather than substituting defaults that would silently change the architecture.
    """
    if name not in MODEL_ARCHITECTURE_KEYS:
        raise KeyError(
            f"Unknown model {name!r}. Available: {sorted(MODEL_ARCHITECTURE_KEYS)}"
        )
    kwargs: dict[str, Any] = {}
    for key, caster in MODEL_ARCHITECTURE_KEYS[name]:
        if key not in model_cfg:
            raise KeyError(f"model.{key} is required to rebuild {name!r}")
        kwargs[key] = caster(model_cfg[key])
    return kwargs


def build_model(name: str = "baseline_cnn", **kwargs: Any) -> nn.Module:
    """Construct a model by name, so scripts do not hardcode a class.

    Always architecture-only. Never downloads weights.
    """
    models: dict[str, Callable[..., nn.Module]] = {
        "baseline_cnn": BaselineCNN,
        "resnet18": build_resnet18,
    }
    if name not in models:
        raise KeyError(f"Unknown model {name!r}. Available: {sorted(models)}")
    return models[name](**kwargs)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cached_weight_path(url: str) -> Path:
    filename = Path(urlparse(url).path).name
    return Path(torch.hub.get_dir()) / "checkpoints" / filename


def apply_initialization(
    model: nn.Module,
    *,
    name: str,
    model_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Load training-time initialisation. Evaluation must never call this.

    ``baseline_cnn`` uses random (seeded) initialisation. ``resnet18`` requires
    ``model.initialization.scheme: imagenet_pretrained`` with enum ``IMAGENET1K_V1``.
    The 1000-class ``fc`` weights are dropped because the head was already replaced.
    """
    init_cfg = model_cfg.get("initialization") or {}
    if not isinstance(init_cfg, Mapping):
        raise TypeError("model.initialization must be a mapping when present")
    scheme = str(init_cfg.get("scheme", "random")).lower()

    if name == "baseline_cnn":
        if scheme not in ("random", "none", ""):
            raise ValueError(
                f"baseline_cnn does not support initialization scheme {scheme!r}"
            )
        return {"scheme": "random"}

    if name != "resnet18":
        raise KeyError(f"No initialization policy for model {name!r}")

    if scheme != "imagenet_pretrained":
        raise ValueError(
            "resnet18 training requires model.initialization.scheme="
            f"'imagenet_pretrained', got {scheme!r}. Evaluation rebuilds the "
            "architecture without this step and must not download weights."
        )
    weights_enum = str(init_cfg.get("weights_enum", ""))
    if weights_enum != RESNET18_WEIGHTS_ENUM:
        raise ValueError(
            f"Unsupported ResNet18 weights enum {weights_enum!r}. "
            f"Pinned: {RESNET18_WEIGHTS_ENUM}. Unstable defaults such as DEFAULT or V2 "
            "are rejected because they would silently change the experiment."
        )
    return initialize_resnet18_imagenet(model, weights_enum=weights_enum)


def initialize_resnet18_imagenet(
    model: nn.Module,
    *,
    weights_enum: str = RESNET18_WEIGHTS_ENUM,
) -> dict[str, Any]:
    """Load IMAGENET1K_V1 into a 1-logit ResNet18, skipping the replaced ``fc``.

    Returns a JSON-safe provenance dict for the checkpoint and summary. All values are
    plain Python types so the payload stays ``weights_only=True`` compatible.
    """
    if weights_enum != RESNET18_WEIGHTS_ENUM:
        raise ValueError(
            f"Unsupported ResNet18 weights enum {weights_enum!r}. "
            f"Pinned: {RESNET18_WEIGHTS_ENUM}."
        )
    if type(model).__name__ != "ResNet":
        raise PretrainedWeightError(
            f"initialize_resnet18_imagenet expected a torchvision ResNet, "
            f"got {type(model).__name__}"
        )
    if not hasattr(model, "fc") or not isinstance(model.fc, nn.Linear):
        raise PretrainedWeightError("resnet18 is missing a Linear fc head")

    import torchvision
    from torchvision.models import ResNet18_Weights

    try:
        weights = ResNet18_Weights[weights_enum]
    except KeyError as exc:
        raise PretrainedWeightError(
            f"ResNet18_Weights.{weights_enum} is not available in torchvision "
            f"{torchvision.__version__}"
        ) from exc

    try:
        pretrained = weights.get_state_dict(progress=True)
    except Exception as exc:
        raise PretrainedWeightError(
            f"Failed to load {weights.name} from {weights.url}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    backbone = {key: tensor for key, tensor in pretrained.items() if not key.startswith("fc.")}
    result = model.load_state_dict(backbone, strict=False)
    missing = list(result.missing_keys)
    unexpected = list(result.unexpected_keys)
    allowed_missing = {"fc.weight", "fc.bias"}
    if set(missing) != allowed_missing or unexpected:
        raise PretrainedWeightError(
            "ImageNet state_dict did not match the 1-logit ResNet18 backbone: "
            f"missing={missing} unexpected={unexpected}. Expected missing keys "
            f"{sorted(allowed_missing)} only (the replaced classifier)."
        )

    cache_path = _cached_weight_path(weights.url)
    cache_sha256 = _sha256_file(cache_path) if cache_path.is_file() else None

    return {
        "scheme": "imagenet_pretrained",
        "weights_enum": weights_enum,
        "weights_name": str(weights),
        "torchvision_version": str(torchvision.__version__),
        "url": str(weights.url),
        "cache_sha256": cache_sha256,
        "loaded_tensors": len(backbone),
        "skipped_prefixes": ["fc."],
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }
