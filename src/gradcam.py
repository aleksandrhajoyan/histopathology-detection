"""Side-effect-free manual Grad-CAM primitives and descriptive measurements.

The implementation targets one raw scalar logit and captures the selected module's
output gradient through a tensor hook. Module backward hooks are deliberately avoided:
torchvision ResNet uses in-place ReLUs after residual additions, which makes full
backward hooks on nearby outputs fragile.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

CAM_SIZE = (96, 96)
CENTER_SLICE = slice(32, 64)
CENTER_AREA_BASELINE = 1.0 / 9.0


class GradCAMError(RuntimeError):
    """Named failure for an invalid target, capture, gradient, or CAM."""


@dataclass(frozen=True)
class GradCAMResult:
    """One normalized display-resolution CAM plus audit-relevant intermediate shapes."""

    cam: np.ndarray
    score: float
    activation_shape: tuple[int, ...]
    gradient_shape: tuple[int, ...]
    feature_shape: tuple[int, int]
    cam_zero: bool


@dataclass(frozen=True)
class CAMDescriptors:
    """Descriptive spatial summaries; mass and peak fields are undefined for zero CAMs."""

    cam_zero: bool
    center_mass_fraction: float | None
    border_mass_fraction: float | None
    center_area_baseline: float
    center_mass_enrichment: float | None
    peak_y: int | None
    peak_x: int | None
    peak_in_center: bool | None
    cam_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "cam_zero": self.cam_zero,
            "center_mass_fraction": self.center_mass_fraction,
            "border_mass_fraction": self.border_mass_fraction,
            "center_area_baseline": self.center_area_baseline,
            "center_mass_enrichment": self.center_mass_enrichment,
            "peak_y": self.peak_y,
            "peak_x": self.peak_x,
            "peak_in_center": self.peak_in_center,
            "cam_sha256": self.cam_sha256,
        }


def _canonical_float32_bytes(cam: np.ndarray) -> bytes:
    """Return contiguous little-endian float32 bytes for the locked CAM hash contract."""
    array = np.asarray(cam)
    if array.shape != CAM_SIZE:
        raise ValueError(f"expected CAM shape {CAM_SIZE}, got {array.shape}")
    if not np.isfinite(array).all():
        raise GradCAMError("cannot hash a non-finite CAM")
    # ``<f4`` is explicit even on little-endian hosts, making the hash portable.
    return np.ascontiguousarray(array, dtype=np.dtype("<f4")).tobytes(order="C")


def cam_sha256(cam: np.ndarray) -> str:
    """SHA-256 of row-major contiguous little-endian float32 96x96 CAM bytes."""
    return hashlib.sha256(_canonical_float32_bytes(cam)).hexdigest()


def describe_cam(cam: np.ndarray) -> CAMDescriptors:
    """Measure fixed center mass and deterministic row-major peak location."""
    array = np.asarray(cam, dtype=np.float64)
    if array.shape != CAM_SIZE:
        raise ValueError(f"expected CAM shape {CAM_SIZE}, got {array.shape}")
    if not np.isfinite(array).all():
        raise GradCAMError("CAM contains non-finite values")
    if float(array.min()) < 0.0 or float(array.max()) > 1.0:
        raise GradCAMError("CAM values must be in [0, 1]")

    total = float(array.sum())
    digest = cam_sha256(cam)
    if total == 0.0:
        return CAMDescriptors(True, None, None, CENTER_AREA_BASELINE, None, None, None, None, digest)

    center = float(array[CENTER_SLICE, CENTER_SLICE].sum()) / total
    border = 1.0 - center
    flat_peak = int(np.argmax(array))
    peak_y, peak_x = np.unravel_index(flat_peak, array.shape)
    peak_inside = 32 <= int(peak_y) < 64 and 32 <= int(peak_x) < 64
    return CAMDescriptors(
        False,
        center,
        border,
        CENTER_AREA_BASELINE,
        center / CENTER_AREA_BASELINE,
        int(peak_y),
        int(peak_x),
        bool(peak_inside),
        digest,
    )


def generate_gradcam(
    model: nn.Module,
    target_layer: nn.Module,
    inputs: torch.Tensor,
    sample_index: int,
    *,
    output_size: tuple[int, int] = CAM_SIZE,
) -> GradCAMResult:
    """Compute positive-logit Grad-CAM for one sample in an existing batch window.

    The model's per-module training flags are restored, gradients are cleared before and
    after the call, and the forward hook is removed in ``finally`` even when forward or
    backward fails. No optimizer is constructed and no parameter update is possible.
    """
    if inputs.ndim != 4:
        raise ValueError(f"inputs must be BCHW, got shape {tuple(inputs.shape)}")
    if not 0 <= sample_index < inputs.shape[0]:
        raise IndexError(f"sample_index {sample_index} outside batch of {inputs.shape[0]}")
    if output_size != CAM_SIZE:
        raise ValueError(f"the locked descriptor pipeline requires output_size={CAM_SIZE}")

    activation: torch.Tensor | None = None
    gradient: torch.Tensor | None = None
    tensor_hook: Any = None
    training_flags = {module: module.training for module in model.modules()}

    def capture_gradient(value: torch.Tensor) -> None:
        nonlocal gradient
        gradient = value.detach()

    def capture_activation(
        _module: nn.Module, _args: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        nonlocal activation, tensor_hook
        if not isinstance(output, torch.Tensor):
            raise GradCAMError("target layer output must be a tensor")
        if not output.requires_grad:
            raise GradCAMError("target layer output does not require gradients")
        activation = output
        tensor_hook = output.register_hook(capture_gradient)

    handle = target_layer.register_forward_hook(capture_activation)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        logits = model(inputs)
        if logits.ndim != 2 or logits.shape[1] != 1:
            raise GradCAMError(f"expected logits [B, 1], got {tuple(logits.shape)}")
        score = logits[sample_index, 0]
        if score.ndim != 0:
            raise GradCAMError("positive-class raw-logit target must be scalar")
        score.backward()
        if activation is None or gradient is None:
            raise GradCAMError("target activation or gradient was not captured")
        if activation.shape != gradient.shape or activation.ndim != 4:
            raise GradCAMError(
                f"activation/gradient mismatch: {tuple(activation.shape)} vs "
                f"{tuple(gradient.shape)}"
            )

        selected_activation = activation[sample_index].detach()
        selected_gradient = gradient[sample_index]
        if not torch.isfinite(selected_activation).all() or not torch.isfinite(
            selected_gradient
        ).all():
            raise GradCAMError("activation or gradient contains non-finite values")
        weights = selected_gradient.mean(dim=(-2, -1), keepdim=True)
        low_resolution = torch.relu((weights * selected_activation).sum(dim=0))
        if not torch.isfinite(low_resolution).all():
            raise GradCAMError("raw Grad-CAM contains non-finite values")

        maximum = float(low_resolution.max().item())
        is_zero = maximum <= 0.0
        if is_zero:
            upsampled = torch.zeros(
                output_size, dtype=torch.float32, device=low_resolution.device
            )
        else:
            normalized = low_resolution / maximum
            upsampled = F.interpolate(
                normalized[None, None],
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )[0, 0].clamp_(0.0, 1.0)
        cam = np.ascontiguousarray(upsampled.detach().float().cpu().numpy(), dtype=np.float32)
        return GradCAMResult(
            cam=cam,
            score=float(score.detach().float().cpu().item()),
            activation_shape=tuple(int(v) for v in activation.shape),
            gradient_shape=tuple(int(v) for v in gradient.shape),
            feature_shape=(int(activation.shape[-2]), int(activation.shape[-1])),
            cam_zero=is_zero,
        )
    finally:
        handle.remove()
        if tensor_hook is not None:
            tensor_hook.remove()
        model.zero_grad(set_to_none=True)
        for module, was_training in training_flags.items():
            module.training = was_training
