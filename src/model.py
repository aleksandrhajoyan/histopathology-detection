"""Baseline CNN for histopathologic cancer detection.

This is deliberately a small, plain convolutional network trained from random
initialisation. Its job is to be a reference point, not to be competitive: every later
architecture (ResNet, transfer learning, tuned augmentation) is judged by how much it
improves on the number this model produces. So it stays simple and readable on purpose.

Design notes
------------
The three blocks each halve the spatial resolution, 96 -> 48 -> 24 -> 12, while doubling
channel width 32 -> 64 -> 128. A global average pool then collapses the 12x12 map to a
single 128-vector, which keeps the classifier head at 129 parameters instead of the
~2.4M a flattened 128x12x12 linear layer would need. That matters for a baseline: it
keeps almost all capacity in the convolutional features rather than in one huge dense
layer that would overfit quickly and tell us little about the features.

The model emits one raw logit per image and never applies a sigmoid. Training uses
``BCEWithLogitsLoss``, which fuses the sigmoid into the loss via the log-sum-exp trick
and is numerically stable for large-magnitude logits; a separate ``Sigmoid`` +
``BCELoss`` can underflow to a zero gradient. Anything needing probabilities (metrics,
inference) applies ``torch.sigmoid`` to the output explicitly.
"""

from __future__ import annotations

import torch
from torch import nn

BASELINE_DROPOUT = 0.2
BASELINE_WIDTHS: tuple[int, ...] = (32, 64, 128)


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


def build_model(name: str = "baseline_cnn", **kwargs) -> nn.Module:
    """Construct a model by name, so scripts do not hardcode a class."""
    models = {"baseline_cnn": BaselineCNN}
    if name not in models:
        raise KeyError(f"Unknown model {name!r}. Available: {sorted(models)}")
    return models[name](**kwargs)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
