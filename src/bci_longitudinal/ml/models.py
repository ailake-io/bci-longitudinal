"""Compact PyTorch BCI decoder architectures (EEGNet; Lawhern et al., 2018)."""

from __future__ import annotations

import torch
from torch import nn


class EEGNet(nn.Module):
    """Compact EEGNet convolutional architecture for clinical BCI motor-imagery decoding.

    Reference:
        Lawhern et al. (2018), *EEGNet: a compact convolutional neural network for
        EEG-based brain-computer interfaces*, Journal of Neural Engineering.

    Expects input tensors of shape ``(batch, n_channels, n_samples)``.
    """

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        f1: int = 8,
        d_mult: int = 2,
        f2: int = 16,
        kernel_length: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.n_classes = n_classes

        pad_temporal = kernel_length // 2
        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, kernel_size=(1, kernel_length), padding=(0, pad_temporal), bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * d_mult, kernel_size=(n_channels, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f1 * d_mult),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(
                f1 * d_mult,
                f1 * d_mult,
                kernel_size=(1, 16),
                padding=(0, 8),
                groups=f1 * d_mult,
                bias=False,
            ),
            nn.Conv2d(f1 * d_mult, f2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )

        # Dynamically compute flattened feature dimension for any sampling rate / window length
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            feat_dim = int(self.block2(self.block1(dummy)).flatten(1).shape[1])

        self.classifier = nn.Linear(feat_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)  # (B, 1, C, T)
        feats = self.block2(self.block1(x)).flatten(1)
        return self.classifier(feats)
