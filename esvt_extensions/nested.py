"""Nested-region output head and loss (manuscript Section 4.3).

The head predicts three logits per voxel, z_WT, z_TC|WT and z_ET|TC, and composes them so that
the nesting ET ⊆ TC ⊆ WT holds by construction:

    p_WT = σ(z_WT),   p_TC = p_WT · σ(z_TC|WT),   p_ET = p_TC · σ(z_ET|TC).

Thresholding all three at the same τ therefore can never produce an ET voxel outside TC or a TC
voxel outside WT. Channel order everywhere is (ET, TC, WT).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def nested_probs(logits: torch.Tensor) -> torch.Tensor:
    """(B, 3, ...) logits ordered (WT, TC|WT, ET|TC) -> (B, 3, ...) probabilities ordered (ET, TC, WT)."""
    p_wt = torch.sigmoid(logits[:, 0:1])
    p_tc = p_wt * torch.sigmoid(logits[:, 1:2])
    p_et = p_tc * torch.sigmoid(logits[:, 2:3])
    return torch.cat([p_et, p_tc, p_wt], dim=1)


class NestedRegionHead(nn.Module):
    """1×1×1 convolution to three logits followed by the nested composition."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, 3, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return nested_probs(self.conv(features))


def nested_loss(probs: torch.Tensor, target: torch.Tensor, bce_weight: float = 0.5,
                smooth: float = 1e-5) -> torch.Tensor:
    """Soft Dice + BCE averaged over the three regions.

    ``probs``: (B, 3, ...) from :func:`nested_probs`; ``target``: (B, 3, ...) binary (ET, TC, WT).
    """
    target = target.float()
    dims = tuple(range(2, probs.ndim))
    inter = (probs * target).sum(dims)
    denom = probs.sum(dims) + target.sum(dims)
    soft_dice = 1.0 - ((2.0 * inter + smooth) / (denom + smooth)).mean()
    bce = nn.functional.binary_cross_entropy(probs.clamp(1e-6, 1 - 1e-6), target)
    return (1.0 - bce_weight) * soft_dice + bce_weight * bce


def regions_to_target(labels: torch.Tensor) -> torch.Tensor:
    """BraTS2021 label map (B, ...) with values {0,1,2,4} -> (B, 3, ...) float target (ET, TC, WT)."""
    et = labels == 4
    tc = (labels == 1) | et
    wt = tc | (labels == 2)
    return torch.stack([et, tc, wt], dim=1).float()


def nesting_violation(et: np.ndarray, tc: np.ndarray, wt: np.ndarray) -> dict[str, float]:
    """Voxels breaking ET ⊆ TC ⊆ WT, as a fraction of the predicted ET + TC voxels.

    Use it to audit any model whose outputs are not nested by construction (e.g. three independent
    sigmoid channels).
    """
    et, tc, wt = (np.asarray(m, bool) for m in (et, tc, wt))
    bad = np.logical_and(et, ~tc).sum() + np.logical_and(tc, ~wt).sum()
    total = et.sum() + tc.sum()
    return {"violating_voxels": int(bad), "fraction": float(bad / total) if total else 0.0}
