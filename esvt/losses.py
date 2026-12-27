"""Losses: Phase I generator / discriminator (Eq. 12) and Phase II segmentation (Eq. 13) for each head."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from esvt_extensions.losses import discriminator_loss, generator_loss, sobel_magnitude  # noqa: F401
from esvt_extensions.nested import nested_loss, nested_probs

from .data import regions_t


def seg_loss(logits: torch.Tensor, labels: torch.Tensor, head: str, bce_weight: float = 0.5) -> torch.Tensor:
    """Soft Dice + (binary) cross-entropy, computed in float32. ``labels``: (B, D, H, W) with values 0–3."""
    logits = logits.float()
    if head == "nested":
        return nested_loss(nested_probs(logits), regions_t(labels), bce_weight)
    if head == "sigmoid":
        return nested_loss(torch.sigmoid(logits), regions_t(labels), bce_weight)
    if head == "softmax":
        ce = F.cross_entropy(logits, labels.long())
        p = torch.softmax(logits, 1)[:, 1:]
        g = F.one_hot(labels.long(), 4).movedim(-1, 1)[:, 1:].float()
        dims = tuple(range(2, p.ndim))
        dice = (2 * (p * g).sum(dims) + 1e-5) / (p.sum(dims) + g.sum(dims) + 1e-5)
        return (1 - bce_weight) * (1 - dice.mean()) + bce_weight * ce
    raise ValueError(head)
