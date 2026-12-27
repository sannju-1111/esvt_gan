"""Phase I generator losses (manuscript Section 4.2, Eq. for L_G).

L_G = L_adv + λ_rec ‖x − G(c)‖₁ + λ_edge ‖∇_S x − ∇_S G(c)‖₁, where ∇_S is the 3D Sobel gradient
magnitude used by the Edge-Enhancement Module, so the generator is penalised for blurring or
shifting edges as well as for intensity errors. The reconstruction terms are computed on all voxels
by default or only on the missing ones when ``missing_mask`` is given.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _sobel_kernels(device, dtype):
    d = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=dtype)   # derivative
    s = torch.tensor([1.0, 2.0, 1.0], device=device, dtype=dtype)    # smoothing
    kz = d[:, None, None] * s[None, :, None] * s[None, None, :]
    ky = s[:, None, None] * d[None, :, None] * s[None, None, :]
    kx = s[:, None, None] * s[None, :, None] * d[None, None, :]
    return torch.stack([kz, ky, kx])[:, None]  # (3, 1, 3, 3, 3)


def sobel_magnitude(x: torch.Tensor) -> torch.Tensor:
    """Channel-wise 3D Sobel gradient magnitude of a (B, C, D, H, W) tensor."""
    b, c = x.shape[:2]
    k = _sobel_kernels(x.device, x.dtype)
    g = F.conv3d(F.pad(x.reshape(b * c, 1, *x.shape[2:]), (1,) * 6, mode="replicate"), k)
    return torch.sqrt((g ** 2).sum(dim=1) + 1e-8).reshape(b, c, *x.shape[2:])


def _masked_l1(a, b, mask):
    if mask is None:
        return (a - b).abs().mean()
    mask = mask.expand_as(a).float()
    return ((a - b).abs() * mask).sum() / mask.sum().clamp_min(1.0)


def generator_loss(fake_logits: torch.Tensor, x_real: torch.Tensor, x_fake: torch.Tensor,
                   lambda_rec: float = 100.0, lambda_edge: float = 10.0,
                   missing_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Non-saturating adversarial term + L1 reconstruction + Sobel edge-consistency term.

    ``fake_logits``: discriminator output on (condition, G(c)); ``missing_mask``: optional (B, 1|C, D, H, W)
    mask selecting the synthesised voxels. Default weights follow common pix2pix practice and are
    placeholders to tune on the validation set.
    """
    adv = F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))
    rec = _masked_l1(x_fake, x_real, missing_mask)
    edge = _masked_l1(sobel_magnitude(x_fake), sobel_magnitude(x_real), missing_mask)
    total = adv + lambda_rec * rec + lambda_edge * edge
    return {"total": total, "adv": adv, "rec": rec, "edge": edge}


def discriminator_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return 0.5 * (F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits))
                  + F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits)))
