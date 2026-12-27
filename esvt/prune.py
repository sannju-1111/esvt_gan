"""Magnitude-based structured pruning for Phase II (WP-UNet, manuscript Section 4.3).

Whole filters (output channels) with the smallest L1 norm are zeroed in every convolution except the output
layer. Masks stay attached during fine-tuning so pruned filters remain zero; ``clean_state_dict`` bakes them in.
Note: zeroed filters reduce the *non-zero* parameter count, but they do not make inference faster unless the
channels are physically removed or a sparse runtime is used. ``count_parameters`` reports both numbers.
"""
from __future__ import annotations

from torch import nn
from torch.nn.utils import prune

_CONV = (nn.Conv3d, nn.ConvTranspose3d)


def prunable(model: nn.Module, n_out: int = 4):
    for name, m in model.named_modules():
        if isinstance(m, _CONV) and m.out_channels > n_out and (m.groups == 1):
            yield name, m


def apply_pruning(model: nn.Module, amount: float) -> int:
    """Attach L1 structured masks to every prunable convolution. Returns the number of layers pruned."""
    n = 0
    for _, m in prunable(model):
        dim = 1 if isinstance(m, nn.ConvTranspose3d) else 0
        prune.ln_structured(m, "weight", amount=amount, n=1, dim=dim)
        n += 1
    return n


def is_pruned(model: nn.Module) -> bool:
    return any(prune.is_pruned(m) for m in model.modules() if isinstance(m, _CONV))


def clean_state_dict(model: nn.Module) -> dict:
    """State dict with pruning masks applied and the reparametrisation removed (loads into an unpruned model)."""
    sd = model.state_dict()
    out = {}
    for k, v in sd.items():
        if k.endswith("weight_orig"):
            base = k[: -len("_orig")]
            out[base] = (v * sd[base + "_mask"]).detach().clone()
        elif not k.endswith("weight_mask"):
            out[k] = v
    return out
