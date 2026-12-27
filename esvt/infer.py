"""Full-volume inference with sliding windows: Phase I completion and Phase II segmentation (+ MC uncertainty)."""
from __future__ import annotations

import numpy as np
import torch
from monai.inferers import sliding_window_inference

from esvt_extensions.uncertainty import _enable_dropout

FLIPS = [(), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)]


def _sliding(fn, x: torch.Tensor, cfg: dict) -> torch.Tensor:
    amp = bool(cfg["amp"]) and x.is_cuda
    with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=amp):
        out = sliding_window_inference(x, tuple(cfg["patch"]), cfg["infer"]["sw_batch_size"], fn,
                                       overlap=cfg["infer"]["overlap"], mode=cfg["infer"]["mode"])
    return out.float()


def complete(generator, cond: np.ndarray, cfg: dict, device) -> np.ndarray:
    """Phase I: (9, D, H, W) conditioning -> (4, D, H, W) completed volume."""
    generator.eval()
    x = torch.from_numpy(np.ascontiguousarray(cond, dtype=np.float32))[None].to(device)
    return _sliding(generator, x, cfg)[0].cpu().numpy()


def _entropy(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def segment(model, image: np.ndarray, cfg: dict, device, mc: int = 0, tta: bool = True) -> dict:
    """Phase II on a (4, D, H, W) volume. Returns {"prob": (3, ...)} (ET, TC, WT) and, if mc > 0,
    "entropy" and "mi" from ``mc`` passes of MC dropout (+ flip TTA)."""
    x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None].to(device)

    def fn(t):
        return model.region_probs(model(t))

    model.eval()
    if mc <= 0:
        return {"prob": _sliding(fn, x, cfg)[0].cpu().numpy()}
    if not _enable_dropout(model):
        raise RuntimeError("MC sampling needs dropout layers (phase2.dropout > 0)")
    total, h_total = None, None
    try:
        for t in range(mc):
            f = FLIPS[t % len(FLIPS)] if tta else ()
            xi = x.flip(f) if f else x
            p = _sliding(fn, xi, cfg)
            p = p.flip(f) if f else p
            total = p if total is None else total + p
            h_total = _entropy(p) if h_total is None else h_total + _entropy(p)
    finally:
        model.eval()
    mean = total / mc
    ent = _entropy(mean)
    return {"prob": mean[0].cpu().numpy(), "entropy": ent[0].cpu().numpy(),
            "mi": (ent - h_total / mc)[0].clamp_min(0).cpu().numpy()}
