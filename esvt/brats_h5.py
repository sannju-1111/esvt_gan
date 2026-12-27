"""Correct loading of the Kaggle-style BraTS2020 slice files (volume_<v>_slice_<s>.h5).

Each file holds one axial slice:
    image : (240, 240, 4) float, already z-scored per slice; channels = FLAIR, T1, T1ce, T2 *
    mask  : (240, 240, 3) uint8 one-hot WITHOUT a background channel:
            ch0 = necrotic / non-enhancing core (NCR), ch1 = peritumoral oedema (ED), ch2 = enhancing tumour (ET)

* The channel order follows the dataset description; check it against your copy. In this data, channel 0 is
  brightest inside the tumour, as expected for FLAIR.

Why the original scripts were wrong: ``np.argmax(mask, axis=-1)`` returns 0 both for background (all channels 0)
and for necrotic core (channel 0 set), so the necrotic core silently became background. ``decode_labels`` fixes
this by adding 1 to the channel index only where some channel is set.
"""
from __future__ import annotations

import os
import re

import h5py
import numpy as np

MODALITIES = ("FLAIR", "T1", "T1ce", "T2")
LABEL_NAMES = {0: "background", 1: "NCR", 2: "ED", 3: "ET"}
_PATTERN = re.compile(r"volume_(\d+)_slice_(\d+)\.h5$")


def index_folder(folder: str) -> dict[int, list[str]]:
    """Map volume id -> slice file paths in anatomical (numeric) order. Handles 'slice_0' and 'slice_00'."""
    vols: dict[int, list[tuple[int, str]]] = {}
    for name in os.listdir(folder):
        m = _PATTERN.search(name)
        if m:
            vols.setdefault(int(m.group(1)), []).append((int(m.group(2)), os.path.join(folder, name)))
    out = {}
    for v, items in sorted(vols.items()):
        items.sort()
        idx = [s for s, _ in items]
        if idx != list(range(len(idx))):
            raise ValueError(f"volume {v}: slice indices are not contiguous from 0 ({idx[:3]}...{idx[-3:]})")
        out[v] = [p for _, p in items]
    return out


def decode_labels(mask_onehot: np.ndarray) -> np.ndarray:
    """(…, 3) one-hot without background -> integer labels 0 bg, 1 NCR, 2 ED, 3 ET."""
    if mask_onehot.shape[-1] != 3:
        raise ValueError(f"expected 3 mask channels, got {mask_onehot.shape}")
    present = mask_onehot.any(axis=-1)
    return np.where(present, mask_onehot.argmax(axis=-1) + 1, 0).astype(np.uint8)


def labels_to_regions(labels: np.ndarray) -> np.ndarray:
    """Integer labels -> nested binary regions stacked as (3, …) in the order ET, TC, WT."""
    et = labels == 3
    tc = et | (labels == 1)
    wt = tc | (labels == 2)
    return np.stack([et, tc, wt]).astype(np.uint8)


def load_volume(paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Stack one volume's slices. Returns image (4, Z, Y, X) float32 and labels (Z, Y, X) uint8."""
    imgs, masks = [], []
    for p in paths:
        with h5py.File(p, "r") as f:
            imgs.append(f["image"][:])
            masks.append(f["mask"][:])
    image = np.stack(imgs).astype(np.float32)          # (Z, Y, X, 4)
    labels = decode_labels(np.stack(masks))            # (Z, Y, X)
    return np.moveaxis(image, -1, 0), labels


def brain_mask(image: np.ndarray) -> np.ndarray:
    """Foreground = voxels whose intensity differs from the constant background in any channel.

    The slices are z-scored, so background is a constant (not zero) per slice; we use the per-slice mode.
    """
    fg = np.zeros(image.shape[1:], bool)
    for c in range(image.shape[0]):
        ch = image[c]
        bg = ch[:, :2, :2].reshape(ch.shape[0], -1).mean(1)[:, None, None]   # corner value per slice
        fg |= np.abs(ch - bg) > 1e-3
    return fg


def zscore_in_brain(image: np.ndarray, fg: np.ndarray) -> np.ndarray:
    """Re-normalise each channel over the whole brain volume (the files are normalised per slice only)."""
    out = np.zeros_like(image)
    for c in range(image.shape[0]):
        vals = image[c][fg]
        out[c][fg] = (vals - vals.mean()) / (vals.std() + 1e-8)
    return out
