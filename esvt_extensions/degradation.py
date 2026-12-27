"""Simulated incomplete acquisitions and the Phase I conditioning tensor (manuscript Section 4.2).

Two degradations are modelled on fully sampled BraTS volumes:

* **Thick slices.** An acquisition with slice thickness ``k`` mm on a 1 mm grid is simulated by
  averaging each block of ``k`` consecutive slices along the slice axis (partial-volume effect)
  and keeping one slice per block, placed at the block centre.
* **Missing sequences.** Whole modalities (e.g. T1ce when no contrast agent was given) are removed.

The generator receives a (2C + 1)-channel conditioning tensor: the C sparse/zero-filled
modalities, one channel marking acquired slices, and C channels flagging which modalities exist.
"""
from __future__ import annotations

import numpy as np

MODALITIES = ("T1", "T1ce", "T2", "FLAIR")


def _move(vol: np.ndarray, axis: int) -> np.ndarray:
    return np.moveaxis(vol, axis, -1)


def simulate_thick_slices(vol: np.ndarray, factor: int, axis: int = -1):
    """Average blocks of ``factor`` slices along ``axis`` and keep one slice per block.

    Returns ``(low_res, centres)`` where ``low_res`` has ``n // factor`` slices along ``axis`` and
    ``centres`` are the (possibly fractional) positions of the acquired slices on the original grid.
    Trailing slices that do not fill a whole block are discarded.
    """
    if factor < 1:
        raise ValueError("factor must be >= 1")
    v = _move(np.asarray(vol, dtype=np.float32), axis)
    n_blocks = v.shape[-1] // factor
    blocks = v[..., : n_blocks * factor].reshape(*v.shape[:-1], n_blocks, factor)
    low = blocks.mean(axis=-1)
    centres = np.arange(n_blocks) * factor + (factor - 1) / 2.0
    return np.moveaxis(low, -1, axis), centres


def sparse_on_full_grid(low_res: np.ndarray, centres: np.ndarray, n_full: int, axis: int = -1):
    """Place acquired slices at their nearest positions on the full grid; zero elsewhere.

    Returns ``(sparse, slice_mask)``; ``slice_mask`` is 1 on acquired slices (1-D, length ``n_full``).
    """
    low = _move(low_res, axis)
    sparse = np.zeros((*low.shape[:-1], n_full), dtype=np.float32)
    mask = np.zeros(n_full, dtype=np.float32)
    idx = np.clip(np.round(centres).astype(int), 0, n_full - 1)
    sparse[..., idx] = low
    mask[idx] = 1.0
    return np.moveaxis(sparse, -1, axis), mask


def linear_interpolation_baseline(low_res: np.ndarray, centres: np.ndarray, n_full: int, axis: int = -1):
    """Slice-wise linear interpolation back to the full grid (the non-learned baseline)."""
    low = _move(low_res, axis)
    pos = np.arange(n_full, dtype=np.float64)
    pos = np.clip(pos, centres[0], centres[-1])
    hi = np.searchsorted(centres, pos, side="left").clip(1, len(centres) - 1)
    lo = hi - 1
    w = (pos - centres[lo]) / (centres[hi] - centres[lo])
    out = low[..., lo] * (1 - w) + low[..., hi] * w
    return np.moveaxis(out.astype(np.float32), -1, axis)


def drop_modalities(x: np.ndarray, drop, fill: float = 0.0):
    """Remove whole modalities from a (C, D, H, W) array.

    ``drop`` holds channel indices or names from ``MODALITIES``. Returns ``(x_dropped, available)``
    where ``available`` is a float vector of length C (1 = present).
    """
    x = np.array(x, dtype=np.float32, copy=True)
    idx = [MODALITIES.index(d) if isinstance(d, str) else int(d) for d in drop]
    available = np.ones(x.shape[0], dtype=np.float32)
    for i in idx:
        x[i] = fill
        available[i] = 0.0
    return x, available


def build_conditioning(x: np.ndarray, slice_mask: np.ndarray, available: np.ndarray, axis: int = -1):
    """Stack the (2C + 1)-channel conditioning tensor for the Phase I generator.

    ``x``: (C, D, H, W) sparse or degraded input; ``slice_mask``: 1-D mask along the spatial ``axis``
    (an axis of the spatial grid, i.e. counted on the (D, H, W) part); ``available``: length-C flags.
    """
    c = x.shape[0]
    spatial = x.shape[1:]
    shape = [1, 1, 1]
    shape[axis] = spatial[axis]
    mask_vol = np.broadcast_to(slice_mask.reshape(shape), spatial).astype(np.float32)[None]
    avail_vol = np.broadcast_to(available.reshape(c, 1, 1, 1), x.shape).astype(np.float32)
    return np.concatenate([x.astype(np.float32), mask_vol, avail_vol], axis=0)


def degrade(x: np.ndarray, thickness: int = 1, drop=(), axis: int = -1):
    """Convenience wrapper: thick-slice simulation and/or modality dropout on a (C, D, H, W) volume.

    Returns ``(conditioning, interp_baseline, slice_mask, available)``.
    """
    spatial_axis = axis if axis >= 0 else x.ndim + axis  # axis on the full (C, D, H, W) array
    n_full = x.shape[spatial_axis]
    x_drop, available = drop_modalities(x, drop)
    if thickness > 1:
        low, centres = simulate_thick_slices(x_drop, thickness, axis=spatial_axis)
        sparse, mask = sparse_on_full_grid(low, centres, n_full, axis=spatial_axis)
        interp = linear_interpolation_baseline(low, centres, n_full, axis=spatial_axis)
    else:
        sparse, mask, interp = x_drop, np.ones(n_full, dtype=np.float32), x_drop
    cond = build_conditioning(sparse, mask, available, axis=spatial_axis - 1)
    return cond, interp, mask, available
