"""Image-quality metrics for Phase I (PSNR, SSIM) and lesion-level checks for hallucinated/suppressed tumour."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def psnr(ref: np.ndarray, test: np.ndarray, mask: np.ndarray) -> float:
    """PSNR (dB) inside ``mask``; data range = range of the reference inside the mask."""
    r, t = ref[mask].astype(np.float64), test[mask].astype(np.float64)
    mse = np.mean((r - t) ** 2)
    rng = r.max() - r.min()
    return float("inf") if mse == 0 else float(10 * np.log10(rng ** 2 / mse))


def ssim(ref: np.ndarray, test: np.ndarray, mask: np.ndarray, sigma: float = 1.5) -> float:
    """3D SSIM with a Gaussian window (σ = 1.5 voxels), averaged inside ``mask``."""
    r, t = ref.astype(np.float64), test.astype(np.float64)
    rng = r[mask].max() - r[mask].min()
    c1, c2 = (0.01 * rng) ** 2, (0.03 * rng) ** 2
    g = lambda a: ndimage.gaussian_filter(a, sigma)
    mr, mt = g(r), g(t)
    vr, vt, cov = g(r * r) - mr ** 2, g(t * t) - mt ** 2, g(r * t) - mr * mt
    s = ((2 * mr * mt + c1) * (2 * cov + c2)) / ((mr ** 2 + mt ** 2 + c1) * (vr + vt + c2))
    return float(s[mask].mean())


def volume_quality(ref: np.ndarray, test: np.ndarray, brain: np.ndarray, channels=None) -> dict:
    """Mean PSNR / SSIM over sequences (default: all four) inside the brain."""
    channels = range(ref.shape[0]) if channels is None else channels
    p = [psnr(ref[c], test[c], brain) for c in channels]
    s = [ssim(ref[c], test[c], brain) for c in channels]
    return {"psnr": float(np.mean(p)), "ssim": float(np.mean(s))}


def lesion_changes(mask_test: np.ndarray, mask_ref: np.ndarray, min_voxels: int) -> dict:
    """Connected components (26-connectivity, ≥ min_voxels) present in one mask and absent from the other.

    hallucinated: components of ``mask_test`` that do not overlap ``mask_ref``;
    suppressed: components of ``mask_ref`` that do not overlap ``mask_test``.
    """
    st = np.ones((3, 3, 3), bool)

    def unmatched(a, b):
        lab, n = ndimage.label(a, st)
        if n == 0:
            return 0
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        overlap = ndimage.maximum(b.astype(np.uint8), lab, range(1, n + 1))
        return int(np.sum((np.asarray(sizes) >= min_voxels) & (np.asarray(overlap) == 0)))

    return {"hallucinated": unmatched(mask_test, mask_ref), "suppressed": unmatched(mask_ref, mask_test)}
