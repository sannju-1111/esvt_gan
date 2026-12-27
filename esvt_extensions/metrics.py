"""Overlap and boundary metrics for nested BraTS regions (manuscript Section 5.1).

Conventions
-----------
* Masks are boolean arrays of shape (D, H, W); ``spacing`` is the voxel size in mm.
* Surfaces are the boundary voxels of a mask (voxels with at least one 6-neighbour outside).
* Empty masks follow the BraTS convention: if both masks are empty, Dice = 1 and all
  distances are 0; if exactly one is empty, Dice = 0 and HD95 = 373.13 mm
  (``EMPTY_HD``). ASSD is undefined in that case and returned as NaN; NSD is 0.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

EMPTY_HD = 373.13
REGIONS = ("ET", "TC", "WT")


def regions_from_labels(labels: np.ndarray) -> dict[str, np.ndarray]:
    """Map BraTS2021 labels (1 = NCR, 2 = ED, 4 = ET) to the nested regions."""
    return {
        "ET": labels == 4,
        "TC": np.isin(labels, (1, 4)),
        "WT": np.isin(labels, (1, 2, 4)),
    }


def surface(mask: np.ndarray) -> np.ndarray:
    """Boundary voxels of a binary mask (6-connectivity)."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask.copy()
    eroded = ndimage.binary_erosion(mask, ndimage.generate_binary_structure(3, 1), border_value=0)
    return mask & ~eroded


def directed_surface_distances(a: np.ndarray, b: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> np.ndarray:
    """Distance (mm) from every surface voxel of ``a`` to the nearest surface voxel of ``b``."""
    sa, sb = surface(a), surface(b)
    dist_to_b = ndimage.distance_transform_edt(~sb, sampling=spacing)
    return dist_to_b[sa]


def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    denom = pred.sum() + ref.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, ref).sum() / denom)


def hd95(pred: np.ndarray, ref: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    """Symmetric 95th-percentile Hausdorff distance: max of the two directed 95th percentiles."""
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    if not pred.any() and not ref.any():
        return 0.0
    if not pred.any() or not ref.any():
        return EMPTY_HD
    d_pr = directed_surface_distances(pred, ref, spacing)
    d_rp = directed_surface_distances(ref, pred, spacing)
    return float(max(np.percentile(d_pr, 95), np.percentile(d_rp, 95)))


def assd(pred: np.ndarray, ref: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    """Average symmetric surface distance (mm)."""
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    if not pred.any() and not ref.any():
        return 0.0
    if not pred.any() or not ref.any():
        return float("nan")
    d_pr = directed_surface_distances(pred, ref, spacing)
    d_rp = directed_surface_distances(ref, pred, spacing)
    return float((d_pr.sum() + d_rp.sum()) / (d_pr.size + d_rp.size))


def nsd(pred: np.ndarray, ref: np.ndarray, tolerance_mm: float = 1.0, spacing=(1.0, 1.0, 1.0)) -> float:
    """Normalised surface Dice at a tolerance (Nikolov et al. 2021), voxel-surface approximation."""
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    if not pred.any() and not ref.any():
        return 1.0
    if not pred.any() or not ref.any():
        return 0.0
    d_pr = directed_surface_distances(pred, ref, spacing)
    d_rp = directed_surface_distances(ref, pred, spacing)
    return float(((d_pr <= tolerance_mm).sum() + (d_rp <= tolerance_mm).sum()) / (d_pr.size + d_rp.size))


def confusion_rates(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    tp = np.logical_and(pred, ref).sum()
    fp = np.logical_and(pred, ~ref).sum()
    fn = np.logical_and(~pred, ref).sum()
    tn = np.logical_and(~pred, ~ref).sum()
    safe = lambda n, d: float(n / d) if d else float("nan")
    return {"sensitivity": safe(tp, tp + fn), "specificity": safe(tn, tn + fp), "precision": safe(tp, tp + fp)}


def evaluate_case(pred: dict[str, np.ndarray], ref: dict[str, np.ndarray], spacing=(1.0, 1.0, 1.0),
                  nsd_tolerance_mm: float = 1.0) -> dict[str, dict[str, float]]:
    """All metrics for one patient. ``pred``/``ref`` map region name -> boolean mask."""
    out = {}
    for r in REGIONS:
        p, g = pred[r], ref[r]
        out[r] = {"dice": dice(p, g), "hd95": hd95(p, g, spacing), "assd": assd(p, g, spacing),
                  "nsd": nsd(p, g, nsd_tolerance_mm, spacing), **confusion_rates(p, g)}
    return out


def aggregate(cases: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, tuple[float, float]]]:
    """Mean and SD over patients per region, plus the unweighted mean of the region means ("Mean")."""
    metrics = cases[0][REGIONS[0]].keys()
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for r in REGIONS:
        out[r] = {}
        for m in metrics:
            v = np.array([c[r][m] for c in cases], dtype=float)
            out[r][m] = (float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else 0.0)
    out["Mean"] = {}
    for m in metrics:
        per_patient = np.array([np.nanmean([c[r][m] for r in REGIONS]) for c in cases], dtype=float)
        out["Mean"][m] = (float(np.mean([out[r][m][0] for r in REGIONS])),
                          float(np.nanstd(per_patient, ddof=1)) if per_patient.size > 1 else 0.0)
    return out
