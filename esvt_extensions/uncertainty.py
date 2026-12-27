"""Predictive uncertainty and uncertainty-aware margins (manuscript Sections 4.4 and 6.3).

* :func:`mc_predict` draws T stochastic forward passes with Monte Carlo dropout and/or
  flip test-time augmentation.
* :func:`summarise` returns the mean probability, the per-voxel predictive entropy and the mutual
  information (the epistemic part).
* :func:`uncertainty_margin` turns the mean probability map into a nominal surface (p̄ ≥ 0.5) and a
  conservative envelope (p̄ ≥ α), and measures, at every vertex of the nominal surface, how far
  the envelope extends outwards. That per-vertex width replaces a fixed safety band.
* :func:`expected_calibration_error`, :func:`uncertainty_error_auroc` and :func:`margin_coverage`
  evaluate whether the uncertainty is meaningful.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import torch
from scipy import ndimage
from scipy.stats import rankdata
from skimage import measure

EPS = 1e-7


def _enable_dropout(model: torch.nn.Module) -> int:
    n = 0
    for m in model.modules():
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d, torch.nn.AlphaDropout)):
            m.train()
            n += 1
    return n


def _flip_sets(spatial_dims=(2, 3, 4)):
    sets = [()]
    for k in range(1, len(spatial_dims) + 1):
        sets += list(combinations(spatial_dims, k))
    return sets


@torch.no_grad()
def mc_predict(model: torch.nn.Module, x: torch.Tensor, n_samples: int = 10, mc_dropout: bool = True,
               tta: bool = True, activation=None) -> torch.Tensor:
    """Return (T, B, K, D, H, W) probabilities from T stochastic passes.

    ``activation`` maps raw outputs to probabilities (e.g. ``torch.sigmoid``); leave ``None`` if the
    model already outputs probabilities (as with :class:`esvt_extensions.nested.NestedRegionHead`).
    With ``tta`` the passes cycle through the 8 flip combinations of the three spatial axes and
    each output is flipped back before stacking.
    """
    model.eval()
    if mc_dropout and _enable_dropout(model) == 0 and not tta:
        raise ValueError("model has no dropout layers; enable tta or add dropout")
    flips = _flip_sets() if tta else [()]
    outs = []
    for t in range(n_samples):
        f = flips[t % len(flips)]
        xin = torch.flip(x, f) if f else x
        y = model(xin)
        if activation is not None:
            y = activation(y)
        outs.append(torch.flip(y, f) if f else y)
    model.eval()
    return torch.stack(outs, dim=0)


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def summarise(samples) -> dict[str, np.ndarray]:
    """Mean probability, predictive entropy and mutual information over the sample axis 0."""
    s = samples.detach().cpu().numpy() if torch.is_tensor(samples) else np.asarray(samples)
    mean = s.mean(axis=0)
    entropy = binary_entropy(mean)
    mutual_info = entropy - binary_entropy(s).mean(axis=0)
    return {"mean": mean, "std": s.std(axis=0), "entropy": entropy, "mutual_info": np.maximum(mutual_info, 0)}


def uncertainty_margin(mean_prob: np.ndarray, spacing=(1.0, 1.0, 1.0), nominal: float = 0.5,
                       envelope: float = 0.05) -> dict:
    """Per-vertex outward margin between the nominal surface and the conservative envelope.

    Returns nominal/envelope masks, the nominal mesh (vertices in mm, faces) and ``margin_mm``: for
    every vertex, the distance from the nominal surface to the envelope boundary along the outside.
    """
    if not 0 < envelope < nominal < 1:
        raise ValueError("require 0 < envelope < nominal < 1")
    p = np.asarray(mean_prob, dtype=np.float32)
    nominal_mask, envelope_mask = p >= nominal, p >= envelope
    if not nominal_mask.any():
        return {"nominal_mask": nominal_mask, "envelope_mask": envelope_mask, "verts": np.zeros((0, 3)),
                "faces": np.zeros((0, 3), int), "margin_mm": np.zeros(0)}
    verts_idx, faces, _, _ = measure.marching_cubes(np.pad(p, 1), level=nominal)
    verts_idx -= 1.0
    inside_dist = ndimage.distance_transform_edt(np.pad(envelope_mask, 1), sampling=spacing)
    margin = ndimage.map_coordinates(inside_dist, (verts_idx + 1.0).T, order=1, mode="nearest")
    return {"nominal_mask": nominal_mask, "envelope_mask": envelope_mask,
            "verts": verts_idx * np.asarray(spacing), "faces": faces, "margin_mm": margin}


def margin_coverage(envelope_mask: np.ndarray, reference_mask: np.ndarray,
                    nominal_mask: np.ndarray | None = None) -> dict[str, float]:
    """How much of the reference tumour the envelope contains, and at what volume cost."""
    env, ref = np.asarray(envelope_mask, bool), np.asarray(reference_mask, bool)
    out = {"voxel_coverage": float(np.logical_and(env, ref).sum() / ref.sum()) if ref.any() else 1.0,
           "envelope_volume_ml": float(env.sum() / 1000.0)}
    if nominal_mask is not None:
        nom = np.asarray(nominal_mask, bool)
        out["nominal_coverage"] = float(np.logical_and(nom, ref).sum() / ref.sum()) if ref.any() else 1.0
        out["extra_volume_ml"] = float(np.logical_and(env, ~nom).sum() / 1000.0)
    return out


def fixed_margin(mask: np.ndarray, margin_mm: float, spacing=(1.0, 1.0, 1.0)) -> np.ndarray:
    """Uniform dilation by ``margin_mm`` (the fixed-band comparator)."""
    dist = ndimage.distance_transform_edt(~np.asarray(mask, bool), sampling=spacing)
    return dist <= margin_mm


def expected_calibration_error(prob: np.ndarray, target: np.ndarray, n_bins: int = 15,
                               roi: np.ndarray | None = None) -> float:
    """Voxel-level ECE; restrict to ``roi`` (e.g. a dilated tumour box) so background does not dominate."""
    p, y = np.asarray(prob, float), np.asarray(target, bool)
    if roi is not None:
        p, y = p[roi], y[roi]
    p, y = p.ravel(), y.ravel()
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            ece += sel.mean() * abs(y[sel].mean() - p[sel].mean())
    return float(ece)


def uncertainty_error_auroc(uncertainty: np.ndarray, error: np.ndarray, roi: np.ndarray | None = None) -> float:
    """AUROC of the uncertainty map for detecting misclassified voxels (Mann-Whitney form)."""
    u, e = np.asarray(uncertainty, float), np.asarray(error, bool)
    if roi is not None:
        u, e = u[roi], e[roi]
    u, e = u.ravel(), e.ravel()
    n_pos, n_neg = e.sum(), (~e).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(u)
    return float((ranks[e].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
