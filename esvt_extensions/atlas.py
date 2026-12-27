"""Atlas-based proximity of the tumour to eloquent cortex (manuscript Section 6.4).

BraTS volumes are distributed co-registered to the SRI24 atlas, whose release includes cortical
parcellations (e.g. an AAL-based label map). Look up the integer ids of the regions you want
(e.g. left/right precentral gyrus, inferior frontal gyrus pars opercularis/triangularis) in the
atlas's own label table and pass them in ``regions``; ids differ between atlas files, so none are
hard-coded here.

This is a population-atlas estimate, not patient-specific functional mapping.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def region_proximity(tumour_mask: np.ndarray, atlas_labels: np.ndarray, regions: dict[str, list[int]],
                     spacing=(1.0, 1.0, 1.0)) -> dict[str, dict[str, float]]:
    """Minimum distance (mm) from the tumour to each atlas region, and the overlapping volume (mL).

    A distance of 0 means the tumour touches or infiltrates the region.
    """
    tumour = np.asarray(tumour_mask, bool)
    if tumour.shape != atlas_labels.shape:
        raise ValueError("tumour mask and atlas must share the same grid (both in SRI24 space)")
    out = {}
    voxel_ml = float(np.prod(spacing)) / 1000.0
    for name, ids in regions.items():
        region = np.isin(atlas_labels, ids)
        if not region.any() or not tumour.any():
            out[name] = {"distance_mm": float("nan"), "overlap_ml": 0.0}
            continue
        dist_to_region = ndimage.distance_transform_edt(~region, sampling=spacing)
        out[name] = {"distance_mm": float(dist_to_region[tumour].min()),
                     "overlap_ml": float(np.logical_and(tumour, region).sum() * voxel_ml)}
    return out


def vertex_distance_to_region(verts_mm: np.ndarray, atlas_labels: np.ndarray, ids: list[int],
                              spacing=(1.0, 1.0, 1.0)) -> np.ndarray:
    """Distance (mm) from every mesh vertex to an atlas region, for colouring the 3D model."""
    region = np.isin(atlas_labels, ids)
    dist = ndimage.distance_transform_edt(~region, sampling=spacing)
    idx = np.clip(np.round(verts_mm / np.asarray(spacing)).astype(int), 0, np.array(dist.shape) - 1)
    return dist[idx[:, 0], idx[:, 1], idx[:, 2]]
