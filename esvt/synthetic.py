"""Tiny synthetic BraTS-like NIfTI cases, ONLY for unit tests and pipeline smoke tests.

The volumes are geometric phantoms (an ellipsoid "brain" with a spherical "tumour"); they are not MRI and no
result obtained on them means anything about ESVT-GAN.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def make_synthetic_brats(root, n_cases: int = 6, shape=(64, 64, 48), naming: str = "2021", seed: int = 0) -> Path:
    import nibabel as nib
    root = Path(root)
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    c = np.array(shape) / 2
    brain = ((x - c[0]) / (0.42 * shape[0])) ** 2 + ((y - c[1]) / (0.42 * shape[1])) ** 2 + ((z - c[2]) / (0.42 * shape[2])) ** 2 <= 1
    for i in range(n_cases):
        cid = f"BraTS2021_{i:05d}" if naming == "2021" else f"BraTS-GLI-{i:05d}-000"
        d = root / cid
        d.mkdir(parents=True, exist_ok=True)
        t = c + rng.uniform(-6, 6, 3)
        r = np.sqrt((x - t[0]) ** 2 + (y - t[1]) ** 2 + (z - t[2]) ** 2)
        rad = rng.uniform(7, 11)
        lab = np.zeros(shape, np.uint8)
        lab[(r <= rad) & brain] = 2
        lab[(r <= 0.6 * rad) & brain] = 4 if naming == "2021" else 3
        lab[(r <= 0.3 * rad) & brain] = 1
        names = {"2021": ("flair", "t1", "t1ce", "t2", "seg"), "2023": ("t2f", "t1n", "t1c", "t2w", "seg")}[naming]
        sep = "_" if naming == "2021" else "-"
        base = [1.0, 0.8, 0.9, 1.1]
        for k, name in enumerate(names[:4]):
            vol = np.where(brain, base[k] + 0.05 * rng.standard_normal(shape), 0.0)
            vol = vol + np.where(lab > 0, 0.3 + 0.1 * k, 0.0) + np.where(np.isin(lab, (3, 4)), 0.4 * (k == 2), 0.0)
            nib.save(nib.Nifti1Image((vol * 500).astype(np.float32), np.eye(4)), d / f"{cid}{sep}{name}.nii.gz")
        nib.save(nib.Nifti1Image(lab, np.eye(4)), d / f"{cid}{sep}seg.nii.gz")
    return root
