"""Compute the manuscript's per-region tables from prediction and reference label files.

Usage
-----
    python -m esvt_extensions.evaluate --pred preds/ --ref labels/ --out results.csv [--nsd-tol 1.0]

Files are matched by name. Both NIfTI (``.nii``/``.nii.gz``, needs ``nibabel``) and ``.npy`` label maps
are accepted, with BraTS2021 labels {0, 1, 2, 4}. Voxel spacing is read from the NIfTI header
(1 mm for ``.npy``). Writes one row per patient and region, prints the aggregated table
(mean ± SD over patients, the unweighted region mean, and 95% bootstrap CIs for Dice and HD95)
and the nesting-violation rate of the predictions.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from . import metrics, nested, stats

SUFFIXES = (".nii.gz", ".nii", ".npy")


def _stem(p: Path) -> str:
    for s in SUFFIXES:
        if p.name.endswith(s):
            return p.name[: -len(s)]
    return p.stem


def load_labels(path: Path):
    if path.name.endswith(".npy"):
        return np.load(path), (1.0, 1.0, 1.0)
    try:
        import nibabel as nib
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Reading NIfTI needs nibabel:  pip install nibabel") from exc
    img = nib.load(str(path))
    return np.asarray(img.dataobj).astype(np.int16), tuple(float(z) for z in img.header.get_zooms()[:3])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--ref", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--nsd-tol", type=float, default=1.0)
    a = ap.parse_args(argv)

    refs = {_stem(p): p for p in a.ref.iterdir() if p.name.endswith(SUFFIXES)}
    preds = {_stem(p): p for p in a.pred.iterdir() if p.name.endswith(SUFFIXES)}
    ids = sorted(set(refs) & set(preds))
    if not ids:
        raise SystemExit("no matching file names between --pred and --ref")
    missing = sorted(set(refs) - set(preds))
    if missing:
        print(f"warning: {len(missing)} reference cases have no prediction, e.g. {missing[:3]}")

    cases, rows, violations = [], [], []
    for cid in ids:
        ref_lab, spacing = load_labels(refs[cid])
        pred_lab, _ = load_labels(preds[cid])
        pr, rf = metrics.regions_from_labels(pred_lab), metrics.regions_from_labels(ref_lab)
        res = metrics.evaluate_case(pr, rf, spacing, a.nsd_tol)
        cases.append(res)
        violations.append(nested.nesting_violation(pr["ET"], pr["TC"], pr["WT"])["fraction"])
        for r, vals in res.items():
            rows.append({"case": cid, "region": r, **vals, "ref_volume_ml": rf[r].sum() * np.prod(spacing) / 1000,
                         "pred_volume_ml": pr[r].sum() * np.prod(spacing) / 1000})

    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    agg = metrics.aggregate(cases)
    print(f"{len(ids)} cases  (per-patient rows written to {a.out})\n")
    names = list(cases[0]["ET"].keys())
    print("region  " + "  ".join(f"{n:>16}" for n in names))
    for r in (*metrics.REGIONS, "Mean"):
        print(f"{r:<7} " + "  ".join(f"{agg[r][n][0]:>8.4f} +/- {agg[r][n][1]:<5.3f}" for n in names))
    for m in ("dice", "hd95"):
        per_patient = [np.mean([c[r][m] for r in metrics.REGIONS]) for c in cases]
        mean, lo, hi = stats.bootstrap_ci(per_patient)
        print(f"\nmean {m}: {mean:.4f}  95% CI [{lo:.4f}, {hi:.4f}]", end="")
    print(f"\nnesting violations: {np.mean(violations):.5f} of ET+TC voxels "
          f"({sum(v > 0 for v in violations)} of {len(ids)} cases affected)")


if __name__ == "__main__":
    main()
