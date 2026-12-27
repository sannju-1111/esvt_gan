"""Evaluate trained checkpoints on the held-out test split (manuscript Tables 4–9).

    # main results on complete scans (Tables 4–5), with MC uncertainty (Table 8) and mesh validation (Table 9)
    python -m esvt.evaluate --phase2 runs/phase2_pruned/best.pt --split runs/split.json --data DATA \
        --out results/final --mc 10 --uncertainty --meshes
    # robustness to incomplete MRI (Table 7)
    python -m esvt.evaluate --phase2 ... --phase1 runs/phase1/best.pt --split runs/split.json --data DATA \
        --out results/robustness --conditions k3 k5 k7 no_T1ce no_FLAIR no_T2 no_T1 k5_no_T1ce

Inputs compared for a degraded condition: "zero" (zero-filled degraded volume), "linear" (slice-wise linear
interpolation; thick-slice conditions only) and "phase1" (ESVT-GAN completion). For "complete", the input is the
original volume ("original"), plus "phase1" when --force-phase1 is given.

Outputs in --out: per_region.csv (one row per case × condition × input × region), per_case.csv, summary.json
(means, SDs, bootstrap CIs, parameter counts) and manifest.json (checkpoint hashes, data, code, hardware).
Metrics are computed on the brain-cropped 1 mm grid against the expert labels.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from esvt_extensions.mesh import mask_to_mesh, mesh_surface_distances, mesh_volume_ml, taubin_smooth
from esvt_extensions.metrics import evaluate_case
from esvt_extensions.nested import nesting_violation
from esvt_extensions.stats import bootstrap_ci
from esvt_extensions.uncertainty import (expected_calibration_error, fixed_margin, margin_coverage,
                                         uncertainty_error_auroc, uncertainty_margin)

from . import provenance
from .config import apply_overrides, get_device
from .data import CONDITIONS, apply_condition, dataset_fingerprint, discover, get_case, regions
from .image_metrics import lesion_changes, volume_quality
from .infer import complete, segment
from .models import build_generator, build_segmenter, count_parameters

REG = ("ET", "TC", "WT")


def load_models(args, device):
    ck2 = torch.load(args.phase2, map_location=device, weights_only=False)
    if ck2.get("kind") != "phase2":
        raise SystemExit(f"{args.phase2} is not a Phase II best checkpoint (kind={ck2.get('kind')})")
    cfg = ck2["config"]
    seg = build_segmenter(cfg["phase2"]).to(device)
    seg.load_state_dict(ck2["model"])
    G, cfg1 = None, None
    if args.phase1:
        ck1 = torch.load(args.phase1, map_location=device, weights_only=False)
        if ck1.get("kind") != "phase1":
            raise SystemExit(f"{args.phase1} is not a Phase I best checkpoint")
        cfg1 = ck1["config"]
        G = build_generator(cfg1["phase1"]).to(device)
        G.load_state_dict(ck1["generator"])
    return seg, G, cfg, cfg1


def mesh_metrics(pred, ref, spacing, iterations=20):
    if pred.sum() < 20 or ref.sum() < 20:
        return None
    vp, fp = mask_to_mesh(pred.astype(np.float32), 0.5, spacing)
    vr, fr = mask_to_mesh(ref.astype(np.float32), 0.5, spacing)
    vp, vr = taubin_smooth(vp, fp, iterations), taubin_smooth(vr, fr, iterations)
    d = mesh_surface_distances(vp, vr)
    a, b = mesh_volume_ml(vp, fp), mesh_volume_ml(vr, fr)
    return {"mesh_assd_mm": d["assd"], "mesh_hd95_mm": d["hd95"], "mesh_volume_pred_ml": a, "mesh_volume_ref_ml": b,
            "mesh_volume_error_pct": 100 * (a - b) / b}


def uncertainty_metrics(out, ref, spacing, roi_mm=10.0, band_mm=10.0):
    roi = ndimage.distance_transform_edt(~ref[2], sampling=spacing) <= roi_mm
    res = {}
    for i, r in enumerate(REG):
        if not ref[i].any():
            continue
        p, g = out["prob"][i], ref[i]
        nominal = p >= 0.5
        um = uncertainty_margin(p, spacing, nominal=0.5, envelope=0.05)
        cov = margin_coverage(um["envelope_mask"], g, um["nominal_mask"])
        band = margin_coverage(fixed_margin(nominal, band_mm, spacing), g, nominal)
        res[r] = {"ece": expected_calibration_error(p, g, roi=roi),
                  "error_auroc": uncertainty_error_auroc(out["entropy"][i], nominal != g, roi=roi),
                  "nominal_coverage": cov["nominal_coverage"], "mc_margin_coverage": cov["voxel_coverage"],
                  "mc_margin_added_ml": cov["extra_volume_ml"],
                  "mc_margin_median_mm": float(np.median(um["margin_mm"])) if len(um["margin_mm"]) else float("nan"),
                  f"band{band_mm:g}_coverage": band["voxel_coverage"], f"band{band_mm:g}_added_ml": band["extra_volume_ml"]}
    return res


def _write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def summarise(region_rows, case_rows, n_boot):
    groups = defaultdict(list)
    for r in region_rows:
        groups[(r["condition"], r["input"])].append(r)
    cgroups = defaultdict(list)
    for r in case_rows:
        cgroups[(r["condition"], r["input"])].append(r)
    out = {}
    for key, rows in groups.items():
        s = {"n_cases": len({r["case"] for r in rows})}
        for reg in REG:
            rr = [r for r in rows if r["region"] == reg]
            for m in ("dice", "hd95", "assd", "nsd", "sensitivity", "precision", "specificity"):
                v = np.array([r[m] for r in rr], float)
                s[f"{reg}_{m}"] = [float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else 0.0]
        cr = cgroups[key]
        for m in ("mean_dice", "mean_hd95", "seconds", "violation_fraction", "psnr", "ssim"):
            v = np.array([r.get(m, np.nan) for r in cr], float)
            if np.isfinite(v).any():
                s[m] = [float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else 0.0]
        s["mean_dice_ci95"] = list(bootstrap_ci([r["mean_dice"] for r in cr], n_boot=n_boot)[1:])
        for m in ("hallucinated", "suppressed"):
            if any(m in r for r in cr):
                s[f"{m}_lesions_total"] = int(sum(r.get(m, 0) for r in cr))
        out[f"{key[0]}|{key[1]}"] = s
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase2", required=True)
    ap.add_argument("--phase1")
    ap.add_argument("--split", required=True)
    ap.add_argument("--data", help="data folder (default: the one stored in the checkpoint config)")
    ap.add_argument("--subset", default="test", choices=["test", "val"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", nargs="+", default=["complete"], choices=list(CONDITIONS))
    ap.add_argument("--force-phase1", action="store_true", help="also run Phase I on complete scans (ablation)")
    ap.add_argument("--mc", type=int, default=0, help="Monte Carlo passes (0 = one deterministic pass)")
    ap.add_argument("--no-tta", action="store_true", help="MC dropout without flip test-time augmentation")
    ap.add_argument("--uncertainty", action="store_true", help="calibration and margin metrics (needs --mc)")
    ap.add_argument("--meshes", action="store_true", help="mesh validation on complete scans")
    ap.add_argument("--lesion-min-ml", type=float, default=0.1)
    ap.add_argument("--max-cases", type=int)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="inference overrides, e.g. infer.overlap=0.25")
    args = ap.parse_args(argv)
    if args.uncertainty and args.mc <= 0:
        raise SystemExit("--uncertainty needs --mc > 0")
    device = get_device()
    seg, G, cfg, cfg1 = load_models(args, device)
    apply_overrides(cfg, args.set)                         # inference overrides on top of the training config
    if G is None and (args.force_phase1 or any(c != "complete" for c in args.conditions)):
        print("[evaluate] no --phase1 checkpoint: degraded conditions are evaluated with zero/linear inputs only")
    root = args.data or cfg["data"]["root"]
    cases = {c["id"]: c for c in discover(root, cfg["data"]["format"])}
    split = json.loads(Path(args.split).read_text())
    ids = split[args.subset][: args.max_cases] if args.max_cases else split[args.subset]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def run(x):
        return segment(seg, x, cfg, device, mc=args.mc, tta=not args.no_tta)

    def timed(fn, *a):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        res = fn(*a)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return res, time.perf_counter() - t

    region_rows, case_rows, unc_rows, mesh_rows = [], [], [], []
    for n, cid in enumerate(ids, 1):
        d = get_case(cases[cid], cfg["data"]["cache_dir"])
        img, ref, spacing = d["image"], regions(d["labels"]), tuple(d["spacing"])
        vox_ml = float(np.prod(spacing)) / 1000
        min_vox = int(round(args.lesion_min_ml / vox_ml))
        base_wt = None                                     # WT predicted from the original volume
        jobs = []                                          # (condition, input name, conditioning or volume)
        for cond in args.conditions:
            if cond == "complete":
                jobs.append((cond, "original", img))
                if args.force_phase1 and G is not None:
                    jobs.append((cond, "phase1", apply_condition(img, "complete")[0]))
            else:
                c9, zero, lin = apply_condition(img, cond)
                jobs.append((cond, "zero", zero))
                if CONDITIONS[cond][0] > 1:
                    jobs.append((cond, "linear", lin))
                if G is not None:
                    jobs.append((cond, "phase1", c9))
        if not any(j[1] == "original" for j in jobs):
            jobs.insert(0, ("_reference", "original", img))  # needed for the lesion comparison only
        for cond, name, x in jobs:
            t_g = 0.0
            if name == "phase1":
                x, t_g = timed(complete, G, x, cfg1, device)
            o, t_s = timed(run, x)
            masks = o["prob"] >= 0.5
            if name == "original":
                base_wt = masks[2]
            if cond == "_reference":
                continue
            m = evaluate_case({r: masks[i] for i, r in enumerate(REG)}, {r: ref[i] for i, r in enumerate(REG)}, spacing)
            for i, r in enumerate(REG):
                region_rows.append({"case": cid, "condition": cond, "input": name, "region": r, **m[r],
                                    "ref_ml": float(ref[i].sum() * vox_ml), "pred_ml": float(masks[i].sum() * vox_ml)})
            row = {"case": cid, "condition": cond, "input": name,
                   "mean_dice": float(np.mean([m[r]["dice"] for r in REG])),
                   "mean_hd95": float(np.mean([m[r]["hd95"] for r in REG])),
                   "violation_fraction": nesting_violation(masks[0], masks[1], masks[2])["fraction"],
                   "seconds_phase1": t_g, "seconds_phase2": t_s, "seconds": t_g + t_s}
            if name != "original":
                row.update(volume_quality(img, x, d["brain"]))
                row.update(lesion_changes(masks[2], base_wt, min_vox))
            case_rows.append(row)
            if args.uncertainty and cond == "complete":
                for r, u in uncertainty_metrics(o, ref, spacing).items():
                    unc_rows.append({"case": cid, "input": name, "region": r, **u})
            if args.meshes and cond == "complete" and name == "original":
                for i, r in enumerate(REG):
                    mm = mesh_metrics(masks[i], ref[i], spacing)
                    if mm:
                        mesh_rows.append({"case": cid, "region": r, **mm})
        print(f"[evaluate] {n}/{len(ids)} {cid}: " + ", ".join(
            f"{r['condition']}/{r['input']} Dice {r['mean_dice']:.3f}" for r in case_rows if r["case"] == cid), flush=True)

    _write_csv(out_dir / "per_region.csv", region_rows)
    _write_csv(out_dir / "per_case.csv", case_rows)
    _write_csv(out_dir / "uncertainty.csv", unc_rows)
    _write_csv(out_dir / "meshes.csv", mesh_rows)
    summary = {"subset": args.subset, "n_cases": len(ids), "mc_passes": args.mc, "tta": not args.no_tta,
               "inference": cfg["infer"], "patch": cfg["patch"], "amp": cfg["amp"], "device": str(device),
               "parameters": {"phase2": count_parameters(seg), **({"phase1_generator": count_parameters(G)} if G else {})},
               "results": summarise(region_rows, case_rows, args.bootstrap)}
    if unc_rows:
        summary["uncertainty"] = {r: {k: float(np.nanmean([u[k] for u in unc_rows if u["region"] == r]))
                                      for k in unc_rows[0] if k not in ("case", "input", "region")}
                                  for r in REG if any(u["region"] == r for u in unc_rows)}
    if mesh_rows:
        summary["meshes"] = {r: {k: float(np.nanmean([u[k] for u in mesh_rows if u["region"] == r]))
                                 for k in mesh_rows[0] if k not in ("case", "region")}
                             for r in REG if any(u["region"] == r for u in mesh_rows)}
    provenance.write_json(out_dir / "summary.json", summary)
    provenance.write_json(out_dir / "manifest.json", provenance.manifest(
        "evaluation", cfg, {"phase2": args.phase2, "phase1": args.phase1, "split": args.split,
                            "summary": out_dir / "summary.json", "per_region": out_dir / "per_region.csv"},
        subset=args.subset, cases=ids, dataset_fingerprint=dataset_fingerprint(list(cases.values()))))
    print(f"[evaluate] wrote {out_dir}")
    for key, s in summary["results"].items():
        print(f"  {key:28s} mean Dice {s['mean_dice'][0]:.4f} (95% CI {s['mean_dice_ci95'][0]:.4f}–"
              f"{s['mean_dice_ci95'][1]:.4f}), mean HD95 {s['mean_hd95'][0]:.2f} mm, n = {s['n_cases']}")


if __name__ == "__main__":
    main()
