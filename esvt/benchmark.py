"""Per-stage latency and parameter counts (manuscript Table 2 and the parameter/time columns of Tables 4 and 6).

    python -m esvt.benchmark --phase2 runs/phase2_pruned/best.pt --phase1 runs/phase1/best.pt \
        --data DATA --split runs/split.json --out results/benchmark.json --repeats 10 --mc 10

Every stage is timed ``--repeats`` times after ``--warmup`` runs (CUDA synchronised) on real test volumes,
and the median and interquartile range are reported with the hardware, precision and sliding-window settings.
Times depend on all of these, so report them together. Use --set to time other settings, e.g.
``--set amp=false`` or ``--set infer.overlap=0.25``; each setting is recorded in the output.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from esvt_extensions.mesh import mask_to_mesh, save_obj, save_stl, taubin_smooth
from esvt_extensions.uncertainty import uncertainty_margin

from . import provenance
from .config import apply_overrides, get_device
from .data import apply_condition, discover, load_raw, preprocess
from .infer import complete, segment
from .models import build_discriminator, build_generator, build_segmenter, count_parameters

REG = ("ET", "TC", "WT")


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_it(fn, device, warmup, repeats):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(repeats):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        t.append(time.perf_counter() - t0)
    t = np.array(t)
    return {"median_s": float(np.median(t)), "p25_s": float(np.percentile(t, 25)), "p75_s": float(np.percentile(t, 75)),
            "mean_s": float(t.mean()), "n": len(t)}


def meshes(masks, spacing, iterations=20):
    out = []
    for m in masks:
        if m.sum() >= 20:
            v, f = mask_to_mesh(m.astype(np.float32), 0.5, spacing)
            out.append((taubin_smooth(v, f, iterations), f))
    return out


def export(mesh_list, folder):
    for i, (v, f) in enumerate(mesh_list):
        save_stl(Path(folder) / f"{REG[i]}.stl", v, f, REG[i])
        save_obj(Path(folder) / f"{REG[i]}.obj", v, f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase2", required=True)
    ap.add_argument("--phase1")
    ap.add_argument("--data")
    ap.add_argument("--split", required=True)
    ap.add_argument("--cases", type=int, default=3, help="number of test volumes to time (results are pooled)")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--mc", type=int, default=10)
    ap.add_argument("--degraded-condition", default="k5_no_T1ce")
    ap.add_argument("--cpu-phase2", action="store_true", help="also time one Phase II pass on the CPU")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    device = get_device()
    ck2 = torch.load(args.phase2, map_location=device, weights_only=False)
    cfg = apply_overrides(ck2["config"], args.set)
    seg = build_segmenter(cfg["phase2"]).to(device)
    seg.load_state_dict(ck2["model"])
    G, cfg1, params = None, None, {"phase2": count_parameters(seg)}
    if args.phase1:
        ck1 = torch.load(args.phase1, map_location=device, weights_only=False)
        cfg1 = apply_overrides(ck1["config"], args.set)
        G = build_generator(cfg1["phase1"]).to(device)
        G.load_state_dict(ck1["generator"])
        params["phase1_generator"] = count_parameters(G)
        params["phase1_discriminator_training_only"] = count_parameters(build_discriminator(cfg1["phase1"]))
    params["inference_total"] = {k: sum(p[k] for n, p in params.items() if n in ("phase2", "phase1_generator"))
                                 for k in ("total", "nonzero")}

    root = args.data or cfg["data"]["root"]
    cases = {c["id"]: c for c in discover(root, cfg["data"]["format"])}
    ids = json.loads(Path(args.split).read_text())["test"][: args.cases]
    stages: dict[str, list] = {}

    def add(name, res):
        stages.setdefault(name, []).append(res)

    shapes = []
    for cid in ids:
        raw = load_raw(cases[cid])
        add("preprocessing (load + crop + normalise)", time_it(lambda: preprocess(*raw[:3]), device, 1, args.repeats))
        img, lab, brain, _ = preprocess(*raw[:3])
        spacing = raw[3]
        shapes.append(list(img.shape[1:]))
        r = lambda: segment(seg, img, cfg, device)
        add("Phase II: one deterministic pass", time_it(r, device, args.warmup, args.repeats))
        if args.mc:
            add(f"Phase II: {args.mc} Monte Carlo passes",
                time_it(lambda: segment(seg, img, cfg, device, mc=args.mc), device, 1, max(2, args.repeats // 3)))
        prob = segment(seg, img, cfg, device)["prob"]
        masks = prob >= 0.5
        add("surface reconstruction (Marching Cubes + Taubin, 3 regions)",
            time_it(lambda: meshes(masks, spacing), device, 1, args.repeats))
        add("uncertainty-aware margin (WT)", time_it(lambda: uncertainty_margin(prob[2], spacing), device, 1, args.repeats))
        ms = meshes(masks, spacing)
        with tempfile.TemporaryDirectory() as tmp:
            add("export (STL + OBJ, 3 regions)", time_it(lambda: export(ms, tmp), device, 1, args.repeats))
        add("end to end, complete scan (Phase I skipped)", time_it(
            lambda: export(meshes(segment(seg, preprocess(*raw[:3])[0], cfg, device)["prob"] >= 0.5, spacing),
                           tempfile.mkdtemp()), device, 1, max(2, args.repeats // 3)))
        if G is not None:
            c9 = apply_condition(img, args.degraded_condition)[0]
            add("Phase I: generator", time_it(lambda: complete(G, c9, cfg1, device), device, args.warmup, args.repeats))
            add("network inference, Phase I + Phase II (one pass)", time_it(
                lambda: segment(seg, complete(G, c9, cfg1, device), cfg, device), device, args.warmup, args.repeats))
        if args.cpu_phase2 and device.type == "cuda":
            seg_cpu = build_segmenter(cfg["phase2"])
            seg_cpu.load_state_dict({k: v.cpu() for k, v in seg.state_dict().items()})
            add("Phase II on CPU: one pass", time_it(lambda: segment(seg_cpu, img, cfg, torch.device("cpu")),
                                                     torch.device("cpu"), 1, 3))
        print(f"[benchmark] {cid} done", flush=True)

    pooled = {k: {"median_s_per_case": [v["median_s"] for v in vals],
                  "median_s": float(np.median([v["median_s"] for v in vals])),
                  "min_case_median_s": float(min(v["median_s"] for v in vals)),
                  "max_case_median_s": float(max(v["median_s"] for v in vals))} for k, vals in stages.items()}
    res = {"device": str(device), "gpu": provenance.environment()["gpus"], "amp": cfg["amp"], "infer": cfg["infer"],
           "patch": cfg["patch"], "mc_passes": args.mc, "degraded_condition": args.degraded_condition,
           "cases": ids, "volume_shapes_after_crop": shapes, "repeats": args.repeats, "warmup": args.warmup,
           "parameters": params, "stages": pooled,
           "manifest": provenance.manifest("benchmark", cfg, {"phase2": args.phase2, "phase1": args.phase1,
                                                              "split": args.split})}
    provenance.write_json(args.out, res)
    print(f"[benchmark] wrote {args.out}")
    for k, v in pooled.items():
        print(f"  {k:62s} {v['median_s']:.3f} s")
    for k, v in params.items():
        print(f"  parameters {k:40s} {v['total'] / 1e6:.2f} M total, {v['nonzero'] / 1e6:.2f} M non-zero")


if __name__ == "__main__":
    main()
