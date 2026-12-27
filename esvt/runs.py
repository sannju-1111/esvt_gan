"""Shared training-run plumbing: argument parsing, run folders, data split, loaders, history and stopping."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from esvt_extensions.metrics import dice

from . import provenance
from .config import load_config, set_seed
from .data import (PatchDataset, dataset_fingerprint, discover, get_case, make_or_load_split, prepare_cache,
                   regions)


def base_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", help="JSON config (see configs/); defaults are in esvt/config.py")
    ap.add_argument("--data", help="BraTS data folder (overrides data.root)")
    ap.add_argument("--out", required=True, help="run folder (checkpoints, history.csv, manifests)")
    ap.add_argument("--split", help="split.json shared by all runs; created on first use")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides, e.g. epochs=100")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    return ap


def setup_run(args, kind: str):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists() and not args.resume:
        raise SystemExit(f"{out} already contains last.pt: pass --resume to continue it, or choose a new --out")
    if args.resume and (out / "config.json").exists():
        cfg = load_config(str(out / "config.json"), args.set)       # the run's own config + new overrides
    else:
        cfg = load_config(args.config, args.set)
        if args.data:
            cfg["data"]["root"] = args.data
    if not cfg["data"]["root"]:
        raise SystemExit("no data folder: pass --data or set data.root")
    set_seed(cfg["seed"])
    cases = discover(cfg["data"]["root"], cfg["data"]["format"])
    if cfg["data"]["max_cases"]:
        cases = cases[: int(cfg["data"]["max_cases"])]
    split_path = Path(args.split) if args.split else out / "split.json"
    split = make_or_load_split(cases, split_path, cfg["seed"], cfg["data"]["val_fraction"], cfg["data"]["test_fraction"])
    if not args.resume or not (out / "config.json").exists():
        provenance.write_json(out / "config.json", cfg)
    by_id = {c["id"]: c for c in cases}
    sets = {k: [by_id[i] for i in split[k]] for k in ("train", "val", "test")}
    info = {"dataset_fingerprint": dataset_fingerprint(cases), "split_file": str(split_path),
            "n_train": len(sets["train"]), "n_val": len(sets["val"]), "n_test": len(sets["test"])}
    prepare_cache(cases, cfg["data"]["cache_dir"])
    print(f"[{kind}] {info['n_train']} train / {info['n_val']} val / {info['n_test']} test cases; run folder {out}")
    return out, cfg, sets, split_path, info


def loader(cases, cfg, mode):
    nw = int(cfg["num_workers"])
    return DataLoader(PatchDataset(cases, cfg, mode), batch_size=cfg["cases_per_batch"], shuffle=False,
                      num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0, drop_last=True)


def append_history(path: Path, row: dict) -> None:
    rows = []
    if path.exists():
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    rows.append({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


class Stopper:
    """Early stopping on a validation score (higher is better) plus an optional wall-clock limit."""

    def __init__(self, patience: int, time_limit_hours: float | None, state: dict | None = None):
        self.patience, self.limit = patience, (time_limit_hours or 0) * 3600
        self.state = state or {"best": float("-inf"), "best_epoch": 0}
        self.t0 = time.time()

    def improved(self, score: float, epoch: int) -> bool:
        if score > self.state["best"]:
            self.state.update(best=float(score), best_epoch=epoch)
            return True
        return False

    def reason(self, epoch: int, epoch_seconds: float) -> str | None:
        if self.state["best_epoch"] and epoch - self.state["best_epoch"] >= self.patience:
            return "early_stop"
        if self.limit and time.time() - self.t0 + 1.5 * epoch_seconds > self.limit:
            return "time_limit"
        return None


def validate_segmenter(model, cases, cfg, device) -> dict:
    from .infer import segment
    n = cfg["max_val_cases"] or len(cases)
    scores = {"ET": [], "TC": [], "WT": []}
    for case in cases[:n]:
        d = get_case(case, cfg["data"]["cache_dir"])
        pred = segment(model, d["image"], cfg, device)["prob"] >= 0.5
        ref = regions(d["labels"])
        for i, r in enumerate(scores):
            scores[r].append(dice(pred[i], ref[i]))
    out = {f"val_dice_{r}": float(sum(v) / len(v)) for r, v in scores.items()}
    out["val_dice_mean"] = sum(out.values()) / 3
    return out


def save(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load_json(path):
    return json.loads(Path(path).read_text())
