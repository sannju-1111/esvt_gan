"""Train Phase II (segmentation with the nested region head) on complete volumes.

    python -m esvt.train_phase2 --data /path/to/BraTS2021 --out runs/phase2 --split runs/split.json
    python -m esvt.train_phase2 --out runs/phase2 --resume                      # continue after a time limit
    python -m esvt.train_phase2 --out runs/phase2_pruned --split runs/split.json \
        --init runs/phase2/best.pt --set phase2.prune_amount=0.3 epochs=50       # prune + fine-tune

Writes <out>/best.pt (best validation mean Dice), last.pt, history.csv, config.json, manifest.json.
The test cases are never used here.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import provenance
from .config import get_device
from .losses import seg_loss
from .models import build_segmenter, count_parameters
from .prune import apply_pruning, clean_state_dict
from .runs import Stopper, append_history, base_parser, loader, save, setup_run, validate_segmenter


def main(argv=None):
    ap = base_parser(__doc__)
    ap.add_argument("--init", help="initialise from a Phase II checkpoint (e.g. before pruning)")
    args = ap.parse_args(argv)
    out, cfg, sets, split_path, info = setup_run(args, "phase2")
    c2, device = cfg["phase2"], get_device()
    amp = bool(cfg["amp"]) and device.type == "cuda"

    model = build_segmenter(c2).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["model"])
    if c2["prune_amount"] > 0:
        n = apply_pruning(model, float(c2["prune_amount"]))
        print(f"[phase2] structured pruning of {n} convolutions, amount {c2['prune_amount']}")
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"]) if cfg["lr_schedule"] == "cosine" else None
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    stopper, start = Stopper(cfg["patience"], cfg["time_limit_hours"]), 1

    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        if sched and ck.get("sched"):
            sched.load_state_dict(ck["sched"])
        stopper.state, start = ck["stopper"], ck["epoch"] + 1
        print(f"[phase2] resumed at epoch {start}")

    files = {"split": split_path, "init": args.init}
    provenance.write_json(out / "manifest.json", provenance.manifest(
        "phase2_training", cfg, files, status="running", data=info, parameters=count_parameters(model)))
    dl, accum, status = loader(sets["train"], cfg, "seg"), cfg["grad_accum"], "completed"

    for epoch in range(start, cfg["epochs"] + 1):
        t0, losses = time.time(), []
        model.train()
        opt.zero_grad(set_to_none=True)
        for step, b in enumerate(dl):
            x = b["image"].flatten(0, 1).to(device, non_blocking=True)
            y = b["label"].flatten(0, 1).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(x)
            loss = seg_loss(logits, y, c2["head"], c2["bce_weight"])
            scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        if sched:
            sched.step()
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "lr": opt.param_groups[0]["lr"]}
        if epoch % cfg["val_every"] == 0 or epoch == cfg["epochs"]:
            v = validate_segmenter(model, sets["val"], cfg, device)
            row.update(v)
            if stopper.improved(v["val_dice_mean"], epoch):
                save(out / "best.pt", {"kind": "phase2", "model": clean_state_dict(model), "config": cfg,
                                       "epoch": epoch, "val": v})
        row["seconds"] = time.time() - t0
        append_history(out / "history.csv", row)
        save(out / "last.pt", {"kind": "phase2_last", "model": model.state_dict(), "opt": opt.state_dict(),
                               "scaler": scaler.state_dict(), "sched": sched.state_dict() if sched else None,
                               "stopper": stopper.state, "epoch": epoch, "config": cfg})
        print(f"[phase2] epoch {epoch}: " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                                                    for k, v in row.items() if k != "epoch"), flush=True)
        reason = stopper.reason(epoch, row["seconds"])
        if reason:
            status = reason
            break

    provenance.write_json(out / "manifest.json", provenance.manifest(
        "phase2_training", cfg, {**files, "best": out / "best.pt", "last": out / "last.pt"}, status=status,
        data=info, best_epoch=stopper.state["best_epoch"], best_val_dice_mean=stopper.state["best"],
        parameters=count_parameters(model)))
    print(f"[phase2] {status}; best validation mean Dice {stopper.state['best']:.4f} at epoch {stopper.state['best_epoch']}")


if __name__ == "__main__":
    main()
