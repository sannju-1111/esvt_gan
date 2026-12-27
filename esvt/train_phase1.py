"""Train Phase I: the degradation-aware edge-enhanced generator (conditional GAN, Eq. 12).

    python -m esvt.train_phase1 --data /path/to/BraTS2021 --out runs/phase1 --split runs/split.json
    python -m esvt.train_phase1 ... --out runs/phase1_noedge --set phase1.lambda_edge=0     # ablation row

Each training patch is degraded on the fly (random slice thickness from phase1.thickness and up to
phase1.max_missing missing sequences) and the generator learns to restore the original patch. The best
generator (highest validation PSNR on phase1.val_conditions) is saved to <out>/best.pt.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import provenance
from .config import get_device
from .data import CONDITIONS, apply_condition, get_case
from .image_metrics import volume_quality
from .infer import complete
from .losses import discriminator_loss, generator_loss
from .models import build_discriminator, build_generator, count_parameters
from .runs import Stopper, append_history, base_parser, loader, save, setup_run


def validate_generator(G, cases, cfg, device) -> dict:
    n = cfg["max_val_cases"] or len(cases)
    res = {c: {"psnr": [], "ssim": [], "psnr_linear": []} for c in cfg["phase1"]["val_conditions"]}
    for case in cases[:n]:
        d = get_case(case, cfg["data"]["cache_dir"])
        for c in res:
            cond, _, lin = apply_condition(d["image"], c)
            q = volume_quality(d["image"], complete(G, cond, cfg, device), d["brain"])
            res[c]["psnr"].append(q["psnr"]); res[c]["ssim"].append(q["ssim"])
            if CONDITIONS[c][0] > 1:
                res[c]["psnr_linear"].append(volume_quality(d["image"], lin, d["brain"])["psnr"])
    out = {}
    for c, r in res.items():
        for k, v in r.items():
            if v:
                out[f"val_{c}_{k}"] = float(np.mean(v))
    out["val_psnr_mean"] = float(np.mean([out[f"val_{c}_psnr"] for c in res]))
    return out


def main(argv=None):
    args = base_parser(__doc__).parse_args(argv)
    out, cfg, sets, split_path, info = setup_run(args, "phase1")
    c1, device = cfg["phase1"], get_device()
    amp = bool(cfg["amp"]) and device.type == "cuda"

    G, D = build_generator(c1).to(device), build_discriminator(c1).to(device)
    optG = torch.optim.Adam(G.parameters(), lr=cfg["lr"], betas=tuple(c1["betas"]))
    optD = torch.optim.Adam(D.parameters(), lr=cfg["lr"], betas=tuple(c1["betas"]))
    scG, scD = torch.amp.GradScaler("cuda", enabled=amp), torch.amp.GradScaler("cuda", enabled=amp)
    stopper, start = Stopper(cfg["patience"], cfg["time_limit_hours"]), 1
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        G.load_state_dict(ck["generator"]); D.load_state_dict(ck["discriminator"])
        optG.load_state_dict(ck["optG"]); optD.load_state_dict(ck["optD"])
        scG.load_state_dict(ck["scG"]); scD.load_state_dict(ck["scD"])
        stopper.state, start = ck["stopper"], ck["epoch"] + 1
        print(f"[phase1] resumed at epoch {start}")

    params = {"generator": count_parameters(G), "discriminator": count_parameters(D)}
    provenance.write_json(out / "manifest.json", provenance.manifest(
        "phase1_training", cfg, {"split": split_path}, status="running", data=info, parameters=params))
    dl, accum, status = loader(sets["train"], cfg, "phase1"), cfg["grad_accum"], "completed"

    for epoch in range(start, cfg["epochs"] + 1):
        t0, logs = time.time(), {"loss_D": [], "loss_G": [], "adv": [], "rec": [], "edge": []}
        G.train(); D.train()
        optG.zero_grad(set_to_none=True); optD.zero_grad(set_to_none=True)
        for step, b in enumerate(dl):
            c = b["cond"].flatten(0, 1).to(device, non_blocking=True)
            x = b["target"].flatten(0, 1).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                fake = G(c)
            # discriminator
            D.requires_grad_(True)
            with torch.autocast(device_type=device.type, enabled=amp):
                d_real, d_fake = D(c, x), D(c, fake.detach())
            loss_d = discriminator_loss(d_real.float(), d_fake.float())
            scD.scale(loss_d / accum).backward()
            # generator (discriminator frozen so its gradients come only from loss_d)
            D.requires_grad_(False)
            with torch.autocast(device_type=device.type, enabled=amp):
                d_fake_g = D(c, fake)
            lg = generator_loss(d_fake_g.float(), x.float(), fake.float(), c1["lambda_rec"], c1["lambda_edge"])
            scG.scale(lg["total"] / accum).backward()
            if (step + 1) % accum == 0:
                scD.step(optD); scD.update(); optD.zero_grad(set_to_none=True)
                scG.step(optG); scG.update(); optG.zero_grad(set_to_none=True)
            logs["loss_D"].append(loss_d.item()); logs["loss_G"].append(lg["total"].item())
            for k in ("adv", "rec", "edge"):
                logs[k].append(lg[k].item())
        D.requires_grad_(True)
        row = {"epoch": epoch, **{k: float(np.mean(v)) for k, v in logs.items()}}
        if epoch % cfg["val_every"] == 0 or epoch == cfg["epochs"]:
            v = validate_generator(G, sets["val"], cfg, device)
            row.update(v)
            if stopper.improved(v["val_psnr_mean"], epoch):
                save(out / "best.pt", {"kind": "phase1", "generator": G.state_dict(), "config": cfg,
                                       "epoch": epoch, "val": v})
        row["seconds"] = time.time() - t0
        append_history(out / "history.csv", row)
        save(out / "last.pt", {"kind": "phase1_last", "generator": G.state_dict(), "discriminator": D.state_dict(),
                               "optG": optG.state_dict(), "optD": optD.state_dict(), "scG": scG.state_dict(),
                               "scD": scD.state_dict(), "stopper": stopper.state, "epoch": epoch, "config": cfg})
        print(f"[phase1] epoch {epoch}: " + ", ".join(f"{k} {v:.4g}" for k, v in row.items() if k != "epoch"),
              flush=True)
        reason = stopper.reason(epoch, row["seconds"])
        if reason:
            status = reason
            break

    provenance.write_json(out / "manifest.json", provenance.manifest(
        "phase1_training", cfg, {"split": split_path, "best": out / "best.pt", "last": out / "last.pt"},
        status=status, data=info, best_epoch=stopper.state["best_epoch"], best_val_psnr=stopper.state["best"],
        parameters=params))
    print(f"[phase1] {status}; best validation PSNR {stopper.state['best']:.2f} dB at epoch {stopper.state['best_epoch']}")


if __name__ == "__main__":
    main()
