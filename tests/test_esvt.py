"""Tests for the ESVT-GAN code. They run on CPU with tiny synthetic phantoms and tiny networks; they check that
the code is correct and runs end to end, and produce no result about the method itself."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from esvt import benchmark, evaluate, make_tables, train_phase1, train_phase2  # noqa: E402
from esvt.config import load_config  # noqa: E402
from esvt.data import (MODALITIES, PatchDataset, apply_condition, discover, get_case, load_raw,  # noqa: E402
                       make_or_load_split, regions)
from esvt.image_metrics import lesion_changes, psnr, ssim  # noqa: E402
from esvt.losses import seg_loss  # noqa: E402
from esvt.models import (EdgeEnhancementModule, SwinEdgeNet, build_discriminator, build_generator,  # noqa: E402
                         build_segmenter, count_parameters)
from esvt.prune import apply_pruning, clean_state_dict  # noqa: E402
from esvt.synthetic import make_synthetic_brats  # noqa: E402

TINY = ["patch=[32,32,32]", "phase1.embed_dim=12", "phase2.channels=[8,16,32,64]", "phase2.embed_dim=12",
        "iters_per_epoch=2", "epochs=2", "val_every=1", "cases_per_batch=2", "grad_accum=1", "num_workers=0",
        "max_val_cases=2", "amp=false", "phase1.edge_channels=4", "phase2.edge_channels=4", "phase1.disc_channels=8"]


@pytest.fixture(scope="module")
def data2021(tmp_path_factory):
    return make_synthetic_brats(tmp_path_factory.mktemp("b21"), n_cases=8, naming="2021")


def tiny_cfg(root=None):
    cfg = load_config(None, TINY)
    cfg["data"]["root"] = str(root) if root else None
    return cfg


def test_discover_and_labels(data2021, tmp_path):
    cases = discover(data2021)
    assert len(cases) == 8 and set(cases[0]["paths"]) == set(MODALITIES) | {"seg"}
    img, lab, brain, spacing = load_raw(cases[0])
    assert img.shape[0] == 4 and img.shape[1:] == lab.shape == brain.shape
    assert set(np.unique(lab)) <= {0, 1, 2, 3} and 3 in lab          # label 4 mapped to 3
    r = regions(lab)
    assert not (r[0] & ~r[1]).any() and not (r[1] & ~r[2]).any()
    b23 = make_synthetic_brats(tmp_path / "b23", n_cases=2, naming="2023")
    c23 = discover(b23)
    assert len(c23) == 2 and Path(c23[0]["paths"]["T1ce"]).name.endswith("-t1c.nii.gz")
    assert Path(c23[0]["paths"]["T1"]).name.endswith("-t1n.nii.gz")


def test_patient_level_split(tmp_path):
    cases = [{"id": f"BraTS-GLI-{p:05d}-{t:03d}"} for p in range(20) for t in range(2)]
    s = make_or_load_split(cases, tmp_path / "s.json", seed=1, val_fraction=0.1, test_fraction=0.2)
    pat = lambda ids: {i[:-4] for i in ids}
    assert not (pat(s["train"]) & pat(s["test"])) and not (pat(s["train"]) & pat(s["val"]))
    assert make_or_load_split(cases, tmp_path / "s.json") == s                        # reused, not redrawn


def test_conditions_drop_the_right_sequence():
    img = np.ones((4, 14, 8, 8), np.float32)
    cond, zero, lin = apply_condition(img, "no_T1ce")
    t1ce = MODALITIES.index("T1ce")
    assert cond.shape == (9, 14, 8, 8)
    assert zero[t1ce].max() == 0 and all(zero[c].min() == 1 for c in range(4) if c != t1ce)
    assert cond[5 + t1ce].max() == 0 and cond[5].min() == 1                          # availability flags
    cond, zero, lin = apply_condition(img, "k5")
    assert cond[4].sum() == 2 * 8 * 8                                                # 2 acquired slices of 14
    assert np.allclose(lin[:, :12], 1)


def test_patch_dataset(data2021):
    cfg = tiny_cfg(data2021)
    cases = discover(data2021)
    b = PatchDataset(cases, cfg, "seg", length=2)[0]
    assert b["image"].shape == (1, 4, 32, 32, 32) and b["label"].shape == (1, 32, 32, 32)
    b = PatchDataset(cases, cfg, "phase1", length=2)[1]
    assert b["cond"].shape == (1, 9, 32, 32, 32) and b["target"].shape == (1, 4, 32, 32, 32)


def test_edge_module_on_ramp():
    eem = EdgeEnhancementModule(1, 4)
    ramp = torch.arange(8.0)[None, None, :, None, None].expand(1, 1, 8, 8, 8).contiguous()
    r = eem.responses(ramp)[0, :, 2:-2, 2:-2, 2:-2]
    assert torch.allclose(r[0], torch.full_like(r[0], 32.0))                        # d/dz of a z-ramp (Sobel gain 32)
    assert r[1].abs().max() == 0 and r[2].abs().max() == 0 and r[3].abs().max() == 0


def test_networks_and_heads():
    cfg = tiny_cfg()
    G, D = build_generator(cfg["phase1"]), build_discriminator(cfg["phase1"])
    c = torch.randn(1, 9, 32, 32, 32)
    x = G(c)
    assert x.shape == (1, 4, 32, 32, 32) and D(c, x).dim() == 5
    for arch in ("unet", "swin"):
        for head in ("nested", "sigmoid", "softmax"):
            cfg["phase2"].update(arch=arch, head=head)
            m = build_segmenter(cfg["phase2"])
            logits = m(torch.randn(2, 4, 32, 32, 32))
            p = m.region_probs(logits)
            assert p.shape == (2, 3, 32, 32, 32)
            if head != "sigmoid":
                assert (p[:, 0] <= p[:, 1] + 1e-6).all() and (p[:, 1] <= p[:, 2] + 1e-6).all()
            y = torch.randint(0, 4, (2, 32, 32, 32))
            loss = seg_loss(logits, y, head)
            loss.backward()
            assert torch.isfinite(loss)


def test_pruning_roundtrip():
    cfg = tiny_cfg()
    m = build_segmenter(cfg["phase2"])
    before = count_parameters(m)
    assert apply_pruning(m, 0.5) > 0
    sd = clean_state_dict(m)
    fresh = build_segmenter(cfg["phase2"])
    fresh.load_state_dict(sd)
    after = count_parameters(fresh)
    assert after["total"] == before["total"] and after["nonzero"] < 0.7 * before["nonzero"]


def test_image_metrics():
    rng = np.random.default_rng(0)
    a = rng.random((10, 10, 10))
    mask = np.ones_like(a, bool)
    assert psnr(a, a, mask) == float("inf") and abs(ssim(a, a, mask) - 1) < 1e-9
    assert psnr(a, a + 0.1, mask) < psnr(a, a + 0.01, mask)
    ref = np.zeros((20, 20, 20), bool); ref[2:6, 2:6, 2:6] = True
    test = ref.copy(); test[12:16, 12:16, 12:16] = True
    assert lesion_changes(test, ref, 10) == {"hallucinated": 1, "suppressed": 0}
    assert lesion_changes(ref & False, ref, 10) == {"hallucinated": 0, "suppressed": 1}


def test_end_to_end(data2021, tmp_path):
    split = tmp_path / "split.json"
    common = ["--data", str(data2021), "--split", str(split), "--set", *TINY]
    train_phase2.main(["--out", str(tmp_path / "p2"), *common])
    assert (tmp_path / "p2" / "best.pt").exists() and (tmp_path / "p2" / "history.csv").exists()
    with pytest.raises(SystemExit):                                       # refuses to overwrite a run
        train_phase2.main(["--out", str(tmp_path / "p2"), *common])
    train_phase2.main(["--out", str(tmp_path / "p2"), "--resume", "--split", str(split), "--set", "epochs=3"])
    train_phase2.main(["--out", str(tmp_path / "p2pr"), "--init", str(tmp_path / "p2" / "best.pt"), *common,
                       "phase2.prune_amount=0.3", "epochs=1"])
    train_phase1.main(["--out", str(tmp_path / "p1"), *common])
    man = json.loads((tmp_path / "p2" / "manifest.json").read_text())
    assert man["status"] == "completed" and len(man["files"]["best"]["sha256"]) == 64

    ev = tmp_path / "eval"
    evaluate.main(["--phase2", str(tmp_path / "p2pr" / "best.pt"), "--phase1", str(tmp_path / "p1" / "best.pt"),
                   "--split", str(split), "--out", str(ev), "--conditions", "complete", "k3", "no_T1ce",
                   "--force-phase1", "--mc", "2", "--uncertainty", "--meshes", "--bootstrap", "200"])
    s = json.loads((ev / "summary.json").read_text())
    assert {"complete|original", "complete|phase1", "k3|zero", "k3|linear", "k3|phase1", "no_T1ce|zero",
            "no_T1ce|phase1"} <= set(s["results"])
    assert s["results"]["complete|original"]["violation_fraction"][0] == 0.0
    assert s["parameters"]["phase2"]["nonzero"] < s["parameters"]["phase2"]["total"]
    assert "psnr" in s["results"]["k3|phase1"] and "hallucinated_lesions_total" in s["results"]["k3|phase1"]
    ev2 = tmp_path / "eval_sig"
    evaluate.main(["--phase2", str(tmp_path / "p2" / "best.pt"), "--split", str(split), "--out", str(ev2),
                   "--bootstrap", "200", "--set", "infer.overlap=0.25"])

    bj = tmp_path / "bench.json"
    benchmark.main(["--phase2", str(tmp_path / "p2pr" / "best.pt"), "--phase1", str(tmp_path / "p1" / "best.pt"),
                    "--split", str(split), "--out", str(bj), "--cases", "1", "--repeats", "2", "--warmup", "1", "--mc", "2"])
    b = json.loads(bj.read_text())
    assert "Phase I: generator" in b["stages"] and b["parameters"]["phase1_generator"]["total"] > 0

    make_tables.main(["--final", str(ev), "--robustness", str(ev), "--benchmark", str(bj), "--out", str(tmp_path / "tables"),
                      "--ablation", f"unpruned={ev2}", f"pruned={ev}"])
    md = (tmp_path / "tables" / "tables.md").read_text(encoding="utf-8")
    tr = (tmp_path / "tables" / "TRACEABILITY.md").read_text(encoding="utf-8")
    assert "Robustness" in md and "Ablation" in md and "Latency" in md and "SHA-256" in tr
