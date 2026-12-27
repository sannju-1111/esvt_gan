"""BraTS data: discovery, loading, preprocessing, patient-level splits, training patches and degradations.

Supported layouts
* BraTS2021 (and 2020 NIfTI): ``<case>/<case>_{flair,t1,t1ce,t2,seg}.nii.gz``, labels 0/1/2/4.
* BraTS2023 glioma: ``<case>/<case>-{t2f,t1n,t1c,t2w,seg}.nii.gz``, labels 0/1/2/3.
* Kaggle BraTS2020 h5 slices: ``volume_<v>_slice_<s>.h5`` (see brats_h5.py).

Everything is converted to: image (4, D, H, W) float32 in the order FLAIR, T1, T1ce, T2, axial slices along
D; labels (D, H, W) uint8 with 0 background, 1 necrotic core (NCR), 2 oedema (ED), 3 enhancing tumour (ET).
Regions are ET = {3}, TC = {1, 3}, WT = {1, 2, 3}, stacked in the order (ET, TC, WT).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from esvt_extensions.degradation import degrade

from . import brats_h5

MODALITIES = ("FLAIR", "T1", "T1ce", "T2")
_KEYS = {"FLAIR": ("flair", "t2f"), "T1": ("t1", "t1n"), "T1ce": ("t1ce", "t1c"), "T2": ("t2", "t2w")}

# Acquisition conditions for the robustness protocol (manuscript Section 7.3): (slice thickness, dropped sequences)
CONDITIONS = {
    "complete": (1, ()),
    "k3": (3, ()), "k5": (5, ()), "k7": (7, ()),
    "no_T1ce": (1, ("T1ce",)), "no_FLAIR": (1, ("FLAIR",)), "no_T2": (1, ("T2",)), "no_T1": (1, ("T1",)),
    "k5_no_T1ce": (5, ("T1ce",)),
}


# ----------------------------------------------------------------------------------------- discovery
def _stem(name: str) -> str:
    return re.sub(r"\.nii(\.gz)?$", "", name, flags=re.I)


def _tail(name: str) -> str:
    return re.split(r"[_-]", _stem(name))[-1].lower()


def discover(root, fmt: str = "auto") -> list[dict]:
    """List the cases under ``root``. Each case is {id, format, paths}."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    if fmt == "auto":
        fmt = "h5" if next(root.glob("volume_*_slice_*.h5"), None) is not None else "nifti"
    if fmt == "h5":
        return [{"id": f"volume_{v:03d}", "format": "h5", "paths": paths}
                for v, paths in brats_h5.index_folder(str(root)).items()]
    cases = []
    for seg in sorted(root.rglob("*.nii*")):
        if _tail(seg.name) != "seg":
            continue
        files = [p for p in seg.parent.iterdir() if p.name.lower().endswith((".nii", ".nii.gz"))]
        paths = {}
        for m, keys in _KEYS.items():
            hits = [p for p in files if _tail(p.name) in keys]
            if len(hits) == 1:
                paths[m] = str(hits[0])
        if len(paths) == 4:
            paths["seg"] = str(seg)
            cases.append({"id": seg.parent.name, "format": "nifti", "paths": paths})
    if not cases:
        raise RuntimeError(f"no BraTS cases found under {root}")
    return cases


def patient_of(case_id: str) -> str:
    """BraTS2023 ids (BraTS-GLI-00000-001) carry a time-point suffix; group time points of one patient."""
    m = re.match(r"^(BraTS-[A-Z]+-\d+)-\d+$", case_id)
    return m.group(1) if m else case_id


def dataset_fingerprint(cases: list[dict]) -> str:
    h = hashlib.sha256()
    for c in sorted(cases, key=lambda c: c["id"]):
        h.update(c["id"].encode())
        paths = c["paths"] if isinstance(c["paths"], list) else list(c["paths"].values())
        for p in paths:
            h.update(str(Path(p).stat().st_size).encode())
    return h.hexdigest()


def make_or_load_split(cases: list[dict], path, seed: int = 42, val_fraction: float = 0.1,
                       test_fraction: float = 0.2) -> dict:
    """Patient-level train/val/test split, written once to ``path`` and reused by every later run."""
    path = Path(path)
    ids = sorted(c["id"] for c in cases)
    if path.exists():
        split = json.loads(path.read_text())
        missing = set(split["train"] + split["val"] + split["test"]) - set(ids)
        if missing:
            raise RuntimeError(f"split file {path} names {len(missing)} cases that are not in the data folder")
        return split
    patients = sorted({patient_of(i) for i in ids})
    rng = np.random.default_rng(seed)
    order = [patients[i] for i in rng.permutation(len(patients))]
    n_test = int(round(test_fraction * len(order)))
    n_val = max(1, int(round(val_fraction * len(order))))
    test_p, val_p = set(order[:n_test]), set(order[n_test:n_test + n_val])
    split = {"seed": seed, "n_cases": len(ids), "n_patients": len(patients),
             "test": [i for i in ids if patient_of(i) in test_p],
             "val": [i for i in ids if patient_of(i) in val_p],
             "train": [i for i in ids if patient_of(i) not in test_p | val_p]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=1))
    return split


# ------------------------------------------------------------------------------- loading and preprocessing
def load_raw(case: dict):
    """Return image (4, D, H, W) float32, labels (D, H, W) uint8, brain mask, spacing (mm, D/H/W order)."""
    if case["format"] == "h5":
        img, lab = brats_h5.load_volume(case["paths"])
        return img, lab, brats_h5.brain_mask(img), (1.0, 1.0, 1.0)
    import nibabel as nib
    chans, spacing = [], None
    for m in MODALITIES:
        nii = nib.load(case["paths"][m])
        chans.append(np.transpose(np.asarray(nii.dataobj, dtype=np.float32), (2, 1, 0)))
        spacing = tuple(float(s) for s in nii.header.get_zooms()[:3][::-1])
    lab = np.transpose(np.asarray(nib.load(case["paths"]["seg"]).dataobj), (2, 1, 0)).astype(np.uint8)
    values = set(np.unique(lab).tolist())
    if 4 in values:                     # BraTS2021 / 2020 encode ET as 4
        if 3 in values:
            raise ValueError(f"{case['id']}: labels contain both 3 and 4")
        lab[lab == 4] = 3
    if not values <= {0, 1, 2, 3, 4}:
        raise ValueError(f"{case['id']}: unexpected label values {sorted(values)}")
    img = np.stack(chans)
    return img, lab, (img != 0).any(0), spacing


def preprocess(img, lab, brain, margin: int = 2):
    """Crop to the brain bounding box and z-score each sequence inside the brain (0 outside)."""
    idx = np.nonzero(brain)
    lo = [max(int(i.min()) - margin, 0) for i in idx]
    hi = [min(int(i.max()) + margin + 1, s) for i, s in zip(idx, brain.shape)]
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    img, lab, brain = img[(slice(None),) + sl].copy(), lab[sl].copy(), brain[sl]
    for c in range(img.shape[0]):
        v = img[c][brain]
        img[c] = np.where(brain, (img[c] - v.mean()) / max(float(v.std()), 1e-6), 0.0)
    return img.astype(np.float32), lab, brain, [lo, hi]


def get_case(case: dict, cache_dir=None) -> dict:
    """Preprocessed case, from the npz cache when available."""
    if cache_dir:
        f = Path(cache_dir) / f"{case['id']}.npz"
        if f.exists():
            d = np.load(f)
            return {"id": case["id"], "image": d["image"].astype(np.float32), "labels": d["labels"],
                    "brain": d["brain"], "bbox": d["bbox"].tolist(), "spacing": tuple(d["spacing"].tolist()),
                    "fg": d["fg"]}
    img, lab, brain, spacing = load_raw(case)
    img, lab, brain, bbox = preprocess(img, lab, brain)
    fg = np.argwhere(lab > 0).astype(np.int16)
    if len(fg) > 20000:
        fg = fg[np.random.default_rng(0).choice(len(fg), 20000, replace=False)]
    out = {"id": case["id"], "image": img, "labels": lab, "brain": brain, "bbox": bbox, "spacing": spacing, "fg": fg}
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        tmp = Path(cache_dir) / f"{case['id']}.{os.getpid()}.tmp.npz"     # one temp file per process
        np.savez(tmp, image=img.astype(np.float16), labels=lab, brain=brain, bbox=np.array(bbox),
                 spacing=np.array(spacing), fg=fg)
        try:
            tmp.replace(Path(cache_dir) / f"{case['id']}.npz")
        except PermissionError:          # another process wrote the same case at the same time (Windows)
            tmp.unlink(missing_ok=True)
    return out


def prepare_cache(cases: list[dict], cache_dir) -> None:
    """Preprocess every case once, in this process, so data-loader workers only read the cache."""
    if not cache_dir:
        return
    todo = [c for c in cases if not (Path(cache_dir) / f"{c['id']}.npz").exists()]
    for i, c in enumerate(todo, 1):
        get_case(c, cache_dir)
        print(f"  cached {c['id']} ({i}/{len(todo)})", flush=True)


def regions(labels: np.ndarray) -> np.ndarray:
    """Labels -> (3, ...) bool regions (ET, TC, WT)."""
    et = labels == 3
    tc = et | (labels == 1)
    return np.stack([et, tc, labels > 0])


def regions_t(labels: torch.Tensor) -> torch.Tensor:
    et = labels == 3
    tc = et | (labels == 1)
    return torch.stack([et, tc, labels > 0], dim=1).float()


# ------------------------------------------------------------------------------------- degradations
def apply_condition(img: np.ndarray, condition: str):
    """Degrade a full (4, D, H, W) volume. Returns (conditioning (9, ...), zero_filled (4, ...), linear (4, ...))."""
    k, dropped = CONDITIONS[condition]
    drop = [MODALITIES.index(m) for m in dropped]      # pass indices: the channel order is ours
    cond, interp, _, _ = degrade(img, thickness=k, drop=drop, axis=1)
    return cond, cond[:4].copy(), interp


def random_degradation(x: np.ndarray, rng: np.random.Generator, cfg1: dict):
    k = int(rng.choice(cfg1["thickness"]))
    drop = []
    if rng.random() < cfg1["p_missing"] and cfg1["max_missing"] > 0:
        n = int(rng.integers(1, min(cfg1["max_missing"], 3) + 1))
        drop = rng.choice(4, size=n, replace=False).tolist()
    cond, _, _, _ = degrade(x, thickness=k, drop=drop, axis=1)
    return cond


# ------------------------------------------------------------------------------------- training patches
def _crop(img, lab, start, size):
    sl = tuple(slice(s, s + p) for s, p in zip(start, size))
    return img[(slice(None),) + sl], lab[sl]


def _pad_to(img, lab, size):
    pad = [(0, max(0, p - s)) for s, p in zip(lab.shape, size)]
    if any(b for _, b in pad):
        img = np.pad(img, [(0, 0)] + pad)
        lab = np.pad(lab, pad)
    return img, lab


def sample_patch(case: dict, size, fg_prob: float, rng: np.random.Generator):
    img, lab = _pad_to(case["image"], case["labels"], size)
    shape = lab.shape
    if len(case["fg"]) and rng.random() < fg_prob:
        centre = case["fg"][rng.integers(len(case["fg"]))].astype(int)
    else:
        centre = np.array([rng.integers(s) for s in shape])
    start = [int(np.clip(c - p // 2, 0, s - p)) for c, p, s in zip(centre, size, shape)]
    return _crop(img, lab, start, size)


def augment(x, y, rng, cfg_aug):
    if cfg_aug.get("flip"):
        for ax in range(3):
            if rng.random() < 0.5:
                x, y = np.flip(x, ax + 1), np.flip(y, ax)
    s, t = cfg_aug.get("intensity_scale", 0), cfg_aug.get("intensity_shift", 0)
    if s or t:
        nz = x != 0
        scale = 1 + rng.uniform(-s, s, size=(x.shape[0], 1, 1, 1))
        shift = rng.uniform(-t, t, size=(x.shape[0], 1, 1, 1))
        x = np.where(nz, x * scale + shift, 0.0)
    return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(y)


class PatchDataset(Dataset):
    """Random patches from random training cases. ``mode`` = "seg" (image, label) or "phase1" (cond, target)."""

    def __init__(self, cases: list[dict], cfg: dict, mode: str = "seg", length: int | None = None):
        self.cases, self.cfg, self.mode = cases, cfg, mode
        self.length = length or cfg["iters_per_epoch"] * cfg["cases_per_batch"] * cfg["grad_accum"]
        self._mem: OrderedDict = OrderedDict()

    def __len__(self):
        return self.length

    def _get(self, case):
        if case["id"] in self._mem:
            self._mem.move_to_end(case["id"])
            return self._mem[case["id"]]
        d = get_case(case, self.cfg["data"]["cache_dir"])
        self._mem[case["id"]] = d
        while len(self._mem) > self.cfg["memory_cache"]:
            self._mem.popitem(last=False)
        return d

    def __getitem__(self, i):
        rng = np.random.default_rng([torch.initial_seed() % (2 ** 63), i])
        case = self._get(self.cases[rng.integers(len(self.cases))])
        xs, ys = [], []
        for _ in range(self.cfg["samples_per_case"]):
            x, y = sample_patch(case, self.cfg["patch"], self.cfg["fg_prob"], rng)
            x, y = augment(x, y, rng, self.cfg["augment"])
            if self.mode == "phase1":
                ys.append(x)
                x = random_degradation(x, rng, self.cfg["phase1"])
            else:
                ys.append(y.astype(np.int64))
            xs.append(x)
        key_x, key_y = ("cond", "target") if self.mode == "phase1" else ("image", "label")
        return {key_x: torch.from_numpy(np.stack(xs)), key_y: torch.from_numpy(np.stack(ys))}
