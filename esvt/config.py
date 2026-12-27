"""Configuration: defaults, JSON config files and command-line overrides (``--set a.b=value``)."""
from __future__ import annotations

import copy
import json
import random

import numpy as np
import torch

DEFAULTS: dict = {
    "seed": 42,
    "data": {
        "root": None,             # BraTS folder (NIfTI case folders) or Kaggle h5 slice folder
        "format": "auto",         # auto | nifti | h5
        "cache_dir": None,        # optional folder for preprocessed .npz copies (much faster loading)
        "val_fraction": 0.1,
        "test_fraction": 0.2,
        "max_cases": None,        # use only the first N cases (debugging)
    },
    "patch": [128, 128, 128],
    "cases_per_batch": 2,         # volumes loaded per step
    "samples_per_case": 1,        # patches drawn per volume
    "grad_accum": 4,              # effective batch = cases_per_batch * samples_per_case * grad_accum
    "fg_prob": 0.5,               # probability that a patch is centred on a tumour voxel
    "num_workers": 4,
    "memory_cache": 8,            # preprocessed volumes kept in RAM per data worker
    "iters_per_epoch": 250,       # optimiser steps per epoch
    "epochs": 300,
    "val_every": 5,
    "patience": 50,               # stop if validation has not improved for this many epochs
    "max_val_cases": None,
    "lr": 1e-4,
    "lr_schedule": "none",        # none | cosine
    "amp": True,                  # mixed precision on CUDA
    "time_limit_hours": None,     # stop cleanly (and save last.pt) before a session limit, e.g. 11.5 on Kaggle
    "infer": {"overlap": 0.5, "sw_batch_size": 2, "mode": "gaussian"},
    "augment": {"flip": True, "intensity_scale": 0.1, "intensity_shift": 0.1},
    "phase1": {
        "embed_dim": 24, "depths": [2, 2, 2, 2], "num_heads": [3, 6, 12, 24], "window": 7,
        "use_eem": True, "edge_channels": 16, "grad_checkpoint": False,
        "lambda_rec": 100.0, "lambda_edge": 10.0,
        "thickness": [1, 3, 5, 7],      # slice thicknesses (mm) sampled during training
        "p_missing": 0.5, "max_missing": 2,
        "disc_channels": 32, "betas": [0.5, 0.999],
        "val_conditions": ["k5", "no_T1ce"],
    },
    "phase2": {
        "arch": "unet",                 # unet (Section 4.3) | swin (Swin encoder + LCA decoder)
        "head": "nested",               # nested | sigmoid (independent regions) | softmax (exclusive labels)
        "channels": [16, 32, 64, 128], "num_res_units": 2, "dropout": 0.1,
        "embed_dim": 24, "depths": [2, 2, 2, 2], "num_heads": [3, 6, 12, 24], "window": 7,
        "use_eem": True, "edge_channels": 16, "grad_checkpoint": False,
        "bce_weight": 0.5,              # beta in Eq. (13)
        "prune_amount": 0.0,            # fraction of filters removed per convolution (structured L1)
    },
}


def deep_update(base: dict, new: dict) -> dict:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def load_config(path: str | None = None, overrides: list[str] | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            deep_update(cfg, json.load(f))
    return apply_overrides(cfg, overrides)


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Apply ``a.b=value`` overrides in place (values parsed as JSON when possible)."""
    for item in overrides or []:
        key, _, value = item.partition("=")
        if not _:
            raise ValueError(f"override must look like a.b=value, got {item!r}")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            if p not in node or not isinstance(node[p], dict):
                raise KeyError(f"unknown config section {p!r} in {key!r}")
            node = node[p]
        if parts[-1] not in node:
            raise KeyError(f"unknown config key {key!r}")
        node[parts[-1]] = _parse_value(value)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
