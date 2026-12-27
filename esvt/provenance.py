"""Provenance records, so every reported number can be traced to the code, data, checkpoint and hardware.

Every training run, evaluation and benchmark writes a manifest with: the exact command, the full config, a
SHA-256 of all source files, the git commit (if any), library versions, GPU/CPU, the dataset fingerprint and
split, and SHA-256 hashes of the checkpoints it used or produced. No host name or user name is recorded.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

PKG_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def code_fingerprint() -> str:
    h = hashlib.sha256()
    for p in sorted(PKG_ROOT.glob("esvt*/**/*.py")):
        h.update(p.relative_to(PKG_ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PKG_ROOT, capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return None
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PKG_ROOT, capture_output=True, text=True,
                               timeout=10).stdout.strip()
        return out.stdout.strip() + ("+uncommitted-changes" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


def environment() -> dict:
    import monai
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "monai": monai.__version__,
           "numpy": np.__version__, "os": platform.platform(), "cpu": platform.processor() or platform.machine(),
           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
           "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    return env


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def manifest(kind: str, cfg: dict | None = None, files: dict | None = None, **extra) -> dict:
    """``files``: name -> path of inputs/outputs to fingerprint (checkpoints, split file)."""
    rec = {"kind": kind, "created_utc": now(), "command": " ".join(sys.argv), "config": cfg,
           "code_sha256": code_fingerprint(), "git_commit": git_commit(), "environment": environment(),
           "files": {k: {"path": str(v), "sha256": sha256_file(v)} for k, v in (files or {}).items()
                     if v and Path(v).exists()}}
    rec.update(extra)
    return rec


def write_json(path, obj) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_default))
    tmp.replace(path)
    return path


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
