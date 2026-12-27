"""Statistics and timing for the evaluation protocol (manuscript Section 7.4)."""
from __future__ import annotations

import time

import numpy as np
from scipy.stats import wilcoxon


def bootstrap_ci(values, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile bootstrap (1 − alpha) confidence interval over patients."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm–Bonferroni adjusted p-values."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def paired_tests(per_patient: dict[str, np.ndarray], reference: str) -> dict[str, dict[str, float]]:
    """Two-sided Wilcoxon signed-rank test of ``reference`` against every other method, Holm-corrected.

    ``per_patient`` maps method name -> per-patient metric values in the same patient order.
    """
    ref = np.asarray(per_patient[reference], float)
    raw = {}
    diffs = {}
    for name, vals in per_patient.items():
        if name == reference:
            continue
        vals = np.asarray(vals, float)
        raw[name] = float(wilcoxon(ref, vals).pvalue)
        diffs[name] = float(np.median(ref - vals))
    adj = holm(raw)
    return {k: {"median_difference": diffs[k], "p": raw[k], "p_holm": adj[k]} for k in raw}


def stratify_by_volume(values, volumes_ml, n_bins: int = 3) -> list[dict[str, float]]:
    """Mean metric per volume quantile bin (e.g. small / medium / large tumours)."""
    v, vol = np.asarray(values, float), np.asarray(volumes_ml, float)
    edges = np.quantile(vol, np.linspace(0, 1, n_bins + 1))
    out = []
    for b in range(n_bins):
        sel = (vol >= edges[b]) & ((vol <= edges[b + 1]) if b == n_bins - 1 else (vol < edges[b + 1]))
        out.append({"from_ml": float(edges[b]), "to_ml": float(edges[b + 1]), "n": int(sel.sum()),
                    "mean": float(np.nanmean(v[sel])) if sel.any() else float("nan")})
    return out


def benchmark(fn, *args, warmup: int = 3, repeats: int = 20) -> dict[str, float]:
    """Wall-clock latency of ``fn(*args)`` in ms; synchronises CUDA if available."""
    try:
        import torch
        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    except ImportError:  # pragma: no cover
        sync = lambda: None
    for _ in range(warmup):
        fn(*args)
    sync()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        sync()
        times.append((time.perf_counter() - t0) * 1000.0)
    t = np.array(times)
    return {"mean_ms": float(t.mean()), "sd_ms": float(t.std(ddof=1)), "median_ms": float(np.median(t))}
