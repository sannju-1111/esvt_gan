"""Adaptive inference: run Phase I only when the scan is incomplete (manuscript Section 4.5)."""
from __future__ import annotations

from dataclasses import dataclass

REQUIRED = ("T1", "T1ce", "T2", "FLAIR")


@dataclass
class CompletenessDecision:
    run_phase1: bool
    reasons: list[str]


def needs_completion(spacing_mm, available, max_spacing_mm: float = 1.5,
                     required=REQUIRED) -> CompletenessDecision:
    """Decide from the image header whether Phase I is needed.

    ``spacing_mm``: voxel spacing of the acquired series (any order); ``available``: names of the
    sequences present. Phase I runs if any spacing exceeds ``max_spacing_mm`` or a required
    sequence is missing.
    """
    reasons = []
    coarse = [s for s in spacing_mm if s > max_spacing_mm]
    if coarse:
        reasons.append(f"slice spacing {max(coarse):.1f} mm > {max_spacing_mm:.1f} mm")
    missing = [m for m in required if m not in set(available)]
    if missing:
        reasons.append("missing " + ", ".join(missing))
    return CompletenessDecision(run_phase1=bool(reasons), reasons=reasons or ["complete isotropic input"])


def run_adaptive(x, spacing_mm, available, phase1, phase2):
    """Call ``phase1`` (completion) only when needed, then ``phase2`` (segmentation).

    Returns ``(segmentation_output, decision)``.
    """
    decision = needs_completion(spacing_mm, available)
    volume = phase1(x) if decision.run_phase1 else x
    return phase2(volume), decision
