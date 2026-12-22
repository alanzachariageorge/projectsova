"""Continuous overtaking risk score for display and logging (Day 11).

The actual decision uses the safety-first rule engine in ``rules.py``; this
score provides a smooth monotonic indicator in ``[0, 1]`` built from:

    r_dist = d_required / d_available            (when both are known)
    r_ttc  = T_total / ttc_s                     (when a valid TTC exists)
    r_lead = min_return_gap_m / lead_dist_m      (when a lead vehicle is known)

    r_max = max(r_dist, r_ttc, r_lead)           (0.0 if none defined)
    risk  = r_max / (1.0 + r_max)                (1.0 if r_max is +inf)

Zero extra magic parameters are introduced: ``r = 1.0`` maps to ``risk = 0.5``,
``r = 0.0`` maps to ``risk = 0.0``, and ``r -> +inf`` approaches ``1.0``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RiskBreakdown:
    """Component ratios and final squashed risk score in ``[0, 1]``."""

    risk: float
    r_dist: float
    r_ttc: float
    r_lead: float


def _ratio(numerator: float | None, denominator: float | None) -> float:
    """Compute non-negative ``numerator / denominator`` safely."""
    if numerator is None or not math.isfinite(numerator) or numerator <= 0.0:
        return 0.0
    if denominator is None or not math.isfinite(denominator):
        return 0.0
    if denominator <= 0.0:
        return math.inf
    return float(numerator) / float(denominator)


def _squash(ratio: float) -> float:
    """Map ``[0, +inf]`` monotonically onto ``[0, 1]`` with ``1.0 -> 0.5``."""
    if not math.isfinite(ratio):
        return 1.0 if ratio > 0.0 else 0.0
    if ratio <= 0.0:
        return 0.0
    return float(ratio / (1.0 + ratio))


def compute_risk(
    *,
    t_total_s: float,
    d_required_m: float | None,
    d_available_m: float | None,
    min_ttc_s: float | None,
    min_return_gap_m: float,
    lead_dist_m: float | None,
) -> RiskBreakdown:
    """Compute continuous risk in ``[0, 1]`` from distance, TTC, and lead ratios."""
    r_dist = _ratio(d_required_m, d_available_m)
    r_ttc = _ratio(t_total_s, min_ttc_s)
    r_lead = _ratio(min_return_gap_m, lead_dist_m)
    r_max = max(r_dist, r_ttc, r_lead)
    return RiskBreakdown(
        risk=_squash(r_max),
        r_dist=r_dist,
        r_ttc=r_ttc,
        r_lead=r_lead,
    )
