"""Overall decision confidence calculation for M4 (Day 11).

Uses the weakest-link (``min``) combination over normalized ``[0, 1]`` factors
so any missing, invalid, stale, or degraded evidence directly lowers overall
confidence below ``config.m4.conf_min`` (fail-safe to ``UNCERTAIN``):

    c_modules = 1.0 if (m1_ok and m2_ok and m3.ok) else 0.0
    c_calib   = 1.0 if m3.calib_ok else 0.0
    c_ego     = 1.0 if ego speed is valid, finite, and non-negative else 0.0
    c_fresh   = 1.0 if input age is in [0, stale_s] (or now_t is None) else 0.0
    c_image   = clip(m3.image_quality, 0, 1)
    c_lane    = clip(lane_conf, 0, 1) if (m2_ok and not lane_synthetic and lane_conf is not None) else 0.0
    c_est     = min(est_conf of relevant vehicles), or 1.0 if none are present

    confidence = min(c_modules, c_calib, c_ego, c_fresh, c_image, c_lane, c_est)

Every factor is strictly monotonic: degrading any single input can never
increase ``confidence``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from sova.config import SovaConfig
from sova.types import M3Output, VehicleState


def _clip01(value: float | None) -> float:
    if value is None or not math.isfinite(value):
        return 0.0
    return float(max(0.0, min(1.0, value)))


@dataclass(frozen=True)
class ConfidenceBreakdown:
    """Component confidences contributing to the overall M4 confidence score."""

    overall: float
    c_modules: float
    c_calib: float
    c_ego: float
    c_fresh: float
    c_image: float
    c_lane: float
    c_est: float


def compute_overall_confidence(
    m3: M3Output,
    cfg: SovaConfig,
    *,
    relevant_vehicles: Sequence[VehicleState],
    lane_conf: float | None,
    lane_synthetic: bool,
    m1_ok: bool,
    m2_ok: bool,
    now_t: float | None = None,
) -> ConfidenceBreakdown:
    """Compute the weakest-link overall confidence in ``[0, 1]``."""
    c_modules = 1.0 if (m1_ok and m2_ok and m3.ok) else 0.0
    c_calib = 1.0 if m3.calib_ok else 0.0

    ego_valid = (
        m3.ego_speed.valid
        and m3.ego_speed.mps is not None
        and math.isfinite(m3.ego_speed.mps)
        and m3.ego_speed.mps >= 0.0
    )
    if ego_valid and math.isfinite(m3.t) and math.isfinite(m3.ego_speed.t):
        ego_age = float(m3.t) - float(m3.ego_speed.t)
        if ego_age < 0.0 or ego_age > float(cfg.m3.ego_speed.stale_s):
            ego_valid = False
    c_ego = 1.0 if ego_valid else 0.0

    if now_t is None:
        c_fresh = 1.0
    elif not math.isfinite(now_t) or not math.isfinite(m3.t):
        c_fresh = 0.0
    else:
        age = float(now_t) - float(m3.t)
        c_fresh = 1.0 if (0.0 <= age <= float(cfg.m4.stale_s)) else 0.0

    c_image = _clip01(m3.image_quality)

    if not m2_ok or lane_synthetic or lane_conf is None:
        c_lane = 0.0
    else:
        c_lane = _clip01(lane_conf)

    if relevant_vehicles:
        c_est = min(_clip01(vs.est_conf) for vs in relevant_vehicles)
    else:
        c_est = 1.0

    overall = min(c_modules, c_calib, c_ego, c_fresh, c_image, c_lane, c_est)
    return ConfidenceBreakdown(
        overall=overall,
        c_modules=c_modules,
        c_calib=c_calib,
        c_ego=c_ego,
        c_fresh=c_fresh,
        c_image=c_image,
        c_lane=c_lane,
        c_est=c_est,
    )
