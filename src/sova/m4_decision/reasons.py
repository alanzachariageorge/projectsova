"""Explainable reason codes for the M4 overtaking decision rule engine (Day 11)."""

from __future__ import annotations

from enum import Enum


class ReasonCode(str, Enum):
    """Structured reason codes emitted by M4 rules."""

    # Rule tier 1: validity / freshness / module health -> UNCERTAIN
    MODULE_FAILED = "MODULE_FAILED"
    STALE_INPUT = "STALE_INPUT"
    CALIB_INVALID = "CALIB_INVALID"
    EGO_SPEED_INVALID = "EGO_SPEED_INVALID"

    # Rule tier 2: confirmed hazards -> UNSAFE
    ONCOMING_TOO_CLOSE = "ONCOMING_TOO_CLOSE"
    TTC_TOO_SHORT = "TTC_TOO_SHORT"
    LEAD_TOO_CLOSE = "LEAD_TOO_CLOSE"
    PASSING_LANE_BLOCKED = "PASSING_LANE_BLOCKED"

    # Rule tier 3: uncertainty / insufficient evidence -> UNCERTAIN
    OPPOSITE_LOST_RECENTLY = "OPPOSITE_LOST_RECENTLY"
    LANE_UNRELIABLE = "LANE_UNRELIABLE"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    RANGE_INSUFFICIENT = "RANGE_INSUFFICIENT"
    UNCONFIRMED_HAZARD = "UNCONFIRMED_HAZARD"
    UNRESOLVED_OBSTACLE = "UNRESOLVED_OBSTACLE"

    # Rule tier 4: no hazard and all checks pass -> SAFE recommendation
    CLEAR = "CLEAR"


REASON_MESSAGES: dict[ReasonCode, str] = {
    ReasonCode.MODULE_FAILED: "One or more upstream modules reported failure.",
    ReasonCode.STALE_INPUT: "Perception input is older than the allowed staleness limit.",
    ReasonCode.CALIB_INVALID: "Camera calibration is missing or mismatched for this frame.",
    ReasonCode.EGO_SPEED_INVALID: "Host vehicle speed is missing, invalid, or stale.",
    ReasonCode.ONCOMING_TOO_CLOSE: "An opposing-lane vehicle is closer than the required overtaking distance.",
    ReasonCode.TTC_TOO_SHORT: "Time-to-collision to an oncoming vehicle is below the safety multiple of overtaking time.",
    ReasonCode.LEAD_TOO_CLOSE: "Vehicle ahead in the ego lane is too close to return safely.",
    ReasonCode.PASSING_LANE_BLOCKED: "A vehicle in the adjacent passing lane blocks the overtaking corridor.",
    ReasonCode.OPPOSITE_LOST_RECENTLY: "A confirmed oncoming or opposing-lane vehicle track was lost recently.",
    ReasonCode.LANE_UNRELIABLE: "Lane geometry is missing, synthetic, or below minimum confidence.",
    ReasonCode.LOW_CONFIDENCE: "Overall decision confidence is below the minimum threshold.",
    ReasonCode.RANGE_INSUFFICIENT: "Required overtaking distance exceeds the configured perception range.",
    ReasonCode.UNCONFIRMED_HAZARD: "A potential hazard was seen on an unconfirmed (tentative) track.",
    ReasonCode.UNRESOLVED_OBSTACLE: "A relevant vehicle has missing distance or unresolved direction.",
    ReasonCode.CLEAR: "No hazard detected within range and confidence checks passed (recommendation only).",
}


def format_reason_summary(reasons: tuple[ReasonCode, ...]) -> str:
    """Return a concise human-readable sentence describing the ordered reason codes."""
    if not reasons:
        return "No decision reasons recorded."
    parts = [REASON_MESSAGES.get(code, code.value) for code in reasons]
    return " ".join(parts)
