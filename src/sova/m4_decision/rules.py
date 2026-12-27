"""Pure overtaking-gap math and safety-first rule engine for M4 (Day 11).

No state machine or hysteresis is implemented here (that is Day 12).

Math (truck's frame of reference; derived in ``docs/ARCHITECTURE.md``):
    T_total = (truck_length_m + follow_gap_m + car_length_m + clear_gap_m)
              / delta_v_mps + lane_change_time_s
    d_required(v_close) = v_close * T_total + clear_gap_m + d_margin_m

    Note: ``delta_v_mps`` is an ASSUMED speed advantage of the following car
    over the heavy vehicle, not a measured quantity.

    For each oncoming vehicle:
        v_close_eff = max(measured_closing_speed, ego_speed)
    If no oncoming vehicle is visible:
        v_close_assumed = ego_speed + assumed_oncoming_kmh / 3.6
        d_required = d_required(v_close_assumed)

Decision priority (safety first):
    1. Any module ``ok=False``, stale input (``age > stale_s``), invalid
       calibration, or invalid/stale ego speed -> ``UNCERTAIN``.
    2. Any hazard supported by a CONFIRMED track (``hits >= m3.min_track_hits``)
       -> ``UNSAFE``, even at low confidence.
    3. ``recent_oncoming_lost``, synthetic or low-confidence lane
       (``lane_conf < m2.lane_conf_min``), missing/unconfirmed hazard,
       unresolved relevant obstacle, ``confidence < m4.conf_min``, or
       ``d_required > perception_range_m`` -> ``UNCERTAIN``.
    4. Otherwise -> ``SAFE`` (recommendation only, never a guarantee).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Collection

from sova.config import M4Config, SovaConfig
from sova.m4_decision.confidence import ConfidenceBreakdown, compute_overall_confidence
from sova.m4_decision.reasons import ReasonCode, format_reason_summary
from sova.m4_decision.risk import RiskBreakdown, compute_risk
from sova.types import Decision, Direction, LaneRole, M3Output, VehicleState

_KMH_TO_MPS = 3.6


@dataclass(frozen=True)
class SituationAssessment:
    """Relevant actors extracted from an ``M3Output`` snapshot."""

    oncoming: tuple[VehicleState, ...]
    lead_ahead: VehicleState | None
    lead_vehicles: tuple[VehicleState, ...]
    passing_lane_vehicles: tuple[VehicleState, ...]
    relevant_vehicles: tuple[VehicleState, ...]
    has_lost_oncoming_track: bool


@dataclass(frozen=True)
class OncomingEvaluation:
    """Per-vehicle overtaking-gap and TTC evaluation."""

    track_id: int
    d_available_m: float | None
    v_close_eff_mps: float | None
    d_required_m: float | None
    ttc_s: float | None
    ttc_valid: bool
    confirmed: bool
    too_close: bool
    ttc_too_short: bool
    unresolved: bool


@dataclass(frozen=True)
class RuleResult:
    """Complete output of the pure M4 rule engine (no FSM)."""

    decision: Decision
    risk: float
    confidence: float
    t_total_s: float
    d_required_m: float | None
    d_available_m: float | None
    min_ttc_s: float | None
    lead_dist_m: float | None
    reasons: tuple[ReasonCode, ...]
    message: str
    oncoming_evals: tuple[OncomingEvaluation, ...]
    risk_breakdown: RiskBreakdown
    confidence_breakdown: ConfidenceBreakdown

    @property
    def reason_codes(self) -> tuple[str, ...]:
        """String tuple matching ``M4Output.reasons``."""
        return tuple(code.value for code in self.reasons)


def compute_t_total(m4_cfg: M4Config) -> float:
    """Compute overtaking duration ``T_total`` (seconds) in the truck's frame."""
    overtake_dist_m = (
        float(m4_cfg.truck_length_m)
        + float(m4_cfg.follow_gap_m)
        + float(m4_cfg.car_length_m)
        + float(m4_cfg.clear_gap_m)
    )
    return overtake_dist_m / float(m4_cfg.delta_v_mps) + float(m4_cfg.lane_change_time_s)


def compute_d_required(v_close_mps: float, t_total_s: float, m4_cfg: M4Config) -> float:
    """Compute required clear opposing distance ``d_required`` (metres)."""
    v_close = max(0.0, float(v_close_mps))
    return v_close * float(t_total_s) + float(m4_cfg.clear_gap_m) + float(m4_cfg.d_margin_m)


def effective_closing_speed(
    v_rel_mps: float | None,
    ego_speed_mps: float | None,
) -> float | None:
    """Return conservative closing speed ``max(measured_closing, ego_speed)``.

    Remember SOVA sign convention: ``v_rel_mps < 0`` means closing.
    """
    measured_closing: float | None = None
    if v_rel_mps is not None and math.isfinite(v_rel_mps):
        measured_closing = max(0.0, -float(v_rel_mps))

    ego_valid = (
        ego_speed_mps is not None and math.isfinite(ego_speed_mps) and ego_speed_mps >= 0.0
    )
    if measured_closing is None and not ego_valid:
        return None
    if measured_closing is None:
        return float(ego_speed_mps)  # type: ignore[arg-type]
    if not ego_valid:
        return measured_closing
    return max(measured_closing, float(ego_speed_mps))  # type: ignore[arg-type]


def assumed_closing_speed(ego_speed_mps: float, m4_cfg: M4Config) -> float:
    """Closing speed used when no oncoming vehicle is visible."""
    return float(ego_speed_mps) + float(m4_cfg.assumed_oncoming_kmh) / _KMH_TO_MPS


def _vehicle_distance(vs: VehicleState) -> float | None:
    """Select the best safe distance estimate for a vehicle (metres)."""
    d_raw = vs.dist_m if (vs.dist_m is not None and math.isfinite(vs.dist_m) and vs.dist_m >= 0.0) else None
    d_flt = (
        vs.dist_filtered_m
        if (vs.dist_filtered_m is not None and math.isfinite(vs.dist_filtered_m) and vs.dist_filtered_m >= 0.0)
        else None
    )
    if "dist_inconsistent" in vs.flags and d_raw is not None and d_flt is not None:
        return min(d_raw, d_flt)
    if d_flt is not None:
        return d_flt
    return d_raw


def _is_track_confirmed(
    vs: VehicleState,
    confirmed_track_ids: Collection[int] | None,
) -> bool:
    """Determine whether ``vs`` is backed by a confirmed track."""
    if confirmed_track_ids is not None:
        return vs.track_id in confirmed_track_ids
    # When M1 track metadata is not supplied separately, inspect M3 flags.
    if "track_tentative" in vs.flags or "dir_insufficient_obs" in vs.flags:
        return False
    return True


def _is_ego_speed_valid(m3: M3Output, cfg: SovaConfig) -> bool:
    es = m3.ego_speed
    if not es.valid or es.mps is None or not math.isfinite(es.mps) or es.mps < 0.0:
        return False
    if math.isfinite(m3.t) and math.isfinite(es.t):
        age = float(m3.t) - float(es.t)
        if age < 0.0 or age > float(cfg.m3.ego_speed.stale_s):
            return False
    return True


def _is_input_stale(m3: M3Output, cfg: SovaConfig, now_t: float | None) -> bool:
    if now_t is None:
        return False
    if not math.isfinite(now_t) or not math.isfinite(m3.t):
        return True
    age = float(now_t) - float(m3.t)
    return age < 0.0 or age > float(cfg.m4.stale_s)


def _is_on_overtaking_side(vs: VehicleState, traffic_side: str) -> bool:
    """Return True if ``vs`` is on the overtaking side (or lateral offset is unknown)."""
    if vs.lateral_m is None or not math.isfinite(vs.lateral_m):
        return True
    if traffic_side == "left":
        return float(vs.lateral_m) >= 0.0
    if traffic_side == "right":
        return float(vs.lateral_m) <= 0.0
    return True


def assess_situation(
    m3: M3Output,
    *,
    road_type: str = "two_lane",
    traffic_side: str = "left",
) -> SituationAssessment:
    """Collect oncoming-lane obstacles, ego-lane lead vehicles, and overtaking-side passing blockers."""
    oncoming_by_id: dict[int, VehicleState] = {}
    lead_candidates: list[VehicleState] = []
    passing_by_id: dict[int, VehicleState] = {}
    has_lost_oncoming_track = False

    def _consider_vehicle(vs: VehicleState) -> None:
        nonlocal has_lost_oncoming_track
        is_lost = "track_lost" in vs.flags
        if vs.lane_role == LaneRole.OPPOSITE:
            if is_lost:
                if vs.direction in (Direction.ONCOMING, Direction.UNKNOWN):
                    has_lost_oncoming_track = True
                return
            if vs.direction in (Direction.ONCOMING, Direction.STATIONARY, Direction.UNKNOWN):
                oncoming_by_id[vs.track_id] = vs
            elif vs.direction == Direction.SAME_DIR:
                # A same-direction vehicle physically inside the opposing lane (e.g.
                # another vehicle overtaking ahead) still blocks our overtaking corridor.
                passing_by_id[vs.track_id] = vs
        elif vs.lane_role == LaneRole.EGO_AHEAD and not is_lost:
            lead_candidates.append(vs)
        elif (
            road_type == "multi_lane"
            and vs.lane_role == LaneRole.ADJACENT_SAME
            and not is_lost
            and _is_on_overtaking_side(vs, traffic_side)
        ):
            passing_by_id[vs.track_id] = vs

    for vs in m3.vehicles:
        _consider_vehicle(vs)

    # Always honor scene.nearest_oncoming even if omitted from m3.vehicles.
    if m3.scene.nearest_oncoming is not None:
        no = m3.scene.nearest_oncoming
        if "track_lost" in no.flags:
            has_lost_oncoming_track = True
        else:
            oncoming_by_id.setdefault(no.track_id, no)

    # Select nearest ego-lane lead vehicle (preferring known distances).
    if m3.scene.lead_ahead is not None and "track_lost" not in m3.scene.lead_ahead.flags:
        lead_candidates.append(m3.scene.lead_ahead)

    lead_by_id: dict[int, VehicleState] = {vs.track_id: vs for vs in lead_candidates}
    lead_vehicles = tuple(lead_by_id.values())
    lead_ahead: VehicleState | None = None
    if lead_by_id:
        with_d = []
        without_d = []
        for vs in lead_by_id.values():
            d = _vehicle_distance(vs)
            if d is None:
                without_d.append(vs)
            else:
                with_d.append((d, vs))
        if with_d:
            with_d.sort(key=lambda pair: pair[0])
            lead_ahead = with_d[0][1]
        elif without_d:
            lead_ahead = without_d[0]

    # Sort oncoming vehicles nearest-first (unknown distance last).
    def _sort_key(vs: VehicleState) -> tuple[int, float, int]:
        d = _vehicle_distance(vs)
        if d is None:
            return (1, 0.0, vs.track_id)
        return (0, d, vs.track_id)

    oncoming = tuple(sorted(oncoming_by_id.values(), key=_sort_key))
    passing_lane_vehicles = tuple(sorted(passing_by_id.values(), key=_sort_key))

    relevant_map: dict[int, VehicleState] = {vs.track_id: vs for vs in oncoming}
    for vs in lead_vehicles:
        relevant_map[vs.track_id] = vs
    for vs in passing_lane_vehicles:
        relevant_map[vs.track_id] = vs

    return SituationAssessment(
        oncoming=oncoming,
        lead_ahead=lead_ahead,
        lead_vehicles=lead_vehicles,
        passing_lane_vehicles=passing_lane_vehicles,
        relevant_vehicles=tuple(relevant_map.values()),
        has_lost_oncoming_track=has_lost_oncoming_track,
    )


def _dedupe_reasons(codes: list[ReasonCode]) -> tuple[ReasonCode, ...]:
    return tuple(dict.fromkeys(codes))


def evaluate_rules(
    m3: M3Output,
    cfg: SovaConfig,
    *,
    now_t: float | None = None,
    lane_conf: float | None = None,
    lane_synthetic: bool = False,
    m1_ok: bool = True,
    m2_ok: bool = True,
    confirmed_track_ids: Collection[int] | None = None,
) -> RuleResult:
    """Evaluate all M4 overtaking rules purely on one ``M3Output`` snapshot.

    Note on optional context arguments:
    - ``lane_conf`` / ``lane_synthetic`` / ``m1_ok`` / ``m2_ok`` carry M1/M2
      status without expanding contract v1 ``M3Output``. Missing ``lane_conf``
      (``None``) fails safe to ``LANE_UNRELIABLE`` -> ``UNCERTAIN`` (never
      outputs ``SAFE`` on missing evidence).
    - ``now_t`` enables external staleness checking (``now_t - m3.t > stale_s``).
    - ``confirmed_track_ids`` explicitly identifies confirmed M1 tracks
      (``hits >= m3.min_track_hits``); when omitted, M3 flags are inspected.
    """
    m4_cfg = cfg.m4
    t_total = compute_t_total(m4_cfg)
    situation = assess_situation(m3, road_type=cfg.road_type, traffic_side=cfg.traffic_side)

    ego_ok = _is_ego_speed_valid(m3, cfg)
    ego_mps = float(m3.ego_speed.mps) if ego_ok and m3.ego_speed.mps is not None else None
    stale = _is_input_stale(m3, cfg, now_t)
    modules_ok = bool(m1_ok and m2_ok and m3.ok)
    calib_ok = bool(m3.calib_ok)

    # Collect active UNKNOWN-lane vehicles whose distance could not be resolved
    # (e.g. above a miscalibrated horizon). Never return CLEAR/SAFE when a
    # detected vehicle cannot be localized safely (fixes video1_f656 truck bug).
    has_unresolved_unknown_vehicle = False
    for vs in m3.vehicles:
        if (
            vs.lane_role == LaneRole.UNKNOWN
            and "track_lost" not in vs.flags
            and _vehicle_distance(vs) is None
        ):
            has_unresolved_unknown_vehicle = True
            break

    # Evaluate every oncoming-lane obstacle.
    oncoming_evals: list[OncomingEvaluation] = []
    confirmed_hazards: list[ReasonCode] = []
    unconfirmed_hazards: list[ReasonCode] = []
    unresolved_obstacle = has_unresolved_unknown_vehicle
    min_ttc_s: float | None = None

    critical_d_req: float | None = None
    critical_d_avail: float | None = None
    critical_ratio = -1.0

    ttc_limit_s = float(m4_cfg.k_ttc_safety) * t_total

    for vs in situation.oncoming:
        d_avail = _vehicle_distance(vs)
        v_close = effective_closing_speed(vs.v_rel_mps, ego_mps)
        d_req = compute_d_required(v_close, t_total, m4_cfg) if v_close is not None else None
        confirmed = _is_track_confirmed(vs, confirmed_track_ids)

        ttc_valid = bool(
            vs.ttc_valid and vs.ttc_s is not None and math.isfinite(vs.ttc_s) and vs.ttc_s >= 0.0
        )
        ttc_val = float(vs.ttc_s) if ttc_valid and vs.ttc_s is not None else None
        if ttc_val is not None:
            min_ttc_s = ttc_val if min_ttc_s is None else min(min_ttc_s, ttc_val)

        too_close = d_avail is not None and d_req is not None and d_avail < d_req
        ttc_too_short = ttc_val is not None and ttc_val < ttc_limit_s
        unresolved = (
            d_avail is None
            or d_req is None
            or vs.direction == Direction.UNKNOWN
        )

        if too_close:
            (confirmed_hazards if confirmed else unconfirmed_hazards).append(
                ReasonCode.ONCOMING_TOO_CLOSE
            )
        if ttc_too_short:
            (confirmed_hazards if confirmed else unconfirmed_hazards).append(
                ReasonCode.TTC_TOO_SHORT
            )
        if unresolved:
            unresolved_obstacle = True

        oncoming_evals.append(
            OncomingEvaluation(
                track_id=vs.track_id,
                d_available_m=d_avail,
                v_close_eff_mps=v_close,
                d_required_m=d_req,
                ttc_s=ttc_val,
                ttc_valid=ttc_valid,
                confirmed=confirmed,
                too_close=too_close,
                ttc_too_short=ttc_too_short,
                unresolved=unresolved,
            )
        )

        if d_req is not None and d_avail is not None:
            ratio = math.inf if d_avail <= 0.0 else (d_req / d_avail)
            if ratio > critical_ratio:
                critical_ratio = ratio
                critical_d_req = d_req
                critical_d_avail = d_avail
        elif critical_ratio < 0.0 and d_avail is not None:
            critical_d_avail = d_avail
            critical_d_req = d_req

    # When no oncoming vehicle is visible, evaluate against assumed closing speed
    # and the configured perception range.
    if not situation.oncoming:
        critical_d_avail = float(m4_cfg.perception_range_m)
        if ego_mps is not None:
            v_assumed = assumed_closing_speed(ego_mps, m4_cfg)
            critical_d_req = compute_d_required(v_assumed, t_total, m4_cfg)
        else:
            critical_d_req = None

    # Lead vehicles ahead in ego lane (speed-aware dynamic return-gap rule):
    # if the lead vehicle is slower (v_rel < 0), it closes during T_total,
    # so require min_return_gap_m + (-v_rel) * T_total now.
    lead_dist_m: float | None = None
    risk_lead_req_m = float(m4_cfg.min_return_gap_m)
    risk_lead_dist_m: float | None = None
    max_lead_ratio = -1.0
    for lead_vs in situation.lead_vehicles:
        ld = _vehicle_distance(lead_vs)
        lead_confirmed = _is_track_confirmed(lead_vs, confirmed_track_ids)
        if ld is None:
            unresolved_obstacle = True
            continue
        lead_dist_m = ld if lead_dist_m is None else min(lead_dist_m, ld)
        lead_close_mps = (
            max(0.0, -float(lead_vs.v_rel_mps))
            if (lead_vs.v_rel_mps is not None and math.isfinite(lead_vs.v_rel_mps))
            else 0.0
        )
        d_lead_req = float(m4_cfg.min_return_gap_m) + lead_close_mps * t_total
        l_ratio = math.inf if ld <= 0.0 else (d_lead_req / ld)
        if l_ratio > max_lead_ratio:
            max_lead_ratio = l_ratio
            risk_lead_req_m = d_lead_req
            risk_lead_dist_m = ld
        if ld < d_lead_req:
            (confirmed_hazards if lead_confirmed else unconfirmed_hazards).append(
                ReasonCode.LEAD_TOO_CLOSE
            )

    # Passing-lane check (overtaking-side ADJACENT_SAME on multi_lane roads,
    # and OPPOSITE+SAME_DIR vehicles occupying the opposing lane on two_lane roads).
    overtake_corridor_m = (
        float(m4_cfg.truck_length_m)
        + float(m4_cfg.follow_gap_m)
        + float(m4_cfg.car_length_m)
        + float(m4_cfg.clear_gap_m)
    )
    for pass_vs in situation.passing_lane_vehicles:
        pd = _vehicle_distance(pass_vs)
        pass_confirmed = _is_track_confirmed(pass_vs, confirmed_track_ids)
        if pd is None:
            unresolved_obstacle = True
            continue
        pass_close_mps = (
            max(0.0, -float(pass_vs.v_rel_mps))
            if (pass_vs.v_rel_mps is not None and math.isfinite(pass_vs.v_rel_mps))
            else 0.0
        )
        # For a SAME_DIR vehicle in OPPOSITE lane that is already moving away faster
        # than ego and cleared the overtaking corridor, skip the extra d_margin_m.
        is_opp_receding = (
            pass_vs.lane_role == LaneRole.OPPOSITE
            and pass_vs.direction == Direction.SAME_DIR
            and pass_vs.v_rel_mps is not None
            and math.isfinite(pass_vs.v_rel_mps)
            and float(pass_vs.v_rel_mps) > 0.0
        )
        d_pass_req = (
            overtake_corridor_m
            if is_opp_receding
            else (overtake_corridor_m + pass_close_mps * t_total + float(m4_cfg.d_margin_m))
        )
        pass_ttc_valid = bool(
            pass_vs.ttc_valid
            and pass_vs.ttc_s is not None
            and math.isfinite(pass_vs.ttc_s)
            and pass_vs.ttc_s >= 0.0
        )
        pass_ttc_val = float(pass_vs.ttc_s) if (pass_ttc_valid and pass_vs.ttc_s is not None) else None
        if pass_ttc_val is not None:
            min_ttc_s = pass_ttc_val if min_ttc_s is None else min(min_ttc_s, pass_ttc_val)
        if pd < d_pass_req or (pass_ttc_val is not None and pass_ttc_val < ttc_limit_s):
            (confirmed_hazards if pass_confirmed else unconfirmed_hazards).append(
                ReasonCode.PASSING_LANE_BLOCKED
            )
        ratio = math.inf if pd <= 0.0 else (d_pass_req / pd)
        if ratio > critical_ratio:
            critical_ratio = ratio
            critical_d_req = d_pass_req
            critical_d_avail = pd

    # Confidence and continuous risk score (for display / logging).
    conf_bd = compute_overall_confidence(
        m3,
        cfg,
        relevant_vehicles=situation.relevant_vehicles,
        lane_conf=lane_conf,
        lane_synthetic=lane_synthetic,
        m1_ok=m1_ok,
        m2_ok=m2_ok,
        now_t=now_t,
    )
    risk_bd = compute_risk(
        t_total_s=t_total,
        d_required_m=critical_d_req,
        d_available_m=critical_d_avail,
        min_ttc_s=min_ttc_s,
        min_return_gap_m=risk_lead_req_m,
        lead_dist_m=risk_lead_dist_m,
    )

    # ------------------------------------------------------------------
    # Safety-first raw decision order (Day 11 task 4)
    # ------------------------------------------------------------------
    tier1_reasons: list[ReasonCode] = []
    if not modules_ok:
        tier1_reasons.append(ReasonCode.MODULE_FAILED)
    if stale:
        tier1_reasons.append(ReasonCode.STALE_INPUT)
    if not calib_ok:
        tier1_reasons.append(ReasonCode.CALIB_INVALID)
    if not ego_ok:
        tier1_reasons.append(ReasonCode.EGO_SPEED_INVALID)

    if tier1_reasons:
        reasons = _dedupe_reasons([*tier1_reasons, *confirmed_hazards])
        return RuleResult(
            decision=Decision.UNCERTAIN,
            risk=risk_bd.risk,
            confidence=conf_bd.overall,
            t_total_s=t_total,
            d_required_m=critical_d_req,
            d_available_m=critical_d_avail,
            min_ttc_s=min_ttc_s,
            lead_dist_m=lead_dist_m,
            reasons=reasons,
            message=format_reason_summary(reasons),
            oncoming_evals=tuple(oncoming_evals),
            risk_breakdown=risk_bd,
            confidence_breakdown=conf_bd,
        )

    # Tier 2: confirmed hazard -> UNSAFE even at low confidence.
    if confirmed_hazards:
        reasons = _dedupe_reasons(confirmed_hazards)
        return RuleResult(
            decision=Decision.UNSAFE,
            risk=risk_bd.risk,
            confidence=conf_bd.overall,
            t_total_s=t_total,
            d_required_m=critical_d_req,
            d_available_m=critical_d_avail,
            min_ttc_s=min_ttc_s,
            lead_dist_m=lead_dist_m,
            reasons=reasons,
            message=format_reason_summary(reasons),
            oncoming_evals=tuple(oncoming_evals),
            risk_breakdown=risk_bd,
            confidence_breakdown=conf_bd,
        )

    # Tier 3: uncertainty checks -> UNCERTAIN.
    tier3_reasons: list[ReasonCode] = []
    if m3.scene.recent_oncoming_lost or situation.has_lost_oncoming_track:
        tier3_reasons.append(ReasonCode.OPPOSITE_LOST_RECENTLY)
    if (
        lane_synthetic
        or lane_conf is None
        or not math.isfinite(lane_conf)
        or float(lane_conf) < float(cfg.m2.lane_conf_min)
    ):
        tier3_reasons.append(ReasonCode.LANE_UNRELIABLE)
    if unconfirmed_hazards:
        tier3_reasons.append(ReasonCode.UNCONFIRMED_HAZARD)
        tier3_reasons.extend(unconfirmed_hazards)
    if unresolved_obstacle:
        tier3_reasons.append(ReasonCode.UNRESOLVED_OBSTACLE)
    if conf_bd.overall < float(m4_cfg.conf_min):
        tier3_reasons.append(ReasonCode.LOW_CONFIDENCE)
    if (
        critical_d_req is None
        or not math.isfinite(critical_d_req)
        or critical_d_req > float(m4_cfg.perception_range_m)
    ):
        tier3_reasons.append(ReasonCode.RANGE_INSUFFICIENT)

    if tier3_reasons:
        reasons = _dedupe_reasons(tier3_reasons)
        return RuleResult(
            decision=Decision.UNCERTAIN,
            risk=risk_bd.risk,
            confidence=conf_bd.overall,
            t_total_s=t_total,
            d_required_m=critical_d_req,
            d_available_m=critical_d_avail,
            min_ttc_s=min_ttc_s,
            lead_dist_m=lead_dist_m,
            reasons=reasons,
            message=format_reason_summary(reasons),
            oncoming_evals=tuple(oncoming_evals),
            risk_breakdown=risk_bd,
            confidence_breakdown=conf_bd,
        )

    # Tier 4: clear recommendation.
    reasons = (ReasonCode.CLEAR,)
    return RuleResult(
        decision=Decision.SAFE,
        risk=risk_bd.risk,
        confidence=conf_bd.overall,
        t_total_s=t_total,
        d_required_m=critical_d_req,
        d_available_m=critical_d_avail,
        min_ttc_s=min_ttc_s,
        lead_dist_m=lead_dist_m,
        reasons=reasons,
        message=format_reason_summary(reasons),
        oncoming_evals=tuple(oncoming_evals),
        risk_breakdown=risk_bd,
        confidence_breakdown=conf_bd,
    )
