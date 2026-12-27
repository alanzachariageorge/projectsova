"""Unit, scenario-table, and randomized safety tests for Day 11 M4 rules."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from sova.config import load_config
from sova.m4_decision import (
    ReasonCode,
    assumed_closing_speed,
    compute_d_required,
    compute_overall_confidence,
    compute_risk,
    compute_t_total,
    effective_closing_speed,
    evaluate_rules,
)
from sova.types import (
    Decision,
    Direction,
    EgoSpeed,
    LaneRole,
    M3Output,
    SceneSummary,
    VehicleState,
)

_CASES_PATH = Path(__file__).parent / "scenarios" / "m4_cases.yaml"


def _load_cases() -> tuple[list[str], list[dict[str, Any]]]:
    data = yaml.safe_load(_CASES_PATH.read_text(encoding="utf-8"))
    return list(data.get("base_overrides", [])), list(data["cases"])


_BASE_OVERRIDES, _YAML_CASES = _load_cases()


def _make_vehicle(spec: dict[str, Any]) -> VehicleState:
    dist_m = spec.get("dist_m")
    dist_filtered = spec.get("dist_filtered_m", dist_m)
    return VehicleState(
        track_id=int(spec.get("track_id", 1)),
        cls_name=str(spec.get("cls_name", "car")),
        lane_role=LaneRole(spec.get("lane_role", "OPPOSITE")),
        lateral_m=spec.get("lateral_m", 3.0),
        dist_m=None if dist_m is None else float(dist_m),
        dist_sigma_m=None if dist_m is None else float(spec.get("dist_sigma_m", 1.0)),
        dist_filtered_m=None if dist_filtered is None else float(dist_filtered),
        v_rel_mps=None if spec.get("v_rel_mps") is None else float(spec["v_rel_mps"]),
        ttc_s=None if spec.get("ttc_s") is None else float(spec["ttc_s"]),
        ttc_valid=bool(spec.get("ttc_valid", False)),
        direction=Direction(spec.get("direction", "ONCOMING")),
        est_conf=float(spec.get("est_conf", 0.85)),
        flags=tuple(str(f) for f in spec.get("flags", ())),
    )


def _make_m3_from_case(case: dict[str, Any]) -> M3Output:
    t = float(case.get("t", 10.0))
    ego_mps = case.get("ego_mps", 5.0)
    ego_valid = bool(case.get("ego_valid", ego_mps is not None))
    ego_t = float(case.get("ego_t", t))
    vehicles = [_make_vehicle(v) for v in case.get("vehicles", [])]

    oncoming = [
        v
        for v in vehicles
        if v.lane_role == LaneRole.OPPOSITE and v.direction == Direction.ONCOMING
    ]
    oncoming_with_d = [v for v in oncoming if v.dist_filtered_m is not None or v.dist_m is not None]
    oncoming_with_d.sort(
        key=lambda v: v.dist_filtered_m if v.dist_filtered_m is not None else v.dist_m  # type: ignore[arg-type,return-value]
    )
    leads = [v for v in vehicles if v.lane_role == LaneRole.EGO_AHEAD]
    leads_with_d = [v for v in leads if v.dist_filtered_m is not None or v.dist_m is not None]
    leads_with_d.sort(
        key=lambda v: v.dist_filtered_m if v.dist_filtered_m is not None else v.dist_m  # type: ignore[arg-type,return-value]
    )

    scene = SceneSummary(
        nearest_oncoming=oncoming_with_d[0] if oncoming_with_d else None,
        lead_ahead=leads_with_d[0] if leads_with_d else None,
        recent_oncoming_lost=bool(case.get("recent_oncoming_lost", False)),
        n_oncoming=len(oncoming),
    )
    return M3Output(
        frame_id=int(case.get("frame_id", 10)),
        t=t,
        vehicles=vehicles,
        scene=scene,
        ego_speed=EgoSpeed(
            mps=None if ego_mps is None else float(ego_mps),
            t=ego_t,
            source=str(case.get("ego_source", "manual" if ego_valid else "none")),
            valid=ego_valid,
        ),
        calib_ok=bool(case.get("calib_ok", True)),
        image_quality=float(case.get("image_quality", 1.0)),
        latency_ms=1.0,
        ok=bool(case.get("m3_ok", True)),
    )


# ---------------------------------------------------------------------------
# Math unit tests
# ---------------------------------------------------------------------------


def test_gap_math_matches_formula() -> None:
    cfg = load_config()
    # (12 + 8 + 4.5 + 8) / 8 + 2 = 6.0625 s
    t_total = compute_t_total(cfg.m4)
    assert math.isclose(t_total, 6.0625, rel_tol=1e-9)

    # At v_close = 20 m/s: 20 * 6.0625 + 8 + 20 = 149.25 m
    d_req = compute_d_required(20.0, t_total, cfg.m4)
    assert math.isclose(d_req, 149.25, rel_tol=1e-9)

    # Assumed closing speed at 30 km/h (8.3333 m/s) + 60 km/h (16.6667 m/s) = 25 m/s
    v_assumed = assumed_closing_speed(30.0 / 3.6, cfg.m4)
    assert math.isclose(v_assumed, 25.0, rel_tol=1e-9)
    assert math.isclose(compute_d_required(v_assumed, t_total, cfg.m4), 179.5625, rel_tol=1e-9)


def test_effective_closing_speed_sign_and_floor() -> None:
    # Negative v_rel means closing -> measured closing is 20 m/s (> ego 10 m/s).
    assert math.isclose(effective_closing_speed(-20.0, 10.0) or 0.0, 20.0)
    # Measured closing smaller than ego speed -> conservative ego speed floor.
    assert math.isclose(effective_closing_speed(-3.0, 12.0) or 0.0, 12.0)
    # Positive v_rel (receding reading error on oncoming) -> floor at ego speed.
    assert math.isclose(effective_closing_speed(4.0, 10.0) or 0.0, 10.0)
    # Missing v_rel -> ego speed.
    assert math.isclose(effective_closing_speed(None, 8.0) or 0.0, 8.0)
    # Both missing -> None.
    assert effective_closing_speed(None, None) is None


# ---------------------------------------------------------------------------
# Risk and confidence tests
# ---------------------------------------------------------------------------


def test_risk_formula_bounds_and_monotonicity() -> None:
    # Ratio = 1.0 maps to exactly 0.5
    bd_eq = compute_risk(
        t_total_s=6.0,
        d_required_m=100.0,
        d_available_m=100.0,
        min_ttc_s=None,
        min_return_gap_m=25.0,
        lead_dist_m=None,
    )
    assert math.isclose(bd_eq.risk, 0.5, rel_tol=1e-9)

    # Closer oncoming increases risk monotonically
    bd_far = compute_risk(
        t_total_s=6.0,
        d_required_m=100.0,
        d_available_m=200.0,
        min_ttc_s=12.0,
        min_return_gap_m=25.0,
        lead_dist_m=50.0,
    )
    bd_near = compute_risk(
        t_total_s=6.0,
        d_required_m=100.0,
        d_available_m=50.0,
        min_ttc_s=3.0,
        min_return_gap_m=25.0,
        lead_dist_m=50.0,
    )
    assert 0.0 <= bd_far.risk < bd_near.risk <= 1.0

    # Zero distance -> risk = 1.0 without crashing
    bd_zero = compute_risk(
        t_total_s=6.0,
        d_required_m=100.0,
        d_available_m=0.0,
        min_ttc_s=0.0,
        min_return_gap_m=25.0,
        lead_dist_m=0.0,
    )
    assert bd_zero.risk == 1.0


def test_confidence_weakest_link_and_monotonicity() -> None:
    cfg = load_config()
    v_good = _make_vehicle({"est_conf": 0.90})
    v_weak = _make_vehicle({"est_conf": 0.40})
    m3_good = _make_m3_from_case({"ego_mps": 5.0, "image_quality": 0.95})
    m3_dim = _make_m3_from_case({"ego_mps": 5.0, "image_quality": 0.50})

    c_hi = compute_overall_confidence(
        m3_good,
        cfg,
        relevant_vehicles=[v_good],
        lane_conf=0.85,
        lane_synthetic=False,
        m1_ok=True,
        m2_ok=True,
        now_t=10.1,
    )
    assert math.isclose(c_hi.overall, 0.85, rel_tol=1e-9)

    c_weak_veh = compute_overall_confidence(
        m3_good,
        cfg,
        relevant_vehicles=[v_good, v_weak],
        lane_conf=0.85,
        lane_synthetic=False,
        m1_ok=True,
        m2_ok=True,
        now_t=10.1,
    )
    assert math.isclose(c_weak_veh.overall, 0.40, rel_tol=1e-9)
    assert c_weak_veh.overall <= c_hi.overall

    c_dim = compute_overall_confidence(
        m3_dim,
        cfg,
        relevant_vehicles=[v_good],
        lane_conf=0.85,
        lane_synthetic=False,
        m1_ok=True,
        m2_ok=True,
        now_t=10.1,
    )
    assert math.isclose(c_dim.overall, 0.50, rel_tol=1e-9)

    c_synth = compute_overall_confidence(
        m3_good,
        cfg,
        relevant_vehicles=[v_good],
        lane_conf=0.85,
        lane_synthetic=True,
        m1_ok=True,
        m2_ok=True,
        now_t=10.1,
    )
    assert c_synth.overall == 0.0


# ---------------------------------------------------------------------------
# Table-driven YAML scenario cases (36 cases)
# ---------------------------------------------------------------------------


def test_yaml_has_at_least_30_cases() -> None:
    assert len(_YAML_CASES) >= 30


@pytest.mark.parametrize("case", _YAML_CASES, ids=[c["name"] for c in _YAML_CASES])
def test_m4_table_driven_case(case: dict[str, Any]) -> None:
    overrides = [*_BASE_OVERRIDES, *case.get("overrides", [])]
    cfg = load_config(overrides=overrides)
    m3 = _make_m3_from_case(case)

    confirmed_ids = case.get("confirmed_track_ids")
    result = evaluate_rules(
        m3,
        cfg,
        now_t=case.get("now_t", m3.t),
        lane_conf=case.get("lane_conf", 0.85),
        lane_synthetic=bool(case.get("lane_synthetic", False)),
        m1_ok=bool(case.get("m1_ok", True)),
        m2_ok=bool(case.get("m2_ok", True)),
        confirmed_track_ids=None if confirmed_ids is None else set(confirmed_ids),
    )

    expected = Decision(case["expected"])
    assert result.decision == expected, (
        f"case={case['name']}: got {result.decision} reasons={result.reason_codes} "
        f"d_req={result.d_required_m} d_avail={result.d_available_m} conf={result.confidence}"
    )
    assert 0.0 <= result.risk <= 1.0
    assert 0.0 <= result.confidence <= 1.0
    assert result.message

    expected_reasons = case.get("expected_reasons_include", [])
    actual_values = set(result.reason_codes)
    for code in expected_reasons:
        assert code in actual_values, (
            f"case={case['name']}: expected reason {code!r} not in {sorted(actual_values)}"
        )

    if case.get("recent_oncoming_lost", False):
        assert result.decision != Decision.SAFE


# ---------------------------------------------------------------------------
# Randomized safety property test (10,000 samples, seeded)
# ---------------------------------------------------------------------------


def test_randomized_safety_never_outputs_safe_on_invalid_or_hazard() -> None:
    rng = np.random.default_rng(42)
    cfg = load_config(overrides=["m4.perception_range_m=220.0"])
    t_total = compute_t_total(cfg.m4)
    ttc_limit = cfg.m4.k_ttc_safety * t_total

    roles = [
        LaneRole.OPPOSITE,
        LaneRole.EGO_AHEAD,
        LaneRole.ADJACENT_SAME,
        LaneRole.OFF_ROAD,
        LaneRole.UNKNOWN,
    ]
    directions = [
        Direction.ONCOMING,
        Direction.SAME_DIR,
        Direction.STATIONARY,
        Direction.UNKNOWN,
    ]

    safe_count = 0
    for i in range(10_000):
        t = float(rng.uniform(5.0, 100.0))
        age = float(rng.choice([0.0, 0.05, 0.25, 0.5, 2.0]))
        now_t = t + age

        m1_ok = bool(rng.random() > 0.1)
        m2_ok = bool(rng.random() > 0.1)
        m3_ok = bool(rng.random() > 0.1)
        calib_ok = bool(rng.random() > 0.1)
        ego_valid = bool(rng.random() > 0.15)
        ego_mps = None if (not ego_valid and rng.random() > 0.5) else float(rng.uniform(0.0, 20.0))
        ego_age = float(rng.choice([0.0, 0.5, 3.0]))
        lane_synthetic = bool(rng.random() < 0.15)
        lane_conf = None if rng.random() < 0.1 else float(rng.uniform(0.0, 1.0))
        image_quality = float(rng.uniform(0.0, 1.0))
        recent_lost = bool(rng.random() < 0.15)

        n_veh = int(rng.integers(0, 4))
        vehicles: list[VehicleState] = []
        confirmed_ids: set[int] = set()
        for vid in range(1, n_veh + 1):
            role = roles[int(rng.integers(0, len(roles)))]
            direction = directions[int(rng.integers(0, len(directions)))]
            dist_m = None if rng.random() < 0.1 else float(rng.uniform(5.0, 300.0))
            v_rel = None if rng.random() < 0.15 else float(rng.uniform(-35.0, 10.0))
            ttc_valid = bool(
                dist_m is not None and v_rel is not None and v_rel < -cfg.m3.eps_v_closing_mps
            )
            ttc_s = (-dist_m / v_rel) if (ttc_valid and dist_m is not None and v_rel is not None) else None
            flags: list[str] = []
            if rng.random() < 0.08:
                flags.append("track_lost")
            if rng.random() < 0.12:
                flags.append("dist_inconsistent")
            if rng.random() < 0.8:
                confirmed_ids.add(vid)
            vehicles.append(
                VehicleState(
                    track_id=vid,
                    cls_name="car",
                    lane_role=role,
                    lateral_m=float(rng.uniform(-6.0, 6.0)),
                    dist_m=dist_m,
                    dist_sigma_m=None if dist_m is None else float(rng.uniform(0.2, 10.0)),
                    dist_filtered_m=dist_m,
                    v_rel_mps=v_rel,
                    ttc_s=ttc_s,
                    ttc_valid=ttc_valid,
                    direction=direction,
                    est_conf=float(rng.uniform(0.0, 1.0)),
                    flags=tuple(flags),
                )
            )

        oncoming = [
            v
            for v in vehicles
            if v.lane_role == LaneRole.OPPOSITE
            and v.direction == Direction.ONCOMING
            and "track_lost" not in v.flags
        ]
        leads = [
            v
            for v in vehicles
            if v.lane_role == LaneRole.EGO_AHEAD and "track_lost" not in v.flags
        ]
        m3 = M3Output(
            frame_id=i,
            t=t,
            vehicles=vehicles,
            scene=SceneSummary(
                nearest_oncoming=oncoming[0] if oncoming else None,
                lead_ahead=leads[0] if leads else None,
                recent_oncoming_lost=recent_lost,
                n_oncoming=len(oncoming),
            ),
            ego_speed=EgoSpeed(
                mps=ego_mps,
                t=t - ego_age,
                source="manual" if ego_valid else "none",
                valid=ego_valid,
            ),
            calib_ok=calib_ok,
            image_quality=image_quality,
            latency_ms=1.0,
            ok=m3_ok,
        )

        res = evaluate_rules(
            m3,
            cfg,
            now_t=now_t,
            lane_conf=lane_conf,
            lane_synthetic=lane_synthetic,
            m1_ok=m1_ok,
            m2_ok=m2_ok,
            confirmed_track_ids=confirmed_ids,
        )
        assert 0.0 <= res.risk <= 1.0
        assert 0.0 <= res.confidence <= 1.0

        if res.decision == Decision.SAFE:
            safe_count += 1
            # Every validity check must be strictly true.
            assert m1_ok and m2_ok and m3_ok
            assert calib_ok
            assert ego_valid and ego_mps is not None and ego_age <= cfg.m3.ego_speed.stale_s
            assert age <= cfg.m4.stale_s
            assert not recent_lost
            assert not lane_synthetic
            assert lane_conf is not None and lane_conf >= cfg.m2.lane_conf_min
            assert image_quality >= cfg.m4.conf_min
            assert res.confidence >= cfg.m4.conf_min
            assert res.d_required_m is not None and res.d_required_m <= cfg.m4.perception_range_m
            assert res.reasons == (ReasonCode.CLEAR,)

            # No active hazard may be present anywhere.
            for v in vehicles:
                if v.lane_role == LaneRole.OPPOSITE:
                    if "track_lost" in v.flags:
                        assert v.direction not in (Direction.ONCOMING, Direction.UNKNOWN)
                    elif v.direction in (Direction.ONCOMING, Direction.STATIONARY, Direction.UNKNOWN):
                        assert v.direction != Direction.UNKNOWN
                        assert v.dist_m is not None
                        v_eff = effective_closing_speed(v.v_rel_mps, ego_mps)
                        assert v_eff is not None
                        d_req = compute_d_required(v_eff, t_total, cfg.m4)
                        assert v.dist_m >= d_req
                        if v.ttc_valid and v.ttc_s is not None:
                            assert v.ttc_s >= ttc_limit
                elif v.lane_role == LaneRole.EGO_AHEAD and "track_lost" not in v.flags:
                    assert v.dist_m is not None
                    lead_close = max(0.0, -v.v_rel_mps) if v.v_rel_mps is not None else 0.0
                    assert v.dist_m >= cfg.m4.min_return_gap_m + lead_close * t_total
                elif v.lane_role == LaneRole.UNKNOWN and "track_lost" not in v.flags:
                    assert v.dist_m is not None

    # Ensure the generator actually reached SAFE cases so the invariants are non-vacuous.
    assert safe_count > 0


def test_unknown_lane_above_horizon_blocks_false_green() -> None:
    """Regression for video1 f=656: giant truck above horizon must never return SAFE."""
    cfg = load_config(overrides=["m4.perception_range_m=250.0"])
    m3 = _make_m3_from_case(
        {
            "ego_mps": 5.0,
            "vehicles": [
                {
                    "track_id": 2,
                    "lane_role": "UNKNOWN",
                    "direction": "UNKNOWN",
                    "dist_m": None,
                    "v_rel_mps": None,
                    "ttc_s": None,
                    "ttc_valid": False,
                    "est_conf": 0.0,
                    "flags": ["above_horizon"],
                }
            ],
        }
    )
    res = evaluate_rules(m3, cfg, lane_conf=0.80)
    assert res.decision == Decision.UNCERTAIN
    assert ReasonCode.UNRESOLVED_OBSTACLE.value in res.reason_codes


def test_dynamic_return_gap_checks_slower_lead_vehicle() -> None:
    cfg = load_config(overrides=["m4.perception_range_m=250.0"])
    # Same distance (30 m): steady lead is SAFE, slower lead (v_rel=-2.0 m/s) requires
    # 25.0 + 2.0 * 6.0625 = 37.125 m > 30.0 m -> UNSAFE (LEAD_TOO_CLOSE).
    m3_steady = _make_m3_from_case(
        {
            "ego_mps": 5.0,
            "vehicles": [
                {
                    "track_id": 10,
                    "lane_role": "EGO_AHEAD",
                    "direction": "SAME_DIR",
                    "dist_m": 30.0,
                    "v_rel_mps": 0.0,
                    "ttc_s": None,
                    "ttc_valid": False,
                    "est_conf": 0.90,
                }
            ],
        }
    )
    res_steady = evaluate_rules(m3_steady, cfg, lane_conf=0.90)
    assert res_steady.decision == Decision.SAFE

    m3_slower = _make_m3_from_case(
        {
            "ego_mps": 5.0,
            "vehicles": [
                {
                    "track_id": 10,
                    "lane_role": "EGO_AHEAD",
                    "direction": "SAME_DIR",
                    "dist_m": 30.0,
                    "v_rel_mps": -2.0,
                    "ttc_s": 15.0,
                    "ttc_valid": True,
                    "est_conf": 0.90,
                }
            ],
        }
    )
    res_slower = evaluate_rules(m3_slower, cfg, lane_conf=0.90)
    assert res_slower.decision == Decision.UNSAFE
    assert ReasonCode.LEAD_TOO_CLOSE.value in res_slower.reason_codes


def test_multi_lane_passing_lane_rules() -> None:
    cfg = load_config(overrides=["road_type=multi_lane", "m4.perception_range_m=250.0"])
    # Corridor = 12 + 8 + 4.5 + 8 = 32.5 m; + d_margin (20 m) = 52.5 m.
    m3_blocked = _make_m3_from_case(
        {
            "ego_mps": 5.0,
            "vehicles": [
                {
                    "track_id": 21,
                    "lane_role": "ADJACENT_SAME",
                    "direction": "SAME_DIR",
                    "dist_m": 40.0,
                    "v_rel_mps": 0.0,
                    "ttc_s": None,
                    "ttc_valid": False,
                    "est_conf": 0.85,
                }
            ],
        }
    )
    res_blocked = evaluate_rules(m3_blocked, cfg, lane_conf=0.85)
    assert res_blocked.decision == Decision.UNSAFE
    assert ReasonCode.PASSING_LANE_BLOCKED.value in res_blocked.reason_codes

    m3_unresolved = _make_m3_from_case(
        {
            "ego_mps": 5.0,
            "vehicles": [
                {
                    "track_id": 22,
                    "lane_role": "ADJACENT_SAME",
                    "direction": "SAME_DIR",
                    "dist_m": None,
                    "v_rel_mps": None,
                    "ttc_s": None,
                    "ttc_valid": False,
                    "est_conf": 0.0,
                }
            ],
        }
    )
    res_unres = evaluate_rules(m3_unresolved, cfg, lane_conf=0.85)
    assert res_unres.decision == Decision.UNCERTAIN
    assert ReasonCode.UNRESOLVED_OBSTACLE.value in res_unres.reason_codes

    m3_clear = _make_m3_from_case(
        {
            "ego_mps": 5.0,
            "vehicles": [
                {
                    "track_id": 23,
                    "lane_role": "ADJACENT_SAME",
                    "direction": "SAME_DIR",
                    "dist_m": 80.0,
                    "v_rel_mps": 2.0,
                    "ttc_s": None,
                    "ttc_valid": False,
                    "est_conf": 0.85,
                }
            ],
        }
    )
    res_clear = evaluate_rules(m3_clear, cfg, lane_conf=0.85)
    assert res_clear.decision == Decision.SAFE
    assert res_clear.reasons == (ReasonCode.CLEAR,)


def test_multi_lane_ignores_non_overtaking_side_and_checks_two_lane_opp_same_dir() -> None:
    cfg_ml = load_config(overrides=["road_type=multi_lane", "m4.perception_range_m=250.0"])
    # Left lane (lateral_m = -3.0) on traffic_side=left does NOT block right-side overtake.
    m3_left = _make_m3_from_case(
        {
            "ego_mps": 5.0,
            "vehicles": [
                {
                    "track_id": 30,
                    "lane_role": "ADJACENT_SAME",
                    "direction": "SAME_DIR",
                    "lateral_m": -3.0,
                    "dist_m": 15.0,
                    "v_rel_mps": -1.0,
                    "ttc_s": 15.0,
                    "ttc_valid": True,
                    "est_conf": 0.85,
                }
            ],
        }
    )
    res_left = evaluate_rules(m3_left, cfg_ml, lane_conf=0.85)
    assert res_left.decision == Decision.SAFE

    # Two-lane road: SAME_DIR vehicle occupying OPPOSITE lane inside corridor -> UNSAFE.
    cfg_2l = load_config(overrides=["road_type=two_lane", "m4.perception_range_m=250.0"])
    m3_opp_same = _make_m3_from_case(
        {
            "ego_mps": 5.0,
            "vehicles": [
                {
                    "track_id": 31,
                    "lane_role": "OPPOSITE",
                    "direction": "SAME_DIR",
                    "lateral_m": 3.0,
                    "dist_m": 20.0,
                    "v_rel_mps": 0.0,
                    "ttc_s": None,
                    "ttc_valid": False,
                    "est_conf": 0.85,
                }
            ],
        }
    )
    res_opp_same = evaluate_rules(m3_opp_same, cfg_2l, lane_conf=0.85)
    assert res_opp_same.decision == Decision.UNSAFE
    assert ReasonCode.PASSING_LANE_BLOCKED.value in res_opp_same.reason_codes


def test_risk_uses_speed_aware_lead_return_gap() -> None:
    cfg = load_config(overrides=["m4.perception_range_m=250.0"])
    m3_zero = _make_m3_from_case(
        {
            "ego_mps": 5.0,
            "vehicles": [
                {
                    "track_id": 40,
                    "lane_role": "EGO_AHEAD",
                    "direction": "SAME_DIR",
                    "dist_m": 40.0,
                    "v_rel_mps": 0.0,
                    "ttc_s": None,
                    "ttc_valid": False,
                    "est_conf": 0.90,
                }
            ],
        }
    )
    m3_closing = _make_m3_from_case(
        {
            "ego_mps": 5.0,
            "vehicles": [
                {
                    "track_id": 40,
                    "lane_role": "EGO_AHEAD",
                    "direction": "SAME_DIR",
                    "dist_m": 40.0,
                    "v_rel_mps": -2.0,
                    "ttc_s": 20.0,
                    "ttc_valid": True,
                    "est_conf": 0.90,
                }
            ],
        }
    )
    r0 = evaluate_rules(m3_zero, cfg, lane_conf=0.90).risk_breakdown.r_lead
    r1 = evaluate_rules(m3_closing, cfg, lane_conf=0.90).risk_breakdown.r_lead
    assert r1 > r0
