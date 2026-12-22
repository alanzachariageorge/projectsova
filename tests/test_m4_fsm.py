"""Unit tests for Day 12 M4 FSM, hysteresis, watchdog, safe_stage, and module."""

from __future__ import annotations

import pytest

from sova.config import load_config
from sova.m4_decision import (
    OvertakingDecision,
    OvertakingFSM,
    ReasonCode,
    Watchdog,
    safe_stage,
)
from sova.types import Decision, EgoSpeed, M3Output, SceneSummary


def _clear_m3(frame_id: int, t: float, *, ego_mps: float = 5.0, calib_ok: bool = True) -> M3Output:
    return M3Output(
        frame_id=frame_id,
        t=t,
        vehicles=[],
        scene=SceneSummary(
            nearest_oncoming=None,
            lead_ahead=None,
            recent_oncoming_lost=False,
            n_oncoming=0,
        ),
        ego_speed=EgoSpeed(mps=ego_mps, t=t, source="manual", valid=True),
        calib_ok=calib_ok,
        image_quality=1.0,
        latency_ms=0.5,
        ok=True,
    )


def test_fsm_initial_state_is_uncertain() -> None:
    cfg = load_config()
    fsm = OvertakingFSM(cfg.m4.fsm)
    assert fsm.state == Decision.UNCERTAIN
    assert fsm.state_changes == 0


def test_fsm_entering_safe_requires_count_dwell_and_margin() -> None:
    cfg = load_config()
    fsm = OvertakingFSM(cfg.m4.fsm)
    dt = 1.0 / 15.0

    # Margin >= stay_safe_ratio (1.0) but < enter_safe_ratio (1.15): must stay UNCERTAIN.
    for i in range(20):
        st = fsm.update(Decision.SAFE, i * dt, d_available_m=105.0, d_required_m=100.0)
        assert st == Decision.UNCERTAIN

    # Margin >= enter_safe_ratio (1.15): needs n_to_safe (8) AND min_dwell_safe_s (0.5 s).
    t0 = 2.0
    states = [
        fsm.update(Decision.SAFE, t0 + i * dt, d_available_m=120.0, d_required_m=100.0)
        for i in range(8)
    ]
    # Frame 7 is at t0 + 7/15 = t0 + 0.4667 s < 0.5 s -> still UNCERTAIN.
    assert states[-1] == Decision.UNCERTAIN
    # Frame 8 is at t0 + 8/15 = t0 + 0.5333 s >= 0.5 s -> enters SAFE.
    assert (
        fsm.update(Decision.SAFE, t0 + 8 * dt, d_available_m=120.0, d_required_m=100.0)
        == Decision.SAFE
    )
    assert fsm.state_changes == 1


def test_fsm_hysteresis_stay_vs_enter_margin() -> None:
    cfg = load_config()
    fsm = OvertakingFSM(cfg.m4.fsm)
    dt = 0.1

    for i in range(10):
        fsm.update(Decision.SAFE, i * dt, d_available_m=120.0, d_required_m=100.0)
    assert fsm.state == Decision.SAFE

    # Ratio 1.05 (< 1.15 enter, >= 1.0 stay): stays SAFE.
    assert fsm.update(Decision.SAFE, 1.1, d_available_m=105.0, d_required_m=100.0) == Decision.SAFE
    # Ratio 0.99 (< 1.0 stay): immediately leaves SAFE -> UNCERTAIN.
    assert fsm.update(Decision.SAFE, 1.2, d_available_m=99.0, d_required_m=100.0) == Decision.UNCERTAIN


def test_fsm_asymmetric_leave_safe_and_unsafe_dwell() -> None:
    cfg = load_config()
    fsm = OvertakingFSM(cfg.m4.fsm)
    dt = 0.1

    for i in range(10):
        fsm.update(Decision.SAFE, i * dt, d_available_m=130.0, d_required_m=100.0)
    assert fsm.state == Decision.SAFE

    # Frame 1 of raw UNSAFE leaves SAFE immediately to UNCERTAIN (never holds GREEN).
    assert fsm.update(Decision.UNSAFE, 1.1, d_available_m=50.0, d_required_m=100.0) == Decision.UNCERTAIN
    # Frame 2 of raw UNSAFE enters UNSAFE (n_to_unsafe = 2).
    assert fsm.update(Decision.UNSAFE, 1.2, d_available_m=50.0, d_required_m=100.0) == Decision.UNSAFE

    # Hold UNSAFE for at least min_dwell_unsafe_s (1.0 s) even on raw SAFE/UNCERTAIN.
    assert fsm.update(Decision.UNCERTAIN, 1.5, d_available_m=150.0, d_required_m=100.0) == Decision.UNSAFE
    assert fsm.update(Decision.SAFE, 2.1, d_available_m=150.0, d_required_m=100.0) == Decision.UNSAFE
    # Once dwell >= 1.0 s (t = 2.2 - 1.2 = 1.0 s), leaves UNSAFE -> UNCERTAIN (not enough safe streak yet).
    assert fsm.update(Decision.SAFE, 2.2, d_available_m=150.0, d_required_m=100.0) == Decision.UNCERTAIN


def test_fsm_non_monotonic_clock_and_force_uncertain() -> None:
    cfg = load_config()
    fsm = OvertakingFSM(cfg.m4.fsm)
    for i in range(10):
        fsm.update(Decision.SAFE, 1.0 + i * 0.1, d_available_m=130.0, d_required_m=100.0)
    assert fsm.state == Decision.SAFE

    # Backward clock step reverts immediately to UNCERTAIN.
    assert fsm.update(Decision.SAFE, 1.2, d_available_m=130.0, d_required_m=100.0) == Decision.UNCERTAIN

    for i in range(10):
        fsm.update(Decision.SAFE, 2.0 + i * 0.1, d_available_m=130.0, d_required_m=100.0)
    assert fsm.state == Decision.SAFE
    assert fsm.force_uncertain(3.5) == Decision.UNCERTAIN
    assert fsm.state_changes >= 3


def test_watchdog_and_safe_stage_decorator() -> None:
    wd = Watchdog(0.3)
    assert wd.is_stale(0.0) is True
    wd.feed(1.0)
    assert wd.is_stale(1.2) is False
    assert wd.is_stale(1.31) is True
    assert wd.is_stale(0.9) is True

    errors: list[Exception] = []

    @safe_stage("demo_stage", fallback=lambda x: {"ok": False, "x": x}, on_error=errors.append)
    def boom(x: int) -> dict[str, object]:
        raise RuntimeError(f"kaboom {x}")

    res = boom(7)
    assert res == {"ok": False, "x": 7}
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)


def test_overtaking_decision_watchdog_and_exception_fail_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(overrides=["m4.perception_range_m=220.0"])
    dec = OvertakingDecision(cfg)

    for i in range(12):
        out = dec.process(
            _clear_m3(i, i * 0.1),
            now_t=i * 0.1,
            lane_conf=0.85,
            lane_synthetic=False,
        )
    assert out.final == Decision.SAFE
    assert out.ok is True

    # Fresh watchdog returns None.
    assert dec.check_watchdog(1.25) is None
    # Stale watchdog (> 0.3 s after last feed at 1.1 s) reverts to UNCERTAIN.
    wd_out = dec.check_watchdog(1.5)
    assert wd_out is not None
    assert wd_out.final == Decision.UNCERTAIN
    assert ReasonCode.STALE_INPUT.value in wd_out.reasons

    # Stale packet directly passed to process() yields UNCERTAIN.
    stale_out = dec.process(
        _clear_m3(20, 1.0),
        now_t=2.0,
        lane_conf=0.85,
        lane_synthetic=False,
    )
    assert stale_out.final == Decision.UNCERTAIN
    assert ReasonCode.STALE_INPUT.value in stale_out.reasons

    # Exception inside evaluate_rules() returns ok=False and UNCERTAIN (never raises).
    def _raise(*args: object, **kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr("sova.m4_decision.module.evaluate_rules", _raise)
    err_out = dec.process(_clear_m3(21, 2.1), now_t=2.1, lane_conf=0.85)
    assert err_out.ok is False
    assert err_out.final == Decision.UNCERTAIN
    assert ReasonCode.MODULE_FAILED.value in err_out.reasons
