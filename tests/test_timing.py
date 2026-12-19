"""Tests for StageTimer, RollingStats, StageTimers, and FpsMeter."""

from __future__ import annotations

import pytest

from sova.timing import FpsMeter, RollingStats, StageTimer, StageTimers


def test_rolling_stats_empty_and_percentiles() -> None:
    rs = RollingStats(window_size=5)
    empty = rs.stats()
    assert empty.count == 0
    assert empty.mean_ms == 0.0
    assert empty.p50_ms == 0.0
    assert empty.p95_ms == 0.0

    for val in [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]:
        rs.add(val)

    # Window size 5 keeps [20, 30, 40, 50, 60]
    st = rs.stats()
    assert st.count == 5
    assert st.mean_ms == pytest.approx(40.0)
    assert st.p50_ms == pytest.approx(40.0)
    assert st.p95_ms == pytest.approx(58.0)
    assert st.min_ms == pytest.approx(20.0)
    assert st.max_ms == pytest.approx(60.0)

    rs.clear()
    assert rs.count == 0


def test_stage_timer_with_fake_clock() -> None:
    ticks = iter([10.0, 10.025])
    rs = RollingStats()
    with StageTimer("decode", stats=rs, clock=lambda: next(ticks)) as t:
        pass
    assert t.elapsed_s == pytest.approx(0.025)
    assert t.elapsed_ms == pytest.approx(25.0)
    assert rs.count == 1
    assert rs.mean_ms == pytest.approx(25.0)


def test_stage_timers_registry() -> None:
    timers = StageTimers(window_size=10)
    timers.record("read", 4.0)
    timers.record("read", 6.0)
    with timers.time("hud"):
        pass
    summary = timers.summary()
    assert set(summary.keys()) == {"read", "hud"}
    assert summary["read"].mean_ms == pytest.approx(5.0)
    assert summary["hud"].count == 1


def test_fps_meter_with_fake_clock() -> None:
    meter = FpsMeter(window_size=5)
    assert meter.tick(1.0) == 0.0
    assert meter.tick(1.1) == pytest.approx(10.0)
    assert meter.tick(1.2) == pytest.approx(10.0)
    assert meter.tick(1.3) == pytest.approx(10.0)
    assert meter.tick(1.4) == pytest.approx(10.0)
    meter.reset()
    assert meter.fps == 0.0


def test_invalid_window_sizes() -> None:
    with pytest.raises(ValueError):
        RollingStats(window_size=0)
    with pytest.raises(ValueError):
        FpsMeter(window_size=1)
