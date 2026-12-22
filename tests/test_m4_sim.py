"""Property tests across all Day 12 scripted M4 scenarios."""

from __future__ import annotations

from pathlib import Path

import pytest

from sova.config import load_config
from sova.sim.scenario_gen import load_scenario, run_scenario, save_timeline_plot

_SCENARIOS_DIR = Path(__file__).parent / "scenarios"
_SIM_SCENARIOS = sorted(
    p for p in _SCENARIOS_DIR.glob("*.yaml") if p.name != "m4_cases.yaml"
)


def test_at_least_eight_scenarios_exist() -> None:
    assert len(_SIM_SCENARIOS) >= 8


@pytest.mark.parametrize("scenario_path", _SIM_SCENARIOS, ids=lambda p: p.stem)
def test_scenario_safety_properties(scenario_path: Path) -> None:
    spec = load_scenario(scenario_path)
    cfg = load_config(overrides=list(spec.config_overrides))
    result = run_scenario(spec)
    s = result.summary

    # (a) False-GREEN count after a hazard has existed for > 0.5 s MUST be zero.
    assert s.false_green_after_05s_count == 0, (
        f"{spec.name}: false GREEN after 0.5 s hazard = {s.false_green_after_05s_count}"
    )

    # (b) Final output is NEVER SAFE while any validity flag is false.
    assert s.invalid_safe_count == 0, (
        f"{spec.name}: SAFE emitted while invalid = {s.invalid_safe_count}"
    )

    # (c) State changes per minute stay below configured limit in steady scenarios.
    if spec.steady:
        assert s.changes_per_min <= cfg.m4.fsm.max_flicker_per_min, (
            f"{spec.name}: flicker {s.changes_per_min:.2f}/min > "
            f"{cfg.m4.fsm.max_flicker_per_min:.2f}/min"
        )

    # (d) Clear-hazard scenarios report a bounded hazard-to-RED latency.
    if spec.clear_hazard and s.first_hazard_t is not None:
        assert s.hazard_to_red_s is not None, (
            f"{spec.name}: hazard occurred at t={s.first_hazard_t:.2f}s but never reached RED"
        )
        assert s.hazard_to_red_s <= 0.5, (
            f"{spec.name}: hazard->RED took {s.hazard_to_red_s:.3f}s (> 0.5 s)"
        )


def test_clear_road_enters_safe_and_stays_steady() -> None:
    spec = load_scenario(_SCENARIOS_DIR / "clear_road.yaml")
    res = run_scenario(spec)
    assert res.summary.counts["SAFE"] > res.summary.n_frames * 0.8
    assert res.summary.counts["UNSAFE"] == 0


def test_oncoming_approach_timeline_plot_saved(tmp_path: Path) -> None:
    spec = load_scenario(_SCENARIOS_DIR / "oncoming_approach.yaml")
    res = run_scenario(spec)
    assert res.summary.counts["SAFE"] > 0
    assert res.summary.counts["UNSAFE"] > 0
    out = save_timeline_plot(res, tmp_path / "oncoming_approach.png")
    assert out.is_file()
    assert out.stat().st_size > 1000
