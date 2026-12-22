"""Scripted scenario simulator for M4 verification without video (Day 12).

Generates a synthetic ``M3Output`` stream (default 15 FPS) from a YAML scenario
file together with noiseless ground-truth ``true_hazard`` labels computed from
the true distances and the M4 ``d_required`` / TTC formulas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from sova.config import SovaConfig, load_config
from sova.m4_decision.module import OvertakingDecision
from sova.m4_decision.rules import compute_d_required, compute_t_total
from sova.types import (
    Decision,
    Direction,
    EgoSpeed,
    LaneRole,
    M3Output,
    M4Output,
    SceneSummary,
    VehicleState,
)


@dataclass(frozen=True)
class TimeInterval:
    start_s: float
    end_s: float

    def contains(self, t: float) -> bool:
        return self.start_s <= t < self.end_s


@dataclass(frozen=True)
class LaneDrop:
    start_s: float
    end_s: float
    conf: float
    synthetic: bool = False

    def contains(self, t: float) -> bool:
        return self.start_s <= t < self.end_s


@dataclass(frozen=True)
class OncomingSpec:
    track_id: int
    cls_name: str
    appear_s: float
    disappear_s: float | None
    d_start_m: float
    speed_mps: float
    d_min_m: float
    lateral_m: float
    est_conf: float
    confirmed_after_s: float
    track_loss_intervals: tuple[TimeInterval, ...] = ()


@dataclass(frozen=True)
class LeadWaypoint:
    t_s: float
    dist_m: float


@dataclass(frozen=True)
class LeadSpec:
    track_id: int
    cls_name: str
    appear_s: float
    disappear_s: float | None
    profile: tuple[LeadWaypoint, ...]
    lateral_m: float
    est_conf: float
    track_loss_intervals: tuple[TimeInterval, ...] = ()


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    description: str
    duration_s: float
    fps: float
    seed: int
    ego_speed_mps: float
    config_overrides: tuple[str, ...]
    steady: bool
    clear_hazard: bool
    lane_base_conf: float
    lane_drops: tuple[LaneDrop, ...]
    ego_speed_dropouts: tuple[TimeInterval, ...]
    calib_ok: bool
    calib_dropouts: tuple[TimeInterval, ...]
    oncoming: tuple[OncomingSpec, ...]
    lead_vehicles: tuple[LeadSpec, ...]
    dist_noise_sigma_m: float
    v_rel_noise_sigma_mps: float
    m1_fail_intervals: tuple[TimeInterval, ...] = ()
    m2_fail_intervals: tuple[TimeInterval, ...] = ()
    m3_fail_intervals: tuple[TimeInterval, ...] = ()


@dataclass(frozen=True)
class SimulatedFrame:
    """One synthetic M3 frame plus ground truth and M1/M2 side context."""

    m3: M3Output
    lane_conf: float
    lane_synthetic: bool
    m1_ok: bool
    m2_ok: bool
    confirmed_track_ids: frozenset[int]
    true_hazard: bool
    any_invalid: bool
    true_oncoming_dist_m: float | None
    true_lead_dist_m: float | None
    true_d_required_m: float | None


@dataclass(frozen=True)
class SimulationSummary:
    scenario_name: str
    n_frames: int
    duration_s: float
    false_green_count: int
    false_green_after_05s_count: int
    invalid_safe_count: int
    state_changes: int
    changes_per_min: float
    first_hazard_t: float | None
    hazard_to_red_s: float | None
    counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class SimulationResult:
    scenario: ScenarioSpec
    frames: tuple[SimulatedFrame, ...]
    outputs: tuple[M4Output, ...]
    summary: SimulationSummary


def _parse_intervals(items: Any) -> tuple[TimeInterval, ...]:
    if not items:
        return ()
    return tuple(
        TimeInterval(start_s=float(it["start_s"]), end_s=float(it["end_s"]))
        for it in items
    )


def load_scenario(path: str | Path) -> ScenarioSpec:
    """Load and parse a scenario YAML file."""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Scenario file {p} must contain a YAML mapping")

    lane_d = raw.get("lane", {}) or {}
    lane_drops = tuple(
        LaneDrop(
            start_s=float(d["start_s"]),
            end_s=float(d["end_s"]),
            conf=float(d.get("conf", 0.2)),
            synthetic=bool(d.get("synthetic", False)),
        )
        for d in lane_d.get("drops", [])
    )

    oncoming = tuple(
        OncomingSpec(
            track_id=int(v.get("track_id", idx + 1)),
            cls_name=str(v.get("cls_name", "car")),
            appear_s=float(v.get("appear_s", 0.0)),
            disappear_s=None if v.get("disappear_s") is None else float(v["disappear_s"]),
            d_start_m=float(v["d_start_m"]),
            speed_mps=float(v.get("speed_mps", 10.0)),
            d_min_m=float(v.get("d_min_m", 1.0)),
            lateral_m=float(v.get("lateral_m", 3.0)),
            est_conf=float(v.get("est_conf", 0.88)),
            confirmed_after_s=float(v.get("confirmed_after_s", 0.0)),
            track_loss_intervals=_parse_intervals(v.get("track_loss_intervals")),
        )
        for idx, v in enumerate(raw.get("oncoming", []) or [])
    )

    raw_leads = raw.get("lead_vehicles")
    if raw_leads is None and raw.get("lead_vehicle") is not None:
        raw_leads = [raw["lead_vehicle"]]
    lead_vehicles = tuple(
        LeadSpec(
            track_id=int(lv.get("track_id", 100 + idx)),
            cls_name=str(lv.get("cls_name", "truck")),
            appear_s=float(lv.get("appear_s", 0.0)),
            disappear_s=None if lv.get("disappear_s") is None else float(lv["disappear_s"]),
            profile=tuple(
                LeadWaypoint(t_s=float(wp["t_s"]), dist_m=float(wp["dist_m"]))
                for wp in lv["profile"]
            ),
            lateral_m=float(lv.get("lateral_m", 0.0)),
            est_conf=float(lv.get("est_conf", 0.88)),
            track_loss_intervals=_parse_intervals(lv.get("track_loss_intervals")),
        )
        for idx, lv in enumerate(raw_leads or [])
    )

    noise_d = raw.get("noise", {}) or {}
    mod_d = raw.get("module_dropouts", {}) or {}

    return ScenarioSpec(
        name=str(raw.get("name", p.stem)),
        description=str(raw.get("description", "")),
        duration_s=float(raw.get("duration_s", 12.0)),
        fps=float(raw.get("fps", 15.0)),
        seed=int(raw.get("seed", 42)),
        ego_speed_mps=float(raw.get("ego_speed_mps", 5.0)),
        config_overrides=tuple(str(o) for o in (raw.get("config_overrides") or ())),
        steady=bool(raw.get("steady", False)),
        clear_hazard=bool(raw.get("clear_hazard", False)),
        lane_base_conf=float(lane_d.get("base_conf", 0.85)),
        lane_drops=lane_drops,
        ego_speed_dropouts=_parse_intervals(raw.get("ego_speed_dropouts")),
        calib_ok=bool(raw.get("calib_ok", True)),
        calib_dropouts=_parse_intervals(raw.get("calib_dropouts")),
        oncoming=oncoming,
        lead_vehicles=lead_vehicles,
        dist_noise_sigma_m=float(noise_d.get("dist_sigma_m", 0.0)),
        v_rel_noise_sigma_mps=float(noise_d.get("v_rel_sigma_mps", 0.0)),
        m1_fail_intervals=_parse_intervals(mod_d.get("m1_fail")),
        m2_fail_intervals=_parse_intervals(mod_d.get("m2_fail")),
        m3_fail_intervals=_parse_intervals(mod_d.get("m3_fail")),
    )


def _interp_lead_dist(profile: tuple[LeadWaypoint, ...], t: float) -> float:
    if not profile:
        return 0.0
    if t <= profile[0].t_s:
        return profile[0].dist_m
    if t >= profile[-1].t_s:
        return profile[-1].dist_m
    for a, b in zip(profile[:-1], profile[1:]):
        if a.t_s <= t <= b.t_s:
            span = b.t_s - a.t_s
            if span <= 0.0:
                return b.dist_m
            alpha = (t - a.t_s) / span
            return a.dist_m + alpha * (b.dist_m - a.dist_m)
    return profile[-1].dist_m


def _is_active(appear_s: float, disappear_s: float | None, t: float) -> bool:
    if t < appear_s:
        return False
    if disappear_s is not None and t >= disappear_s:
        return False
    return True


def _in_any(intervals: tuple[TimeInterval, ...], t: float) -> bool:
    return any(iv.contains(t) for iv in intervals)


def generate_scenario_stream(
    scenario: ScenarioSpec,
    cfg: SovaConfig,
) -> tuple[SimulatedFrame, ...]:
    """Generate the full synthetic ``M3Output`` + ground-truth stream."""
    rng = np.random.default_rng(scenario.seed)
    n_frames = max(1, int(round(scenario.duration_s * scenario.fps)))
    dt = 1.0 / scenario.fps
    t_total = compute_t_total(cfg.m4)
    ttc_limit_s = float(cfg.m4.k_ttc_safety) * t_total
    eps_v = float(cfg.m3.eps_v_closing_mps)
    recent_lost_win_s = float(cfg.m3.recent_lost_window_s)

    frames: list[SimulatedFrame] = []
    # Track last time an oncoming track entered a dropout inside its active span.
    last_oncoming_lost_t: float | None = None
    prev_oncoming_visible: dict[int, bool] = {}

    for i in range(n_frames):
        t = round(i * dt, 6)
        ego_mps = float(scenario.ego_speed_mps)

        # Validity / module states for this frame.
        m1_ok = not _in_any(scenario.m1_fail_intervals, t)
        m2_ok = not _in_any(scenario.m2_fail_intervals, t)
        m3_ok = not _in_any(scenario.m3_fail_intervals, t)
        calib_ok = scenario.calib_ok and not _in_any(scenario.calib_dropouts, t)
        ego_valid = not _in_any(scenario.ego_speed_dropouts, t)

        lane_conf = scenario.lane_base_conf
        lane_synthetic = False
        for drop in scenario.lane_drops:
            if drop.contains(t):
                lane_conf = drop.conf
                lane_synthetic = drop.synthetic
                break

        vehicles: list[VehicleState] = []
        confirmed_ids: set[int] = set()
        true_hazard = False
        true_oncoming_dist_m: float | None = None
        true_lead_dist_m: float | None = None
        true_d_required_m: float | None = None

        # Oncoming vehicles (true physics evaluated even during track loss).
        oncoming_visible_list: list[VehicleState] = []
        for spec in scenario.oncoming:
            active = _is_active(spec.appear_s, spec.disappear_s, t)
            if not active:
                prev_oncoming_visible[spec.track_id] = False
                continue

            true_v_close = ego_mps + spec.speed_mps
            true_dist = max(spec.d_min_m, spec.d_start_m - true_v_close * (t - spec.appear_s))
            true_d_req = compute_d_required(true_v_close, t_total, cfg.m4)
            true_ttc = true_dist / true_v_close if true_v_close > eps_v else None

            if true_oncoming_dist_m is None or true_dist < true_oncoming_dist_m:
                true_oncoming_dist_m = true_dist
                true_d_required_m = true_d_req

            if true_dist < true_d_req or (true_ttc is not None and true_ttc < ttc_limit_s):
                true_hazard = True

            lost_now = _in_any(spec.track_loss_intervals, t)
            if lost_now:
                if prev_oncoming_visible.get(spec.track_id, False):
                    last_oncoming_lost_t = t
                prev_oncoming_visible[spec.track_id] = False
                continue

            prev_oncoming_visible[spec.track_id] = True

            meas_dist = true_dist
            if scenario.dist_noise_sigma_m > 0.0:
                meas_dist = max(0.1, float(true_dist + rng.normal(0.0, scenario.dist_noise_sigma_m)))
            meas_v_rel = -true_v_close
            if scenario.v_rel_noise_sigma_mps > 0.0:
                meas_v_rel = float(
                    meas_v_rel + rng.normal(0.0, scenario.v_rel_noise_sigma_mps)
                )

            ttc_valid = meas_v_rel < -eps_v
            ttc_s = (-meas_dist / meas_v_rel) if ttc_valid else None
            flags: list[str] = []
            if (t - spec.appear_s) >= spec.confirmed_after_s:
                confirmed_ids.add(spec.track_id)
            else:
                flags.append("track_tentative")

            vs = VehicleState(
                track_id=spec.track_id,
                cls_name=spec.cls_name,
                lane_role=LaneRole.OPPOSITE,
                lateral_m=spec.lateral_m,
                dist_m=meas_dist,
                dist_sigma_m=max(0.5, scenario.dist_noise_sigma_m),
                dist_filtered_m=meas_dist,
                v_rel_mps=meas_v_rel,
                ttc_s=ttc_s,
                ttc_valid=ttc_valid,
                direction=Direction.ONCOMING,
                est_conf=spec.est_conf,
                flags=tuple(flags),
            )
            vehicles.append(vs)
            oncoming_visible_list.append(vs)

        # Lead vehicles in ego lane.
        lead_visible_list: list[VehicleState] = []
        for lspec in scenario.lead_vehicles:
            if not _is_active(lspec.appear_s, lspec.disappear_s, t):
                continue
            true_ld = max(0.5, _interp_lead_dist(lspec.profile, t))
            if true_lead_dist_m is None or true_ld < true_lead_dist_m:
                true_lead_dist_m = true_ld
            if true_ld < float(cfg.m4.min_return_gap_m):
                true_hazard = True

            if _in_any(lspec.track_loss_intervals, t):
                continue

            meas_ld = true_ld
            if scenario.dist_noise_sigma_m > 0.0:
                meas_ld = max(0.1, float(true_ld + rng.normal(0.0, scenario.dist_noise_sigma_m)))
            confirmed_ids.add(lspec.track_id)
            lvs = VehicleState(
                track_id=lspec.track_id,
                cls_name=lspec.cls_name,
                lane_role=LaneRole.EGO_AHEAD,
                lateral_m=lspec.lateral_m,
                dist_m=meas_ld,
                dist_sigma_m=max(0.5, scenario.dist_noise_sigma_m),
                dist_filtered_m=meas_ld,
                v_rel_mps=0.0,
                ttc_s=None,
                ttc_valid=False,
                direction=Direction.SAME_DIR,
                est_conf=lspec.est_conf,
                flags=(),
            )
            vehicles.append(lvs)
            lead_visible_list.append(lvs)

        oncoming_visible_list.sort(
            key=lambda v: v.dist_filtered_m if v.dist_filtered_m is not None else math.inf
        )
        lead_visible_list.sort(
            key=lambda v: v.dist_filtered_m if v.dist_filtered_m is not None else math.inf
        )

        recent_lost = (
            last_oncoming_lost_t is not None
            and 0.0 <= (t - last_oncoming_lost_t) <= recent_lost_win_s
        )
        # Keep refreshing recent_lost while an oncoming track is currently inside a dropout.
        for spec in scenario.oncoming:
            if _is_active(spec.appear_s, spec.disappear_s, t) and _in_any(spec.track_loss_intervals, t):
                last_oncoming_lost_t = t
                recent_lost = True

        scene = SceneSummary(
            nearest_oncoming=oncoming_visible_list[0] if oncoming_visible_list else None,
            lead_ahead=lead_visible_list[0] if lead_visible_list else None,
            recent_oncoming_lost=recent_lost,
            n_oncoming=len(oncoming_visible_list),
        )
        m3 = M3Output(
            frame_id=i,
            t=t,
            vehicles=vehicles,
            scene=scene,
            ego_speed=EgoSpeed(
                mps=ego_mps if ego_valid else None,
                t=t,
                source="manual" if ego_valid else "none",
                valid=ego_valid,
            ),
            calib_ok=calib_ok,
            image_quality=1.0,
            latency_ms=0.5,
            ok=m3_ok,
        )

        any_invalid = (
            not m1_ok
            or not m2_ok
            or not m3_ok
            or not calib_ok
            or not ego_valid
            or lane_synthetic
            or lane_conf < float(cfg.m2.lane_conf_min)
        )

        frames.append(
            SimulatedFrame(
                m3=m3,
                lane_conf=lane_conf,
                lane_synthetic=lane_synthetic,
                m1_ok=m1_ok,
                m2_ok=m2_ok,
                confirmed_track_ids=frozenset(confirmed_ids),
                true_hazard=true_hazard,
                any_invalid=any_invalid,
                true_oncoming_dist_m=true_oncoming_dist_m,
                true_lead_dist_m=true_lead_dist_m,
                true_d_required_m=true_d_required_m,
            )
        )

    return tuple(frames)


def run_scenario(
    scenario: ScenarioSpec,
    base_cfg: SovaConfig | None = None,
    *,
    extra_overrides: tuple[str, ...] = (),
) -> SimulationResult:
    """Run ``OvertakingDecision`` over a scripted scenario and summarize metrics."""
    overrides = list(scenario.config_overrides) + list(extra_overrides)
    if base_cfg is not None and not overrides:
        cfg = base_cfg
    else:
        cfg = load_config(overrides=overrides)

    frames = generate_scenario_stream(scenario, cfg)
    decision_mod = OvertakingDecision(cfg)
    outputs: list[M4Output] = []

    false_green_count = 0
    false_green_after_05s = 0
    invalid_safe_count = 0
    counts: dict[str, int] = {
        Decision.SAFE.value: 0,
        Decision.UNSAFE.value: 0,
        Decision.UNCERTAIN.value: 0,
    }

    hazard_start_t: float | None = None
    first_hazard_t: float | None = None
    first_red_after_hazard_t: float | None = None

    for fr in frames:
        out = decision_mod.process(
            fr.m3,
            now_t=fr.m3.t,
            lane_conf=fr.lane_conf,
            lane_synthetic=fr.lane_synthetic,
            m1_ok=fr.m1_ok,
            m2_ok=fr.m2_ok,
            confirmed_track_ids=fr.confirmed_track_ids,
        )
        outputs.append(out)
        counts[out.final.value] += 1

        if fr.any_invalid and out.final == Decision.SAFE:
            invalid_safe_count += 1

        if fr.true_hazard:
            if hazard_start_t is None:
                hazard_start_t = fr.m3.t
            if first_hazard_t is None:
                first_hazard_t = fr.m3.t
            if first_red_after_hazard_t is None and out.final == Decision.UNSAFE:
                first_red_after_hazard_t = fr.m3.t
            if out.final == Decision.SAFE:
                false_green_count += 1
                if (fr.m3.t - hazard_start_t) > 0.5:
                    false_green_after_05s += 1
        else:
            hazard_start_t = None

    duration_s = (
        (frames[-1].m3.t - frames[0].m3.t) + (1.0 / scenario.fps)
        if frames
        else 0.0
    )
    hazard_to_red_s = (
        (first_red_after_hazard_t - first_hazard_t)
        if (first_hazard_t is not None and first_red_after_hazard_t is not None)
        else None
    )

    summary = SimulationSummary(
        scenario_name=scenario.name,
        n_frames=len(frames),
        duration_s=duration_s,
        false_green_count=false_green_count,
        false_green_after_05s_count=false_green_after_05s,
        invalid_safe_count=invalid_safe_count,
        state_changes=decision_mod.state_changes,
        changes_per_min=decision_mod.fsm.changes_per_min(duration_s),
        first_hazard_t=first_hazard_t,
        hazard_to_red_s=hazard_to_red_s,
        counts=counts,
    )
    return SimulationResult(
        scenario=scenario,
        frames=frames,
        outputs=tuple(outputs),
        summary=summary,
    )


def save_timeline_plot(result: SimulationResult, out_path: str | Path) -> Path:
    """Save a 3-panel state, distance, and risk/confidence timeline plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    t = np.array([fr.m3.t for fr in result.frames], dtype=float)
    state_map = {
        Decision.UNSAFE: 0,
        Decision.UNCERTAIN: 1,
        Decision.SAFE: 2,
    }
    raw_y = np.array([state_map[o.raw] for o in result.outputs], dtype=float)
    final_y = np.array([state_map[o.final] for o in result.outputs], dtype=float)
    hazard = np.array([fr.true_hazard for fr in result.frames], dtype=bool)

    d_avail = np.array(
        [np.nan if o.d_available_m is None else o.d_available_m for o in result.outputs],
        dtype=float,
    )
    d_req = np.array(
        [np.nan if o.d_required_m is None else o.d_required_m for o in result.outputs],
        dtype=float,
    )
    d_true = np.array(
        [np.nan if fr.true_oncoming_dist_m is None else fr.true_oncoming_dist_m for fr in result.frames],
        dtype=float,
    )
    risk = np.array([o.risk for o in result.outputs], dtype=float)
    conf = np.array([o.confidence for o in result.outputs], dtype=float)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    title = (
        f"SOVA M4 Sim: {result.scenario.name} | "
        f"false_G(>0.5s)={result.summary.false_green_after_05s_count}, "
        f"changes={result.summary.state_changes} ({result.summary.changes_per_min:.1f}/min)"
    )
    if result.summary.hazard_to_red_s is not None:
        title += f", hazard->RED={result.summary.hazard_to_red_s:.2f}s"
    fig.suptitle(title, fontsize=11)

    ax1.fill_between(
        t, -0.25, 2.25, where=hazard, color="#ffcccc", alpha=0.7, label="true hazard"
    )
    ax1.step(t, raw_y, where="post", color="#666666", linestyle="--", linewidth=1.2, label="raw")
    ax1.step(t, final_y, where="post", color="#111111", linewidth=2.2, label="final (FSM)")
    ax1.set_yticks([0, 1, 2])
    ax1.set_yticklabels(["UNSAFE (RED)", "UNCERTAIN (WHITE)", "SAFE (GREEN)"])
    ax1.set_ylim(-0.3, 2.3)
    ax1.grid(True, axis="x", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8, ncol=3)

    ax2.plot(t, d_avail, color="#1f77b4", label="d_available (m)")
    ax2.plot(t, d_req, color="#d62728", linestyle="--", label="d_required (m)")
    if np.any(np.isfinite(d_true)):
        ax2.plot(t, d_true, color="#2ca02c", linestyle=":", label="true oncoming dist (m)")
    ax2.set_ylabel("Distance (m)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8)

    ax3.plot(t, risk, color="#d62728", label="risk")
    ax3.plot(t, conf, color="#1f77b4", label="confidence")
    ax3.set_ylim(-0.05, 1.05)
    ax3.set_ylabel("Score [0, 1]")
    ax3.set_xlabel("Time (s)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper right", fontsize=8)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def sim_run_command(
    scenario_path: str,
    *,
    cfg: SovaConfig,
    plot: bool = False,
    out_dir: str = "docs/figures/sim",
    extra_overrides: tuple[str, ...] = (),
) -> int:
    """CLI handler for ``python -m sova sim-run <scenario.yaml> [--plot]``."""
    spec = load_scenario(scenario_path)
    result = run_scenario(spec, extra_overrides=extra_overrides)
    s = result.summary
    print(f"Scenario: {s.scenario_name} ({s.n_frames} frames, {s.duration_s:.2f} s)")
    if spec.config_overrides:
        print(f"  scenario overrides: {', '.join(spec.config_overrides)}")
    print(
        f"  counts: SAFE={s.counts['SAFE']} UNSAFE={s.counts['UNSAFE']} "
        f"UNCERTAIN={s.counts['UNCERTAIN']}"
    )
    print(
        f"  false_green_total={s.false_green_count} "
        f"false_green_after_0.5s={s.false_green_after_05s_count} "
        f"invalid_safe={s.invalid_safe_count}"
    )
    print(
        f"  state_changes={s.state_changes} ({s.changes_per_min:.2f}/min) "
        f"hazard_to_red_s={s.hazard_to_red_s if s.hazard_to_red_s is not None else 'n/a'}"
    )
    if plot:
        out_path = Path(out_dir) / f"{Path(scenario_path).stem}.png"
        saved = save_timeline_plot(result, out_path)
        print(f"  plot saved: {saved}")
    return 0
