"""Full SOVA pipeline orchestrator (Day 13): capture -> M1 || M2 -> M3 -> M4 -> M5.

Architecture:
- Capture thread reads ``FramePacket`` from any ``FrameSource`` and dispatches the
  same packet concurrently to bounded M1 and M2 input queues.
- M1 worker thread (YOLOv8n + ByteTrack) and M2 worker thread (UFLD-v2 / hybrid /
  classical) execute IN PARALLEL and never depend on each other.
- Coordinator joins M1 and M2 by ``frame_id``:
  - In ``--deterministic`` mode: zero dropping, waits for both M1 and M2 on
    every ``frame_id``.
  - In live/realtime mode: bounded drop-oldest queues. If M2 is late, reuses its
    last result with ``age_frames`` incremented; once ``age_frames`` exceeds
    ``config.m2.max_age_frames``, M2 becomes ``ok=False``. Frames whose M1 input
    is dropped or stale (beyond ``m4.stale_s``) are dropped and counted.
- Every stage call is wrapped with ``safe_stage`` (from ``sova.m4_decision``) so
  any exception becomes a logged ``ok=False`` output that M4 turns into
  ``UNCERTAIN`` (WHITE).
- M5's ``DriverOutput`` heartbeat thread runs independently of the pipeline, so
  a stalled, frozen, or crashed pipeline still reverts to WHITE within
  ``config.m4.stale_s``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from sova.config import SovaConfig, config_hash
from sova.io.sources import FrameSource, SourceProperties, create_source
from sova.logging_utils import EventLogger
from sova.m1_perception.module import VehiclePerception
from sova.m2_lane.module import LaneUnderstanding, draw_m2_output
from sova.m3_spatial.calibration import try_load_camera_model
from sova.m3_spatial.ground_plane import calibrated_ego_ref_x_bottom
from sova.m3_spatial.module import SpatialEstimation
from sova.m3_spatial.overlay import draw_vehicles
from sova.m4_decision.module import OvertakingDecision
from sova.m4_decision.reasons import ReasonCode
from sova.m4_decision.watchdog import safe_stage
from sova.m5_output.esp32_sim import ESP32Sim
from sova.m5_output.module import DriverOutput, create_transport
from sova.m5_output.transport import LoopbackTransport, Transport
from sova.m5_output.virtual_led import VirtualLedDisplay
from sova.pipeline.hud import (
    ACTION_PAUSE,
    ACTION_QUIT,
    ACTION_STEP,
    DECISION_COLORS,
    draw_state_banner,
    draw_text_panel,
    handle_hud_key,
)
from sova.timing import FpsMeter, StageTimers, TimingStats
from sova.types import (
    DECISION_TO_LED,
    Decision,
    EgoSpeed,
    FramePacket,
    M1Output,
    M2Output,
    M3Output,
    M4Output,
    SceneSummary,
    TrackState,
)

logger = logging.getLogger("sova.pipeline.orchestrator")

# Proposed Day 13 targets (confirm with guide; reported honestly in --profile).
TARGET_MIN_FPS = 10.0
TARGET_MAX_E2E_P95_MS = 300.0


# ---------------------------------------------------------------------------
# Bounded queues (no unbounded growth)
# ---------------------------------------------------------------------------


class _BoundedQueue:
    """Thread-safe bounded queue supporting drop-oldest, drop-newest, or blocking put."""

    def __init__(self, maxlen: int, *, drop_policy: str = "oldest", blocking: bool = False) -> None:
        if maxlen < 1:
            raise ValueError(f"maxlen must be >= 1, got {maxlen}")
        if drop_policy not in ("oldest", "newest"):
            raise ValueError(f"drop_policy must be 'oldest' or 'newest', got {drop_policy!r}")
        self.maxlen = int(maxlen)
        self.drop_policy = drop_policy
        self.blocking = bool(blocking)
        self._buf: deque[Any] = deque()
        self._cond = threading.Condition()
        self._closed = False
        self.dropped_count: int = 0

    def put(self, item: Any, *, stop_event: threading.Event | None = None) -> tuple[bool, Any | None]:
        """Enqueue item. Returns ``(accepted, evicted_item_or_None)``."""
        with self._cond:
            if self._closed:
                return False, None
            if self.blocking:
                while len(self._buf) >= self.maxlen and not self._closed:
                    if stop_event is not None and stop_event.is_set():
                        return False, None
                    self._cond.wait(timeout=0.05)
                if self._closed or (stop_event is not None and stop_event.is_set()):
                    return False, None
                self._buf.append(item)
                self._cond.notify_all()
                return True, None

            evicted = None
            if len(self._buf) >= self.maxlen:
                if self.drop_policy == "oldest":
                    evicted = self._buf.popleft()
                    self.dropped_count += 1
                else:
                    self.dropped_count += 1
                    return False, item
            self._buf.append(item)
            self._cond.notify_all()
            return True, evicted

    def get(self, timeout: float | None = 0.05) -> Any | None:
        with self._cond:
            if not self._buf and not self._closed:
                self._cond.wait(timeout=timeout)
            if self._buf:
                item = self._buf.popleft()
                self._cond.notify_all()
                return item
            return None

    def get_nowait(self) -> Any | None:
        with self._cond:
            if self._buf:
                item = self._buf.popleft()
                self._cond.notify_all()
                return item
            return None

    def has_items(self) -> bool:
        with self._cond:
            return bool(self._buf)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


# ---------------------------------------------------------------------------
# Fail-safe fallback factories (used with safe_stage)
# ---------------------------------------------------------------------------


def _m1_fallback(packet: FramePacket) -> M1Output:
    return M1Output(
        frame_id=packet.frame_id,
        t=packet.t,
        tracks=[],
        n_detections=0,
        latency_ms=0.0,
        ok=False,
    )


def _m2_fallback(
    packet: FramePacket,
    *,
    backend: str = "error",
    age_frames: int = 0,
    ego_ref_x_bottom: float | None = None,
) -> M2Output:
    w = int(packet.image.shape[1]) if packet.image is not None and packet.image.ndim >= 2 else 1
    ego_x = float((w - 1) / 2.0) if ego_ref_x_bottom is None else float(ego_ref_x_bottom)
    return M2Output(
        frame_id=packet.frame_id,
        t=packet.t,
        boundaries=[],
        regions=[],
        ego_region_id=None,
        lane_conf=0.0,
        ego_ref_x_bottom=ego_x,
        synthetic=True,
        backend=backend,
        age_frames=max(0, int(age_frames)),
        latency_ms=0.0,
        ok=False,
    )


def _m3_fallback(
    packet: FramePacket,
    m1: M1Output | None = None,
    m2: M2Output | None = None,
) -> M3Output:
    del m1, m2
    return M3Output(
        frame_id=packet.frame_id,
        t=packet.t,
        vehicles=[],
        scene=SceneSummary(
            nearest_oncoming=None,
            lead_ahead=None,
            recent_oncoming_lost=False,
            n_oncoming=0,
        ),
        ego_speed=EgoSpeed(mps=None, t=packet.t, source="none", valid=False),
        calib_ok=False,
        image_quality=0.0,
        latency_ms=0.0,
        ok=False,
    )


def _m4_fallback(m3: M3Output, **_kwargs: Any) -> M4Output:
    safe_t = float(m3.t) if math.isfinite(m3.t) else 0.0
    return M4Output(
        frame_id=max(0, int(m3.frame_id)),
        t=safe_t,
        raw=Decision.UNCERTAIN,
        final=Decision.UNCERTAIN,
        risk=0.0,
        confidence=0.0,
        d_required_m=None,
        d_available_m=None,
        reasons=(ReasonCode.MODULE_FAILED.value,),
        fsm_state="UNCERTAIN",
        ok=False,
    )


# ---------------------------------------------------------------------------
# Pipeline result & stats dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PipelineFrameRecord:
    """Outputs and timings produced for a single processed frame."""

    packet: FramePacket
    m1: M1Output
    m2: M2Output
    m3: M3Output
    m4: M4Output
    m1_ms: float
    m2_ms: float
    m3_ms: float
    m4_ms: float
    m5_send_ms: float
    e2e_ms: float
    led: str


@dataclass(frozen=True)
class PipelineStats:
    """Aggregate run statistics and profiling summary."""

    frames_captured: int
    frames_processed: int
    elapsed_s: float
    avg_fps: float
    dropped_m1_late: int
    m1_late_events: int
    dropped_m2_queue: int
    m2_reused_frames: int
    m2_stale_failures: int
    decision_counts: dict[str, int]
    reason_counts: dict[str, int]
    stage_stats: dict[str, TimingStats]
    m5_frames_sent: int
    m5_acks_received: int
    m5_invalid_replies: int
    m5_errors: int
    m5_rtt_p95_ms: float
    session_dir: Path | None
    config_hash: str
    deterministic: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames_captured": self.frames_captured,
            "frames_processed": self.frames_processed,
            "elapsed_s": self.elapsed_s,
            "avg_fps": self.avg_fps,
            "dropped_m1_late": self.dropped_m1_late,
            "m1_late_events": self.m1_late_events,
            "dropped_m2_queue": self.dropped_m2_queue,
            "m2_reused_frames": self.m2_reused_frames,
            "m2_stale_failures": self.m2_stale_failures,
            "decision_counts": dict(self.decision_counts),
            "reason_counts": dict(self.reason_counts),
            "stage_stats": {k: v.to_dict() for k, v in self.stage_stats.items()},
            "m5_frames_sent": self.m5_frames_sent,
            "m5_acks_received": self.m5_acks_received,
            "m5_invalid_replies": self.m5_invalid_replies,
            "m5_errors": self.m5_errors,
            "m5_rtt_p95_ms": self.m5_rtt_p95_ms,
            "session_dir": None if self.session_dir is None else str(self.session_dir),
            "config_hash": self.config_hash,
            "deterministic": self.deterministic,
        }


# ---------------------------------------------------------------------------
# HUD & session record helpers
# ---------------------------------------------------------------------------


def build_session_record(
    rec: PipelineFrameRecord,
    *,
    cfg_hash: str,
    deterministic: bool,
    m5_snap: Any,
) -> dict[str, Any]:
    """Serialize key values of every module output for per-frame session JSONL."""
    m1, m2, m3, m4 = rec.m1, rec.m2, rec.m3, rec.m4
    n_confirmed = sum(1 for tr in m1.tracks if tr.state == TrackState.confirmed)
    n_lost = sum(1 for tr in m1.tracks if tr.state == TrackState.lost)

    def _veh_dist(vs: Any) -> float | None:
        if vs is None:
            return None
        return vs.dist_filtered_m if vs.dist_filtered_m is not None else vs.dist_m

    return {
        "config_hash": cfg_hash,
        "frame_id": int(rec.packet.frame_id),
        "t": float(rec.packet.t),
        "source_id": rec.packet.source_id,
        "deterministic": bool(deterministic),
        "m1": {
            "ok": m1.ok,
            "n_detections": int(m1.n_detections),
            "n_tracks": len(m1.tracks),
            "n_confirmed": int(n_confirmed),
            "n_lost": int(n_lost),
            "latency_ms": float(m1.latency_ms),
        },
        "m2": {
            "ok": m2.ok,
            "backend": m2.backend,
            "lane_conf": float(m2.lane_conf),
            "synthetic": bool(m2.synthetic),
            "n_boundaries": len(m2.boundaries),
            "n_regions": len(m2.regions),
            "ego_region_id": m2.ego_region_id,
            "age_frames": int(m2.age_frames),
            "latency_ms": float(m2.latency_ms),
        },
        "m3": {
            "ok": m3.ok,
            "calib_ok": bool(m3.calib_ok),
            "image_quality": float(m3.image_quality),
            "n_vehicles": len(m3.vehicles),
            "n_oncoming": int(m3.scene.n_oncoming),
            "recent_oncoming_lost": bool(m3.scene.recent_oncoming_lost),
            "ego_speed_mps": m3.ego_speed.mps,
            "ego_speed_valid": bool(m3.ego_speed.valid),
            "ego_speed_source": m3.ego_speed.source,
            "nearest_oncoming_m": _veh_dist(m3.scene.nearest_oncoming),
            "lead_ahead_m": _veh_dist(m3.scene.lead_ahead),
            "latency_ms": float(m3.latency_ms),
        },
        "m4": {
            "ok": m4.ok,
            "raw": m4.raw.value,
            "final": m4.final.value,
            "fsm_state": m4.fsm_state,
            "risk": float(m4.risk),
            "confidence": float(m4.confidence),
            "d_required_m": m4.d_required_m,
            "d_available_m": m4.d_available_m,
            "reasons": list(m4.reasons),
        },
        "m5": {
            "led": rec.led,
            "frames_sent": int(m5_snap.frames_sent),
            "acks_received": int(m5_snap.acks_received),
            "is_connected": bool(m5_snap.is_connected),
            "link_label": m5_snap.link_label,
        },
        "timing": {
            "m1_ms": float(rec.m1_ms),
            "m2_ms": float(rec.m2_ms),
            "m3_ms": float(rec.m3_ms),
            "m4_ms": float(rec.m4_ms),
            "m5_send_ms": float(rec.m5_send_ms),
            "e2e_ms": float(rec.e2e_ms),
        },
    }


def render_pipeline_hud(
    rec: PipelineFrameRecord,
    *,
    fps: float,
    stage_stats: dict[str, TimingStats],
    horizon_y: float | None = None,
    link_label: str = "DISCONNECTED",
    m1_drops: int = 0,
    m2_reused: int = 0,
    deterministic: bool = False,
    road_type: str = "two_lane",
) -> np.ndarray:
    """Render full Day 13 HUD: lanes, tracks/dist/v_rel/TTC, banner, reasons, stats."""
    canvas = rec.packet.image.copy()
    h, w = canvas.shape[:2]

    draw_m2_output(canvas, rec.m2)
    draw_vehicles(canvas, rec.m1.tracks, rec.m3.vehicles)

    if horizon_y is not None and rec.m3.calib_ok and math.isfinite(horizon_y):
        hy = int(round(horizon_y))
        if 0 <= hy < h:
            cv2.line(canvas, (0, hy), (w - 1, hy), (255, 255, 0), 1, cv2.LINE_AA)

    ego = rec.m3.ego_speed
    ego_txt = (
        f"{ego.mps * 3.6:.1f} km/h ({ego.source})"
        if ego.valid and ego.mps is not None
        else f"INVALID ({ego.source})"
    )
    mode_txt = "DET" if deterministic else "LIVE"
    calib_txt = "OK" if rec.m3.calib_ok else "MISMATCH/INVALID"
    d_req_txt = "n/a" if rec.m4.d_required_m is None else f"{rec.m4.d_required_m:.1f}m"
    d_av_txt = "n/a" if rec.m4.d_available_m is None else f"{rec.m4.d_available_m:.1f}m"
    extra = [
        f"Frame: {rec.packet.frame_id} [{mode_txt}]  Road: {road_type}  Calib: {calib_txt}",
        f"Ego: {ego_txt}  Gap req/avail: {d_req_txt} / {d_av_txt}",
        f"M2: {rec.m2.backend} conf={rec.m2.lane_conf:.2f} age={rec.m2.age_frames} synth={rec.m2.synthetic}",
        f"M4: raw={rec.m4.raw.value} final={rec.m4.final.value} conf={rec.m4.confidence:.2f} risk={rec.m4.risk:.2f}",
        f"M5: {rec.led}  link={link_label}  drops={m1_drops}  m2_reused={m2_reused}",
        "Keys: q=quit  space=pause  s=snapshot",
    ]
    font_scale = 0.42 if w < 1000 else 0.52
    draw_text_panel(
        canvas,
        [
            f"FPS: {fps:5.1f}  E2E: {rec.e2e_ms:5.1f} ms",
            *[
                f"{k}: {stage_stats[k].mean_ms:.1f}ms (p95 {stage_stats[k].p95_ms:.1f})"
                for k in ("m1", "m2", "m3", "m4", "e2e")
                if k in stage_stats and stage_stats[k].count > 0
            ],
            *extra,
        ],
        origin=(10, 10),
        font_scale=font_scale,
        padding=6 if w < 1000 else 10,
        line_gap=4 if w < 1000 else 6,
        title="SOVA",
    )

    top_reasons = ", ".join(rec.m4.reasons[:3]) if rec.m4.reasons else "NO_REASONS"
    if rec.m4.final == Decision.SAFE:
        subtitle = f"RECOMMENDATION ONLY - NOT A GUARANTEE | {top_reasons}"
    elif rec.m4.final == Decision.UNSAFE:
        subtitle = f"DO NOT OVERTAKE | {top_reasons}"
    else:
        subtitle = f"DEFAULT / FAIL-SAFE | {top_reasons}"

    draw_state_banner(
        canvas,
        label=rec.m4.final.value,
        color=DECISION_COLORS[rec.m4.final],
        subtitle=subtitle,
        height=62,
    )
    return canvas


def format_profile_table(stats: PipelineStats) -> str:
    """Format a human-readable per-stage latency table and target evaluation."""
    lines = [
        "",
        "SOVA Pipeline Profile Summary",
        "-" * 74,
        f"{'Stage':<12} {'Count':>7} {'Mean (ms)':>11} {'p50 (ms)':>10} {'p95 (ms)':>10} {'Max (ms)':>10}",
        "-" * 74,
    ]
    for stage in ("m1", "m2", "m3", "m4", "m5_send", "e2e"):
        st = stats.stage_stats.get(stage)
        if st is None or st.count == 0:
            continue
        lines.append(
            f"{stage:<12} {st.count:>7d} {st.mean_ms:>11.2f} {st.p50_ms:>10.2f} "
            f"{st.p95_ms:>10.2f} {st.max_ms:>10.2f}"
        )
    lines.append("-" * 74)
    e2e_p95 = stats.stage_stats["e2e"].p95_ms if "e2e" in stats.stage_stats else 0.0
    fps_ok = stats.avg_fps >= TARGET_MIN_FPS
    lat_ok = e2e_p95 < TARGET_MAX_E2E_P95_MS and stats.frames_processed > 0
    top_reasons_str = (
        ", ".join(f"{k}={v}" for k, v in sorted(stats.reason_counts.items(), key=lambda p: -p[1])[:5])
        if stats.reason_counts
        else "none"
    )
    lines.extend(
        [
            f"Mode         : {'deterministic' if stats.deterministic else 'live/parallel'}  "
            f"config_hash={stats.config_hash}",
            f"Frames       : captured={stats.frames_captured}  processed={stats.frames_processed}  "
            f"elapsed={stats.elapsed_s:.2f}s  avg_fps={stats.avg_fps:.2f}",
            f"Drops/Reuse  : m1_dropped={stats.dropped_m1_late}  m1_late_events={stats.m1_late_events}  "
            f"m2_q_dropped={stats.dropped_m2_queue}  m2_reused={stats.m2_reused_frames}  "
            f"m2_stale_fail={stats.m2_stale_failures}",
            f"Decisions    : SAFE={stats.decision_counts.get('SAFE', 0)}  "
            f"UNSAFE={stats.decision_counts.get('UNSAFE', 0)}  "
            f"UNCERTAIN={stats.decision_counts.get('UNCERTAIN', 0)}",
            f"Top reasons  : {top_reasons_str}",
            f"M5 Link      : sent={stats.m5_frames_sent}  acks={stats.m5_acks_received}  "
            f"invalid={stats.m5_invalid_replies}  errors={stats.m5_errors}  "
            f"rtt_p95={stats.m5_rtt_p95_ms:.2f} ms",
            f"Target FPS   : {stats.avg_fps:.2f} / >= {TARGET_MIN_FPS:.1f}  "
            f"[{'PASS' if fps_ok else 'NOT MET'}]",
            f"Target p95   : {e2e_p95:.2f} ms / < {TARGET_MAX_E2E_P95_MS:.1f} ms  "
            f"[{'PASS' if lat_ok else 'NOT MET'}]",
        ]
    )
    if not (fps_ok and lat_ok):
        lines.append(
            "Options      : reduce m1.imgsz (e.g. 480), increase m2.run_every_n or "
            "m2.hybrid.ufld_stride, export YOLOv8n/UFLD to ONNX Runtime."
        )
    if stats.session_dir is not None:
        lines.append(f"Session dir  : {stats.session_dir}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PipelineOrchestrator
# ---------------------------------------------------------------------------


class PipelineOrchestrator:
    """Runs capture -> (M1 || M2) -> M3 -> M4 -> M5 with bounded queues & fail-safes."""

    def __init__(
        self,
        cfg: SovaConfig,
        *,
        m1: Any,
        m2: Any,
        m3: Any,
        m4: Any,
        m5: DriverOutput,
        deterministic: bool = False,
        session_dir: str | Path | None = None,
        record_session: bool = False,
        write_jsonl: bool = True,
        profile_window: int = 2000,
    ) -> None:
        self.cfg = cfg
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.m4 = m4
        self.m5 = m5
        self.deterministic = bool(deterministic)
        self.record_session = bool(record_session)
        self.write_jsonl = bool(write_jsonl) or bool(record_session)
        self.cfg_hash = config_hash(cfg)

        self.session_dir: Path | None = None
        if session_dir is not None:
            self.session_dir = Path(session_dir)
        elif self.write_jsonl:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.session_dir = Path("logs") / "sessions" / stamp

        self.timers = StageTimers(window_size=max(120, int(profile_window)))
        self.fps_meter = FpsMeter(window_size=60)
        self._frame_period_s = 1.0 / max(1.0, float(cfg.pipeline.target_fps))
        self._m2_max_age_frames = int(cfg.m2.max_age_frames)
        self._stale_s = float(cfg.m4.stale_s)
        self._queue_size = int(cfg.pipeline.queue_size)

        # Wrap every module call with safe_stage so unexpected exceptions yield ok=False.
        self._m1_call: Callable[[FramePacket], M1Output] = safe_stage(
            "m1", fallback=_m1_fallback
        )(lambda pkt: self.m1.process(pkt))
        self._m2_call: Callable[[FramePacket], M2Output] = safe_stage(
            "m2",
            fallback=lambda pkt: _m2_fallback(
                pkt,
                backend=str(getattr(self.m2, "active_backend_name", "m2")),
            ),
        )(lambda pkt: self.m2.process(pkt))
        self._m3_call: Callable[[FramePacket, M1Output, M2Output], M3Output] = safe_stage(
            "m3", fallback=_m3_fallback
        )(lambda pkt, o1, o2: self.m3.process(pkt, o1, o2))
        self._m4_call: Callable[..., M4Output] = safe_stage(
            "m4", fallback=_m4_fallback
        )(lambda m3_out, **kw: self.m4.process(m3_out, **kw))

        # Shared thread state (allocated fresh per run()).
        self._stop_event = threading.Event()
        self._capture_done = threading.Event()
        self._m1_done_event = threading.Event()
        self._m2_done_event = threading.Event()
        self._result_cond = threading.Condition()
        self._m2_lock = threading.Lock()
        self._flight_cond = threading.Condition()

        self._in_flight: dict[int, tuple[FramePacket, float]] = {}
        self._m1_results: deque[tuple[int, M1Output, float, float]] = deque(
            maxlen=max(2, self._queue_size)
        )
        self._m1_det_results: dict[int, tuple[M1Output, float]] = {}
        self._m2_results: dict[int, tuple[M2Output, float]] = {}
        self._m2_latest: tuple[M2Output, float] | None = None

        self._frames_captured = 0
        self._frames_processed = 0
        self._dropped_m1_late = 0
        self._m1_late_events = 0
        self._dropped_m2_queue = 0
        self._m2_reused_frames = 0
        self._m2_stale_failures = 0
        self._last_m2_fresh: M2Output | None = None
        self._decision_counts: dict[str, int] = {
            Decision.SAFE.value: 0,
            Decision.UNSAFE.value: 0,
            Decision.UNCERTAIN.value: 0,
        }
        self._reason_counts: Counter[str] = Counter()

    def request_stop(self) -> None:
        self._stop_event.set()
        with self._result_cond:
            self._result_cond.notify_all()
        with self._flight_cond:
            self._flight_cond.notify_all()

    def _evict_in_flight(self, frame_id: int) -> None:
        with self._flight_cond:
            self._in_flight.pop(frame_id, None)
            self._flight_cond.notify_all()

    def _remember_in_flight(self, packet: FramePacket, t_capture: float) -> bool:
        max_keep = max(4, self._queue_size * 2)
        with self._flight_cond:
            if self.deterministic:
                while len(self._in_flight) >= max_keep and not self._stop_event.is_set():
                    self._flight_cond.wait(timeout=0.05)
                if self._stop_event.is_set():
                    return False
            else:
                while len(self._in_flight) >= max_keep:
                    oldest_id = min(self._in_flight.keys())
                    self._in_flight.pop(oldest_id, None)
            self._in_flight[packet.frame_id] = (packet, t_capture)
            return True

    def _pop_in_flight(self, frame_id: int) -> tuple[FramePacket, float] | None:
        with self._flight_cond:
            item = self._in_flight.pop(frame_id, None)
            self._flight_cond.notify_all()
            return item

    def _capture_loop(
        self,
        source: FrameSource,
        m1_in_q: _BoundedQueue,
        m2_in_q: _BoundedQueue,
        *,
        max_frames: int | None,
    ) -> None:
        try:
            while not self._stop_event.is_set():
                if max_frames is not None and self._frames_captured >= max_frames:
                    break
                packet = source.read()
                if packet is None:
                    break
                t_capture = time.monotonic()
                if not self._remember_in_flight(packet, t_capture):
                    break
                self._frames_captured += 1
                item = (packet, t_capture)

                ok1, evicted1 = m1_in_q.put(item, stop_event=self._stop_event)
                if not ok1:
                    if self._stop_event.is_set():
                        break
                    self._dropped_m1_late += 1
                    self._evict_in_flight(packet.frame_id)
                elif evicted1 is not None:
                    self._dropped_m1_late += 1
                    self._evict_in_flight(evicted1[0].frame_id)

                ok2, evicted2 = m2_in_q.put(item, stop_event=self._stop_event)
                if not ok2 and not self._stop_event.is_set():
                    self._dropped_m2_queue += 1
                elif evicted2 is not None:
                    self._dropped_m2_queue += 1
        except Exception:
            logger.exception("Capture thread failed")
        finally:
            m1_in_q.close()
            m2_in_q.close()
            self._capture_done.set()
            with self._result_cond:
                self._result_cond.notify_all()

    def _m1_worker(self, m1_in_q: _BoundedQueue) -> None:
        try:
            while not self._stop_event.is_set():
                item = m1_in_q.get(timeout=0.05)
                if item is None:
                    if self._capture_done.is_set() and not m1_in_q.has_items():
                        break
                    continue
                packet, t_capture = item
                t0 = time.perf_counter()
                out = self._m1_call(packet)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if not isinstance(out, M1Output):
                    out = _m1_fallback(packet)
                t_done = time.monotonic()
                with self._result_cond:
                    if self.deterministic:
                        self._m1_det_results[packet.frame_id] = (out, elapsed_ms)
                    else:
                        if len(self._m1_results) >= self._m1_results.maxlen:
                            dropped = self._m1_results.popleft()
                            self._dropped_m1_late += 1
                            self._evict_in_flight(dropped[0])
                        self._m1_results.append((packet.frame_id, out, elapsed_ms, t_done))
                    self._result_cond.notify_all()
        except Exception:
            logger.exception("M1 worker thread crashed unexpectedly")
        finally:
            self._m1_done_event.set()
            with self._result_cond:
                self._result_cond.notify_all()

    def _m2_worker(self, m2_in_q: _BoundedQueue) -> None:
        try:
            while not self._stop_event.is_set():
                item = m2_in_q.get(timeout=0.05)
                if item is None:
                    if self._capture_done.is_set() and not m2_in_q.has_items():
                        break
                    continue
                packet, _t_capture = item
                t0 = time.perf_counter()
                out = self._m2_call(packet)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if not isinstance(out, M2Output):
                    out = _m2_fallback(
                        packet,
                        backend=str(getattr(self.m2, "active_backend_name", "m2")),
                    )
                with self._result_cond:
                    if self.deterministic:
                        self._m2_results[packet.frame_id] = (out, elapsed_ms)
                    else:
                        # Keep only the latest completed M2 output + small exact-match cache.
                        self._m2_results[packet.frame_id] = (out, elapsed_ms)
                        max_keep = max(4, self._queue_size * 4)
                        while len(self._m2_results) > max_keep:
                            oldest = min(self._m2_results.keys())
                            self._m2_results.pop(oldest, None)
                        self._m2_latest = (out, elapsed_ms)
                    self._result_cond.notify_all()
        except Exception:
            logger.exception("M2 worker thread crashed unexpectedly")
        finally:
            self._m2_done_event.set()
            with self._result_cond:
                self._result_cond.notify_all()

    def _resolve_m2_live(
        self,
        packet: FramePacket,
        deadline: float,
    ) -> tuple[M2Output, float]:
        """Join M2 for ``packet.frame_id`` or reuse last M2 within ``max_age_frames``."""
        with self._result_cond:
            while not self._stop_event.is_set():
                exact = self._m2_results.pop(packet.frame_id, None)
                if exact is not None:
                    m2_out, m2_ms = exact
                    self._last_m2_fresh = m2_out if m2_out.ok else None
                    return m2_out, m2_ms
                remaining = deadline - time.monotonic()
                if remaining <= 0.0 or self._m2_done_event.is_set():
                    break
                self._result_cond.wait(timeout=min(remaining, 0.02))

            # Pick up any newer completed M2 result that arrived while M1 ran.
            if self._m2_latest is not None:
                latest_out, latest_ms = self._m2_latest
                if (
                    self._last_m2_fresh is None
                    or latest_out.frame_id > self._last_m2_fresh.frame_id
                ):
                    if latest_out.ok:
                        self._last_m2_fresh = latest_out
                    else:
                        self._last_m2_fresh = None
                        self._m2_stale_failures += 1
                        return (
                            _m2_fallback(
                                packet,
                                backend=latest_out.backend,
                                age_frames=max(0, packet.frame_id - latest_out.frame_id),
                                ego_ref_x_bottom=latest_out.ego_ref_x_bottom,
                            ),
                            latest_ms,
                        )

        fresh = self._last_m2_fresh
        if fresh is not None and fresh.ok:
            age_frames = max(1, int(packet.frame_id - fresh.frame_id))
            if age_frames <= self._m2_max_age_frames:
                self._m2_reused_frames += 1
                if self._m2_reused_frames == 1 or (self._m2_reused_frames % 10) == 0:
                    logger.warning(
                        "M2 late on frame %d; reusing frame %d (age_frames=%d/%d)",
                        packet.frame_id,
                        fresh.frame_id,
                        age_frames,
                        self._m2_max_age_frames,
                    )
                return (
                    M2Output(
                        frame_id=packet.frame_id,
                        t=packet.t,
                        boundaries=list(fresh.boundaries),
                        regions=list(fresh.regions),
                        ego_region_id=fresh.ego_region_id,
                        lane_conf=fresh.lane_conf,
                        ego_ref_x_bottom=fresh.ego_ref_x_bottom,
                        synthetic=fresh.synthetic,
                        backend=fresh.backend,
                        age_frames=age_frames,
                        latency_ms=0.0,
                        ok=True,
                    ),
                    0.0,
                )
            # Age exceeded config.m2.max_age_frames -> M2 counts as ok=False.
            self._m2_stale_failures += 1
            logger.warning(
                "M2 stale on frame %d (age_frames=%d > max_age_frames=%d); marking ok=False",
                packet.frame_id,
                age_frames,
                self._m2_max_age_frames,
            )
            return (
                _m2_fallback(
                    packet,
                    backend=fresh.backend,
                    age_frames=age_frames,
                    ego_ref_x_bottom=fresh.ego_ref_x_bottom,
                ),
                0.0,
            )

        # No valid M2 result has ever returned.
        self._m2_stale_failures += 1
        age_frames = max(0, int(packet.frame_id))
        logger.warning("M2 unavailable on frame %d; marking ok=False", packet.frame_id)
        return (
            _m2_fallback(
                packet,
                backend=str(getattr(self.m2, "active_backend_name", "m2")),
                age_frames=age_frames,
            ),
            0.0,
        )

    def _run_downstream(
        self,
        packet: FramePacket,
        t_capture: float,
        m1_out: M1Output,
        m1_ms: float,
        m2_out: M2Output,
        m2_ms: float,
    ) -> PipelineFrameRecord:
        t3 = time.perf_counter()
        m3_out = self._m3_call(packet, m1_out, m2_out)
        m3_ms = (time.perf_counter() - t3) * 1000.0
        if not isinstance(m3_out, M3Output):
            m3_out = _m3_fallback(packet, m1_out, m2_out)

        confirmed_ids = {
            tr.track_id
            for tr in m1_out.tracks
            if tr.state == TrackState.confirmed or tr.hits >= int(self.cfg.m3.min_track_hits)
        }
        if self.deterministic:
            now_t = m3_out.t
        else:
            now_t = m3_out.t + max(0.0, time.monotonic() - t_capture)

        t4 = time.perf_counter()
        m4_out = self._m4_call(
            m3_out,
            now_t=now_t,
            lane_conf=m2_out.lane_conf,
            lane_synthetic=m2_out.synthetic,
            m1_ok=m1_out.ok,
            m2_ok=m2_out.ok,
            confirmed_track_ids=confirmed_ids,
        )
        m4_ms = (time.perf_counter() - t4) * 1000.0
        if not isinstance(m4_out, M4Output):
            m4_out = _m4_fallback(m3_out)

        t5 = time.perf_counter()
        led = self.m5.send_decision(m4_out.final)
        m5_send_ms = (time.perf_counter() - t5) * 1000.0
        e2e_ms = max(0.0, (time.monotonic() - t_capture) * 1000.0)

        self.timers.record("m1", m1_ms)
        self.timers.record("m2", m2_ms)
        self.timers.record("m3", m3_ms)
        self.timers.record("m4", m4_ms)
        self.timers.record("m5_send", m5_send_ms)
        self.timers.record("e2e", e2e_ms)
        self.fps_meter.tick()

        self._frames_processed += 1
        self._decision_counts[m4_out.final.value] = (
            self._decision_counts.get(m4_out.final.value, 0) + 1
        )
        for reason in m4_out.reasons:
            self._reason_counts[reason] += 1
        return PipelineFrameRecord(
            packet=packet,
            m1=m1_out,
            m2=m2_out,
            m3=m3_out,
            m4=m4_out,
            m1_ms=m1_ms,
            m2_ms=m2_ms,
            m3_ms=m3_ms,
            m4_ms=m4_ms,
            m5_send_ms=m5_send_ms,
            e2e_ms=e2e_ms,
            led=led.value,
        )

    def run(
        self,
        source: FrameSource,
        *,
        max_frames: int | None = None,
        show: bool = False,
        virtual_display: VirtualLedDisplay | None = None,
        on_frame: Callable[[PipelineFrameRecord, np.ndarray | None], bool | None] | None = None,
        window_name: str = "SOVA Full Pipeline (M1-M5)",
        horizon_y: float | None = None,
    ) -> PipelineStats:
        """Execute the full pipeline until EOF, ``max_frames``, quit key, or Ctrl+C."""
        self._stop_event.clear()
        self._capture_done.clear()
        self._m1_done_event.clear()
        self._m2_done_event.clear()

        drop_policy = self.cfg.pipeline.drop_policy
        m1_in_q = _BoundedQueue(
            self._queue_size, drop_policy=drop_policy, blocking=self.deterministic
        )
        m2_in_q = _BoundedQueue(
            self._queue_size, drop_policy=drop_policy, blocking=self.deterministic
        )

        event_logger: EventLogger | None = None
        video_writer: cv2.VideoWriter | None = None
        if self.session_dir is not None:
            self.session_dir.mkdir(parents=True, exist_ok=True)
            if self.write_jsonl:
                event_logger = EventLogger(self.session_dir / "session.jsonl")

        t_start = time.monotonic()
        cap_thread = threading.Thread(
            target=self._capture_loop,
            args=(source, m1_in_q, m2_in_q),
            kwargs={"max_frames": max_frames},
            name="sova-capture",
            daemon=True,
        )
        m1_thread = threading.Thread(
            target=self._m1_worker,
            args=(m1_in_q,),
            name="sova-m1",
            daemon=True,
        )
        m2_thread = threading.Thread(
            target=self._m2_worker,
            args=(m2_in_q,),
            name="sova-m2",
            daemon=True,
        )

        cap_thread.start()
        m1_thread.start()
        m2_thread.start()

        sim = (
            self.m5.transport.sim
            if isinstance(self.m5.transport, LoopbackTransport)
            else None
        )
        props: SourceProperties | None = None
        try:
            props = source.properties()
        except Exception:
            props = None

        next_det_frame_id = 0
        paused = False
        last_canvas: np.ndarray | None = None
        last_rec: PipelineFrameRecord | None = None

        try:
            while not self._stop_event.is_set():
                if paused and show and last_canvas is not None and last_rec is not None:
                    cv2.imshow(window_name, last_canvas)
                    action, saved = handle_hud_key(
                        cv2.waitKey(30), frame=last_canvas, prefix="sova_run"
                    )
                    if saved is not None:
                        logger.info("Saved snapshot: %s", saved)
                    if action == ACTION_QUIT:
                        self.request_stop()
                        break
                    if action == ACTION_PAUSE:
                        paused = False
                    elif action == ACTION_STEP:
                        pass
                    else:
                        continue

                if self.deterministic:
                    with self._result_cond:
                        while not self._stop_event.is_set():
                            has_m1 = next_det_frame_id in self._m1_det_results
                            has_m2 = next_det_frame_id in self._m2_results
                            if has_m1 and has_m2:
                                m1_out, m1_ms = self._m1_det_results.pop(next_det_frame_id)
                                m2_out, m2_ms = self._m2_results.pop(next_det_frame_id)
                                break
                            if (
                                self._capture_done.is_set()
                                and self._m1_done_event.is_set()
                                and self._m2_done_event.is_set()
                            ):
                                m1_out = None  # type: ignore[assignment]
                                m2_out = None  # type: ignore[assignment]
                                m1_ms = 0.0
                                m2_ms = 0.0
                                break
                            self._result_cond.wait(timeout=0.05)
                    if self._stop_event.is_set() or m1_out is None:
                        break
                    flight = self._pop_in_flight(next_det_frame_id)
                    if flight is None:
                        break
                    packet, t_capture = flight
                    next_det_frame_id += 1
                else:
                    # Live / non-deterministic mode: pop latest completed M1 result.
                    with self._result_cond:
                        while not self._stop_event.is_set() and not self._m1_results:
                            if self._capture_done.is_set() and self._m1_done_event.is_set():
                                break
                            self._result_cond.wait(timeout=0.05)
                        if self._stop_event.is_set() or not self._m1_results:
                            break
                        # If multiple M1 completions queued up, drop older ones.
                        while len(self._m1_results) > 1:
                            stale_item = self._m1_results.popleft()
                            self._dropped_m1_late += 1
                            self._evict_in_flight(stale_item[0])
                        fid, m1_out, m1_ms, t_done = self._m1_results.popleft()

                    flight = self._pop_in_flight(fid)
                    if flight is None:
                        continue
                    packet, t_capture = flight
                    m1_age_s = t_done - t_capture
                    if m1_age_s > self._frame_period_s:
                        self._m1_late_events += 1
                    if m1_age_s > self._stale_s:
                        self._dropped_m1_late += 1
                        logger.warning(
                            "Dropping stale M1 frame %d (age=%.3fs > stale_s=%.3fs)",
                            fid,
                            m1_age_s,
                            self._stale_s,
                        )
                        continue

                    remaining_wait = max(0.0, self._frame_period_s - (time.monotonic() - t_capture))
                    m2_out, m2_ms = self._resolve_m2_live(
                        packet, deadline=time.monotonic() + remaining_wait
                    )

                rec = self._run_downstream(packet, t_capture, m1_out, m1_ms, m2_out, m2_ms)
                last_rec = rec
                m5_snap = self.m5.stats()

                if event_logger is not None:
                    event_logger.write(
                        build_session_record(
                            rec,
                            cfg_hash=self.cfg_hash,
                            deterministic=self.deterministic,
                            m5_snap=m5_snap,
                        )
                    )

                canvas: np.ndarray | None = None
                if show or self.record_session:
                    canvas = render_pipeline_hud(
                        rec,
                        fps=self.fps_meter.fps,
                        stage_stats=self.timers.summary(),
                        horizon_y=horizon_y,
                        link_label=m5_snap.link_label,
                        m1_drops=self._dropped_m1_late,
                        m2_reused=self._m2_reused_frames,
                        deterministic=self.deterministic,
                        road_type=self.cfg.road_type,
                    )
                    last_canvas = canvas

                if self.record_session and self.session_dir is not None and canvas is not None:
                    if video_writer is None:
                        h, w = canvas.shape[:2]
                        out_fps = (
                            props.fps
                            if props is not None and math.isfinite(props.fps) and props.fps > 0
                            else float(self.cfg.pipeline.target_fps)
                        )
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        video_writer = cv2.VideoWriter(
                            str(self.session_dir / "annotated.mp4"),
                            fourcc,
                            float(out_fps),
                            (int(w), int(h)),
                        )
                    if video_writer.isOpened():
                        video_writer.write(canvas)

                if on_frame is not None:
                    keep = on_frame(rec, canvas)
                    if keep is False:
                        self.request_stop()
                        break

                if virtual_display is not None:
                    shown_led = sim.current_led if sim is not None else m5_snap.current_led
                    age_ms = (
                        sim.last_valid_age_ms if sim is not None else m5_snap.last_decision_age_ms
                    )
                    keep_v = virtual_display.show(
                        shown_led,
                        last_cmd_age_ms=age_ms,
                        link_status=m5_snap.link_label,
                        frames_sent=m5_snap.frames_sent,
                        acks_received=m5_snap.acks_received,
                        note=f"M4: {rec.m4.final.value} ({rec.m4.fsm_state})",
                        wait_ms=1,
                    )
                    if not keep_v:
                        self.request_stop()
                        break

                if show and canvas is not None:
                    cv2.imshow(window_name, canvas)
                    action, saved = handle_hud_key(
                        cv2.waitKey(1), frame=canvas, prefix="sova_run"
                    )
                    if saved is not None:
                        logger.info("Saved snapshot: %s", saved)
                    if action == ACTION_QUIT:
                        self.request_stop()
                        break
                    if action == ACTION_PAUSE:
                        paused = True

        except KeyboardInterrupt:
            logger.info("Pipeline interrupted by user.")
            self.request_stop()
        finally:
            self.request_stop()
            m1_in_q.close()
            m2_in_q.close()
            # Bounded joins so hung worker threads never block shutdown indefinitely.
            cap_thread.join(timeout=1.5)
            m1_thread.join(timeout=1.5)
            m2_thread.join(timeout=1.5)
            if event_logger is not None:
                event_logger.flush()
                event_logger.close()
            if video_writer is not None:
                video_writer.release()
            if show:
                try:
                    cv2.destroyWindow(window_name)
                except cv2.error:
                    pass

        elapsed_s = max(1e-9, time.monotonic() - t_start)
        avg_fps = self._frames_processed / elapsed_s
        m5_snap = self.m5.stats()
        stats = PipelineStats(
            frames_captured=self._frames_captured,
            frames_processed=self._frames_processed,
            elapsed_s=elapsed_s,
            avg_fps=avg_fps,
            dropped_m1_late=self._dropped_m1_late,
            m1_late_events=self._m1_late_events,
            dropped_m2_queue=self._dropped_m2_queue,
            m2_reused_frames=self._m2_reused_frames,
            m2_stale_failures=self._m2_stale_failures,
            decision_counts=dict(self._decision_counts),
            reason_counts=dict(self._reason_counts),
            stage_stats=self.timers.summary(),
            m5_frames_sent=m5_snap.frames_sent,
            m5_acks_received=m5_snap.acks_received,
            m5_invalid_replies=m5_snap.invalid_replies,
            m5_errors=m5_snap.errors,
            m5_rtt_p95_ms=m5_snap.ack_rtt_p95_ms,
            session_dir=self.session_dir,
            config_hash=self.cfg_hash,
            deterministic=self.deterministic,
        )
        if self.session_dir is not None:
            meta = {
                "config_hash": self.cfg_hash,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "deterministic": self.deterministic,
                "record_session": self.record_session,
                "source": None
                if props is None
                else {
                    "source_id": props.source_id,
                    "width": props.width,
                    "height": props.height,
                    "fps": props.fps,
                    "frame_count": props.frame_count,
                    "is_live": props.is_live,
                },
                "stats": stats.to_dict(),
            }
            (self.session_dir / "session_meta.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )
        return stats


# ---------------------------------------------------------------------------
# CLI command: python -m sova run ...
# ---------------------------------------------------------------------------


def run_command(
    source_spec: str,
    cfg: SovaConfig,
    *,
    output: str = "virtual",
    show: bool = False,
    record_session: bool = False,
    deterministic: bool = False,
    profile: bool = False,
    max_frames: int | None = None,
    speed: float = 1.0,
    backend: str | None = None,
    calib_path: str | None = None,
    port: str | None = None,
    gps_port: str | None = None,
    ego_speed_file: str | None = None,
    ego_speed_kmh: float | None = None,
    session_dir: str | None = None,
) -> int:
    """CLI handler for ``python -m sova run``."""
    out_kind = output.strip().lower()
    if out_kind == "virtual":
        transport_kind = "loopback"
    elif out_kind in ("serial", "none"):
        transport_kind = out_kind
    else:
        logger.error("Invalid --output %r (expected virtual, serial, or none)", output)
        return 2

    resolved_calib = calib_path if calib_path is not None else cfg.m3.calibration.path
    cam = try_load_camera_model(resolved_calib)
    if cam is None:
        logger.warning(
            "No calibration loaded from %s; M3 will report calib_ok=False (UNCERTAIN).",
            resolved_calib,
        )
    elif cam.source != "chessboard":
        logger.warning(
            "Calibration %s uses lower-accuracy source=%s (%dx%d).",
            resolved_calib,
            cam.source,
            cam.width,
            cam.height,
        )

    ego_ref_provider = (
        (lambda w, h: calibrated_ego_ref_x_bottom(cam, img_width=w, img_height=h))
        if cam is not None
        else None
    )

    # Reduce CPU thread thrashing when M1 (YOLOv8n) and M2 (UFLD-v2) run in parallel on CPU.
    effective_backend = (backend or cfg.m2.backend).strip().lower()
    if effective_backend in ("auto", "hybrid", "ufld") and not deterministic:
        try:
            import torch

            if not torch.cuda.is_available():
                half_cores = max(1, (os.cpu_count() or 2) // 2)
                torch.set_num_threads(half_cores)
                logger.info("CPU parallel mode: capped torch intra-op threads to %d", half_cores)
        except Exception:
            pass

    from sova.m4_decision.rules import assumed_closing_speed, compute_d_required, compute_t_total

    ego_kmh_now = (
        float(ego_speed_kmh)
        if ego_speed_kmh is not None
        else float(cfg.m3.ego_speed.manual_kmh)
    )
    if cfg.m3.ego_speed.mode == "manual" or ego_speed_kmh is not None:
        t_tot = compute_t_total(cfg.m4)
        v_ass = assumed_closing_speed(ego_kmh_now / 3.6, cfg.m4)
        d_req_ass = compute_d_required(v_ass, t_tot, cfg.m4)
        if d_req_ass > float(cfg.m4.perception_range_m):
            logger.warning(
                "At ego=%.1f km/h + assumed oncoming=%.1f km/h, d_required=%.1fm > "
                "m4.perception_range_m=%.1fm; clear roads will stay UNCERTAIN (RANGE_INSUFFICIENT).",
                ego_kmh_now,
                cfg.m4.assumed_oncoming_kmh,
                d_req_ass,
                cfg.m4.perception_range_m,
            )

    transport: Transport = create_transport(
        transport_kind,
        port=port if port is not None else cfg.m5.port,
        baud=cfg.m5.baud,
        esp32_timeout_ms=cfg.m5.esp32_timeout_ms,
    )
    virtual_display = (
        VirtualLedDisplay(headless=not show) if out_kind == "virtual" else None
    )
    m1 = VehiclePerception(cfg, warmup=True)
    m2 = LaneUnderstanding(cfg, backend_override=backend, ego_ref_provider=ego_ref_provider)
    m3 = SpatialEstimation(
        cfg,
        camera_model=cam,
        gps_port_override=gps_port,
        ego_speed_file_override=ego_speed_file,
        manual_kmh_override=ego_speed_kmh,
    )
    m4 = OvertakingDecision(cfg)
    m5 = DriverOutput(cfg, transport=transport, auto_start=True)

    mode = "deterministic" if deterministic else "realtime"
    src = create_source(source_spec, cfg, mode=mode, speed=speed)

    orchestrator = PipelineOrchestrator(
        cfg,
        m1=m1,
        m2=m2,
        m3=m3,
        m4=m4,
        m5=m5,
        deterministic=deterministic,
        session_dir=session_dir,
        record_session=record_session,
        write_jsonl=True,
    )

    horizon_y = cam.horizon_y if cam is not None else None
    try:
        with src:
            try:
                props = src.properties()
                if cam is not None and not cam.matches_size(props.width, props.height):
                    logger.warning(
                        "Calibration resolution mismatch: video is %dx%d but %s is %dx%d. "
                        "M3 will report calib_ok=False (UNCERTAIN / CALIB_INVALID). "
                        "Pass --calib <matching_calibration.yaml>.",
                        props.width,
                        props.height,
                        resolved_calib,
                        cam.width,
                        cam.height,
                    )
            except Exception:
                pass
            stats = orchestrator.run(
                src,
                max_frames=max_frames,
                show=show,
                virtual_display=virtual_display,
                horizon_y=horizon_y,
            )
    finally:
        m5.close(send_white=True)
        if virtual_display is not None:
            virtual_display.close()
        m3.close()
        m2.close()
        transport.close()

    if profile:
        print(format_profile_table(stats))
    else:
        print(
            f"SOVA run complete: frames={stats.frames_processed} "
            f"avg_fps={stats.avg_fps:.2f} "
            f"SAFE={stats.decision_counts.get('SAFE', 0)} "
            f"UNSAFE={stats.decision_counts.get('UNSAFE', 0)} "
            f"UNCERTAIN={stats.decision_counts.get('UNCERTAIN', 0)} "
            f"session={stats.session_dir}"
        )
    return 0
