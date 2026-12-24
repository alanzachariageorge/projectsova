"""Day 13 integration tests for the full M1-M5 pipeline orchestrator."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from sova.config import ConfigError, config_hash, load_config
from sova.io.sources import FileSource, FrameSource, SourceProperties
from sova.m4_decision.module import OvertakingDecision
from sova.m5_output.esp32_sim import ESP32Sim
from sova.m5_output.module import DriverOutput
from sova.m5_output.transport import LoopbackTransport
from sova.pipeline.orchestrator import PipelineOrchestrator, format_profile_table
from sova.types import (
    Decision,
    EgoSpeed,
    FramePacket,
    LaneBoundary,
    LaneRegion,
    Led,
    M1Output,
    M2Output,
    M3Output,
    SceneSummary,
)


def _write_synthetic_video(path: Path, n_frames: int = 12, size: tuple[int, int] = (320, 240)) -> Path:
    w, h = size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (w, h))
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((h, w, 3), (i * 18) % 256, dtype=np.uint8)
        cv2.putText(frame, f"f={i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return path


def _clear_m1(packet: FramePacket) -> M1Output:
    return M1Output(
        frame_id=packet.frame_id,
        t=packet.t,
        tracks=[],
        n_detections=0,
        latency_ms=1.0,
        ok=True,
    )


def _clear_m2(packet: FramePacket, *, ok: bool = True, lane_conf: float = 0.90) -> M2Output:
    h, w = packet.image.shape[:2]
    b0 = LaneBoundary(
        idx=0,
        points=np.array([[w * 0.3, h * 0.4], [w * 0.2, h - 1]], dtype=np.float64),
        poly=(0.0, 0.0, w * 0.25),
        conf=0.9,
        synthetic=False,
    )
    b1 = LaneBoundary(
        idx=1,
        points=np.array([[w * 0.7, h * 0.4], [w * 0.8, h - 1]], dtype=np.float64),
        poly=(0.0, 0.0, w * 0.75),
        conf=0.9,
        synthetic=False,
    )
    reg = LaneRegion(
        region_id=0,
        polygon=np.array([[w * 0.3, h * 0.4], [w * 0.7, h * 0.4], [w * 0.8, h - 1], [w * 0.2, h - 1]]),
        left_boundary=0,
        right_boundary=1,
        role="EGO",
    )
    return M2Output(
        frame_id=packet.frame_id,
        t=packet.t,
        boundaries=[b0, b1],
        regions=[reg],
        ego_region_id=0,
        lane_conf=lane_conf,
        ego_ref_x_bottom=float((w - 1) / 2.0),
        synthetic=False,
        backend="stub",
        age_frames=0,
        latency_ms=1.0,
        ok=ok,
    )


def _clear_m3(packet: FramePacket, m1: M1Output, m2: M2Output) -> M3Output:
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
        ego_speed=EgoSpeed(mps=5.0, t=packet.t, source="manual", valid=True),
        calib_ok=True,
        image_quality=1.0,
        latency_ms=0.5,
        ok=True,
    )


class _StubM1:
    def __init__(self, fn=None) -> None:
        self._fn = fn or _clear_m1

    def process(self, packet: FramePacket) -> M1Output:
        return self._fn(packet)


class _StubM2:
    active_backend_name = "stub"

    def __init__(self, fn=None) -> None:
        self._fn = fn or _clear_m2

    def process(self, packet: FramePacket) -> M2Output:
        return self._fn(packet)


class _StubM3:
    def __init__(self, fn=None) -> None:
        self._fn = fn or _clear_m3

    def process(self, packet: FramePacket, m1: M1Output, m2: M2Output) -> M3Output:
        return self._fn(packet, m1, m2)


class _RaisingM4:
    def process(self, m3: M3Output, **kwargs: Any):
        del m3, kwargs
        raise RuntimeError("forced M4 failure")


class _PacedMemorySource(FrameSource):
    """Yields frames at a fixed interval, optionally stalling after N frames."""

    def __init__(
        self,
        *,
        n_frames: int,
        period_s: float = 0.03,
        stall_after: int | None = None,
        stall_s: float = 0.0,
        size: tuple[int, int] = (320, 240),
    ) -> None:
        self._n_frames = n_frames
        self._period_s = period_s
        self._stall_after = stall_after
        self._stall_s = stall_s
        self._w, self._h = size
        self._idx = 0
        self._img = np.zeros((self._h, self._w, 3), dtype=np.uint8)
        self._closed = threading.Event()

    def open(self) -> None:
        self._idx = 0
        self._closed.clear()

    def read(self) -> FramePacket | None:
        if self._closed.is_set() or self._idx >= self._n_frames:
            return None
        if self._stall_after is not None and self._idx == self._stall_after:
            self._closed.wait(timeout=self._stall_s)
            return None
        if self._idx > 0:
            self._closed.wait(timeout=self._period_s)
        pkt = FramePacket(
            frame_id=self._idx,
            t=time.monotonic(),
            image=self._img,
            source_id="mem",
        )
        self._idx += 1
        return pkt

    def close(self) -> None:
        self._closed.set()

    def properties(self) -> SourceProperties:
        return SourceProperties(
            width=self._w,
            height=self._h,
            fps=1.0 / max(1e-3, self._period_s),
            frame_count=self._n_frames,
            is_live=True,
            source_id="mem",
            backend="memory",
        )


def _make_loopback_m5(cfg) -> tuple[DriverOutput, ESP32Sim, LoopbackTransport]:
    sim = ESP32Sim(timeout_ms=cfg.m5.esp32_timeout_ms)
    transport = LoopbackTransport(sim=sim, timeout_ms=cfg.m5.esp32_timeout_ms)
    m5 = DriverOutput(cfg, transport=transport, auto_start=True)
    return m5, sim, transport


def test_config_rejects_negative_max_age_frames() -> None:
    with pytest.raises(ConfigError, match="m2.max_age_frames"):
        load_config(overrides=["m2.max_age_frames=-1"])


def test_deterministic_one_decision_per_frame_and_session_log(tmp_path: Path) -> None:
    video = _write_synthetic_video(tmp_path / "syn.mp4", n_frames=12)
    sess_dir = tmp_path / "sess"
    cfg = load_config(
        overrides=[
            "m4.perception_range_m=220.0",
            "m4.fsm.n_to_safe=2",
            "m4.fsm.min_dwell_safe_s=0.0",
            "m5.transport=loopback",
        ]
    )
    m5, sim, transport = _make_loopback_m5(cfg)
    recorded_ids: list[int] = []
    try:
        orch = PipelineOrchestrator(
            cfg,
            m1=_StubM1(),
            m2=_StubM2(),
            m3=_StubM3(),
            m4=OvertakingDecision(cfg),
            m5=m5,
            deterministic=True,
            session_dir=sess_dir,
            record_session=True,
        )
        with FileSource(video, mode="deterministic") as src:
            stats = orch.run(
                src,
                on_frame=lambda rec, _c: recorded_ids.append(rec.packet.frame_id) or True,
            )
        time.sleep(0.05)
    finally:
        m5.close(send_white=True)
        transport.close()

    assert stats.frames_captured == 12
    assert stats.frames_processed == 12
    assert recorded_ids == list(range(12))
    assert stats.dropped_m1_late == 0
    assert (sess_dir / "annotated.mp4").is_file()
    assert (sess_dir / "annotated.mp4").stat().st_size > 0
    assert (sess_dir / "session_meta.json").is_file()

    lines = (sess_dir / "session.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 12
    first = json.loads(lines[0])
    assert first["config_hash"] == config_hash(cfg)
    assert first["frame_id"] == 0
    assert {"m1", "m2", "m3", "m4", "m5", "timing"}.issubset(first.keys())
    assert "final" in first["m4"] and "reasons" in first["m4"]
    assert stats.m5_frames_sent >= 1
    assert sim.valid_frames >= 1

    table = format_profile_table(stats)
    assert "SOVA Pipeline Profile Summary" in table
    assert "e2e" in table
    assert "Target FPS" in table
    assert "Target p95" in table


def test_m1_and_m2_run_in_parallel_threads(tmp_path: Path) -> None:
    video = _write_synthetic_video(tmp_path / "par.mp4", n_frames=3)
    cfg = load_config(overrides=["m5.transport=loopback"])
    barrier = threading.Barrier(2, timeout=2.0)
    thread_ids: dict[str, int] = {}

    def m1_fn(pkt: FramePacket) -> M1Output:
        thread_ids["m1"] = threading.get_ident()
        if pkt.frame_id == 0:
            barrier.wait()
        return _clear_m1(pkt)

    def m2_fn(pkt: FramePacket) -> M2Output:
        thread_ids["m2"] = threading.get_ident()
        if pkt.frame_id == 0:
            barrier.wait()
        return _clear_m2(pkt)

    m5, _sim, transport = _make_loopback_m5(cfg)
    try:
        orch = PipelineOrchestrator(
            cfg,
            m1=_StubM1(m1_fn),
            m2=_StubM2(m2_fn),
            m3=_StubM3(),
            m4=OvertakingDecision(cfg),
            m5=m5,
            deterministic=True,
            session_dir=tmp_path / "sess",
        )
        with FileSource(video, mode="deterministic") as src:
            stats = orch.run(src)
    finally:
        m5.close(send_white=True)
        transport.close()

    assert stats.frames_processed == 3
    assert thread_ids["m1"] != thread_ids["m2"]


@pytest.mark.parametrize("failing_stage", ["m1", "m2", "m3", "m4"])
def test_forced_stage_exception_yields_white(tmp_path: Path, failing_stage: str) -> None:
    video = _write_synthetic_video(tmp_path / "err.mp4", n_frames=6)
    cfg = load_config(
        overrides=[
            "m4.perception_range_m=220.0",
            "m4.fsm.n_to_safe=1",
            "m4.fsm.min_dwell_safe_s=0.0",
            "m5.transport=loopback",
        ]
    )

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(f"boom in {failing_stage}")

    m1 = _StubM1(_boom if failing_stage == "m1" else None)
    m2 = _StubM2(_boom if failing_stage == "m2" else None)
    m3 = _StubM3(_boom if failing_stage == "m3" else None)
    m4: Any = _RaisingM4() if failing_stage == "m4" else OvertakingDecision(cfg)

    m5, sim, transport = _make_loopback_m5(cfg)
    decisions: list[Decision] = []
    try:
        orch = PipelineOrchestrator(
            cfg,
            m1=m1,
            m2=m2,
            m3=m3,
            m4=m4,
            m5=m5,
            deterministic=True,
            session_dir=tmp_path / f"sess_{failing_stage}",
        )
        with FileSource(video, mode="deterministic") as src:
            stats = orch.run(src, on_frame=lambda rec, _c: decisions.append(rec.m4.final) or True)
        time.sleep(0.15)
        led_after = sim.current_led
        m5_led = m5.current_led
    finally:
        m5.close(send_white=True)
        transport.close()

    assert stats.frames_processed == 6
    assert all(d == Decision.UNCERTAIN for d in decisions)
    assert stats.decision_counts["SAFE"] == 0
    assert m5_led == Led.WHITE
    assert led_after == Led.WHITE


def test_source_stall_reverts_to_white(tmp_path: Path) -> None:
    cfg = load_config(
        overrides=[
            "m4.perception_range_m=220.0",
            "m4.stale_s=0.18",
            "m4.fsm.n_to_safe=1",
            "m4.fsm.min_dwell_safe_s=0.0",
            "m5.heartbeat_hz=20",
            "m5.esp32_timeout_ms=500",
            "m5.transport=loopback",
        ]
    )
    m5, sim, transport = _make_loopback_m5(cfg)
    seen_green = False

    def _on_frame(rec, _canvas):
        nonlocal seen_green
        if rec.m4.final == Decision.SAFE:
            seen_green = True
        return True

    # Feed 6 clear frames at 30 ms -> reaches SAFE/GREEN, then stall for 0.45 s (> stale_s).
    src = _PacedMemorySource(n_frames=8, period_s=0.03, stall_after=6, stall_s=0.45)
    try:
        orch = PipelineOrchestrator(
            cfg,
            m1=_StubM1(),
            m2=_StubM2(),
            m3=_StubM3(),
            m4=OvertakingDecision(cfg),
            m5=m5,
            deterministic=False,
            session_dir=tmp_path / "sess_stall",
        )
        with src:
            stats = orch.run(src, on_frame=_on_frame)
        assert seen_green, "Expected GREEN before source stall so reversion to WHITE is non-vacuous"
        assert m5.current_led == Led.WHITE
        assert sim.current_led == Led.WHITE
        assert stats.frames_processed == 6
    finally:
        m5.close(send_white=True)
        transport.close()


def test_m2_never_returns_yields_white_after_max_age_frames(tmp_path: Path) -> None:
    cfg = load_config(
        overrides=[
            "m2.max_age_frames=3",
            "m4.perception_range_m=220.0",
            "m4.fsm.n_to_safe=1",
            "m4.fsm.min_dwell_safe_s=0.0",
            "m5.heartbeat_hz=20",
            "m5.transport=loopback",
            "pipeline.target_fps=30",
        ]
    )
    release_m2 = threading.Event()

    def _m2_hang_after_first(pkt: FramePacket) -> M2Output:
        if pkt.frame_id == 0:
            return _clear_m2(pkt)
        release_m2.wait(timeout=5.0)
        return _clear_m2(pkt)

    m5, sim, transport = _make_loopback_m5(cfg)
    recs: list[tuple[int, bool, int, Decision]] = []

    src = _PacedMemorySource(n_frames=10, period_s=0.04)
    try:
        orch = PipelineOrchestrator(
            cfg,
            m1=_StubM1(),
            m2=_StubM2(_m2_hang_after_first),
            m3=_StubM3(),
            m4=OvertakingDecision(cfg),
            m5=m5,
            deterministic=False,
            session_dir=tmp_path / "sess_m2_hang",
        )
        with src:
            stats = orch.run(
                src,
                on_frame=lambda rec, _c: recs.append(
                    (rec.packet.frame_id, rec.m2.ok, rec.m2.age_frames, rec.m4.final)
                )
                or True,
            )
        time.sleep(0.12)
        led_end = sim.current_led
        m5_end = m5.current_led
    finally:
        release_m2.set()
        m5.close(send_white=True)
        transport.close()

    assert stats.m2_stale_failures >= 1
    assert any((not ok and age > 3 and dec == Decision.UNCERTAIN) for _fid, ok, age, dec in recs)
    assert recs[-1][3] == Decision.UNCERTAIN
    assert m5_end == Led.WHITE
    assert led_end == Led.WHITE


def test_m2_hangs_from_frame_zero_is_always_white(tmp_path: Path) -> None:
    cfg = load_config(
        overrides=[
            "m2.max_age_frames=2",
            "m4.perception_range_m=220.0",
            "m4.fsm.n_to_safe=1",
            "m4.fsm.min_dwell_safe_s=0.0",
            "m5.heartbeat_hz=20",
            "m5.transport=loopback",
            "pipeline.target_fps=30",
        ]
    )
    release_m2 = threading.Event()

    def _m2_hang_forever(pkt: FramePacket) -> M2Output:
        release_m2.wait(timeout=5.0)
        return _clear_m2(pkt)

    m5, sim, transport = _make_loopback_m5(cfg)
    decisions: list[Decision] = []
    src = _PacedMemorySource(n_frames=6, period_s=0.04)
    try:
        orch = PipelineOrchestrator(
            cfg,
            m1=_StubM1(),
            m2=_StubM2(_m2_hang_forever),
            m3=_StubM3(),
            m4=OvertakingDecision(cfg),
            m5=m5,
            deterministic=False,
            session_dir=tmp_path / "sess_m2_never",
        )
        with src:
            stats = orch.run(src, on_frame=lambda rec, _c: decisions.append(rec.m4.final) or True)
        time.sleep(0.12)
        led_end = sim.current_led
    finally:
        release_m2.set()
        m5.close(send_white=True)
        transport.close()

    assert stats.frames_processed >= 1
    assert stats.decision_counts["SAFE"] == 0
    assert all(d == Decision.UNCERTAIN for d in decisions)
    assert stats.m2_stale_failures >= 1
    assert led_end == Led.WHITE


def test_m1_late_drops_stale_frame_and_reverts_to_white(tmp_path: Path) -> None:
    cfg = load_config(
        overrides=[
            "m4.perception_range_m=220.0",
            "m4.stale_s=0.15",
            "m4.fsm.n_to_safe=1",
            "m4.fsm.min_dwell_safe_s=0.0",
            "m5.heartbeat_hz=20",
            "m5.transport=loopback",
            "pipeline.target_fps=30",
        ]
    )

    def _m1_slow_after_first(pkt: FramePacket) -> M1Output:
        if pkt.frame_id >= 3:
            time.sleep(0.22)  # exceeds both frame_period_s (33 ms) and m4.stale_s (150 ms)
        return _clear_m1(pkt)

    m5, sim, transport = _make_loopback_m5(cfg)
    src = _PacedMemorySource(n_frames=6, period_s=0.02)
    try:
        orch = PipelineOrchestrator(
            cfg,
            m1=_StubM1(_m1_slow_after_first),
            m2=_StubM2(),
            m3=_StubM3(),
            m4=OvertakingDecision(cfg),
            m5=m5,
            deterministic=False,
            session_dir=tmp_path / "sess_m1_late",
        )
        with src:
            stats = orch.run(src)
        time.sleep(0.05)
        led_end = sim.current_led
        m5_end = m5.current_led
    finally:
        m5.close(send_white=True)
        transport.close()

    assert stats.m1_late_events >= 1
    assert stats.dropped_m1_late >= 1
    assert m5_end == Led.WHITE
    assert led_end == Led.WHITE
