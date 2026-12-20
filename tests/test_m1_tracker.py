"""Tests for M1 ByteTrack tracking, VehiclePerception module, and m1_stats."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from sova.config import load_config
from sova.m1_perception.module import VehiclePerception, draw_tracks, m1_run_command
from sova.m1_perception.tracker import VehicleTracker, load_bytetrack_args
from sova.types import Detection, FramePacket, TrackState

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from m1_stats import compute_m1_stats, format_report  # noqa: E402


def _make_packet(frame_id: int, t: float, width: int = 1280, height: int = 720) -> FramePacket:
    return FramePacket(
        frame_id=frame_id,
        t=t,
        image=np.zeros((height, width, 3), dtype=np.uint8),
        source_id="synthetic",
    )


def _det(
    x1: float,
    y1: float,
    w: float = 80.0,
    h: float = 60.0,
    *,
    cls_id: int = 2,
    cls_name: str = "car",
    conf: float = 0.85,
) -> Detection:
    return Detection(cls_id=cls_id, cls_name=cls_name, conf=conf, xyxy=(x1, y1, x1 + w, y1 + h))


def test_bytetrack_yaml_overrides_from_config() -> None:
    cfg = load_config(
        overrides=[
            "m1.conf=0.45",
            "m1.tracker.track_buffer=42",
            "m1.tracker.match_thresh=0.72",
        ]
    )
    args = load_bytetrack_args(cfg.m1)
    assert args.track_high_thresh == 0.45
    assert args.new_track_thresh == 0.45
    assert args.track_buffer == 42
    assert args.match_thresh == 0.72
    assert args.track_low_thresh == 0.1
    assert args.fuse_score is True


def test_id_persists_through_5_frame_gap() -> None:
    cfg = load_config()
    tracker = VehicleTracker(
        cfg.m1,
        recent_lost_window_s=cfg.m3.recent_lost_window_s,
        min_track_hits=cfg.m3.min_track_hits,
    )

    dt = 1.0 / 30.0
    x = 200.0
    vx = 4.0
    seen_id: int | None = None

    # Build up a confirmed track over 10 frames.
    for i in range(10):
        tracks = tracker.update([_det(x, 300.0)], _make_packet(i, i * dt))
        assert len(tracks) == 1
        tr = tracks[0]
        if seen_id is None:
            seen_id = tr.track_id
        else:
            assert tr.track_id == seen_id
        assert tr.time_since_update == 0
        expected_bc = (x + 40.0, 360.0)
        assert abs(tr.bottom_center[0] - expected_bc[0]) < 15.0
        assert abs(tr.bottom_center[1] - expected_bc[1]) < 15.0
        x += vx

    assert seen_id is not None
    assert tracks[0].state == TrackState.confirmed

    # 5-frame detection dropout: track remains emitted with state=lost.
    for i in range(10, 15):
        tracks = tracker.update([], _make_packet(i, i * dt))
        lost = [tr for tr in tracks if tr.track_id == seen_id]
        assert len(lost) == 1
        assert lost[0].state == TrackState.lost
        assert lost[0].time_since_update == (i - 9)
        assert len(lost[0].history) == 10  # no synthetic history points added while lost
        x += vx

    # Reappear at predicted position: same ID must persist.
    tracks = tracker.update([_det(x, 300.0)], _make_packet(15, 15 * dt))
    matched = [tr for tr in tracks if tr.track_id == seen_id]
    assert len(matched) == 1
    assert matched[0].state == TrackState.confirmed
    assert matched[0].time_since_update == 0
    assert matched[0].hits == 11


def test_two_crossing_boxes_keep_distinct_ids() -> None:
    cfg = load_config()
    tracker = VehicleTracker(
        cfg.m1,
        recent_lost_window_s=cfg.m3.recent_lost_window_s,
        min_track_hits=3,
    )
    dt = 1.0 / 30.0

    # Box A moves left->right; Box B moves right->left and crosses A around frame 15.
    # Slightly different heights/vertical offset mirror two lanes crossing cleanly.
    id_a: int | None = None
    id_b: int | None = None
    for i in range(30):
        ax = 200.0 + i * 14.0
        bx = 620.0 - i * 14.0
        dets = [_det(ax, 300.0, 70.0, 50.0, cls_name="car"), _det(bx, 340.0, 100.0, 80.0, cls_id=7, cls_name="truck")]
        tracks = tracker.update(dets, _make_packet(i, i * dt))
        active = [tr for tr in tracks if tr.state != TrackState.lost]
        assert len(active) == 2

        if id_a is None or id_b is None:
            by_cls = {tr.cls_name: tr.track_id for tr in active}
            id_a = by_cls["car"]
            id_b = by_cls["truck"]
            assert id_a != id_b
        else:
            ids = {tr.track_id for tr in active}
            assert ids == {id_a, id_b}

    assert id_a is not None and id_b is not None and id_a != id_b


def test_lost_tracks_expire_after_recent_lost_window() -> None:
    cfg = load_config(overrides=["m3.recent_lost_window_s=0.5", "m1.tracker.track_buffer=30"])
    tracker = VehicleTracker(
        cfg.m1,
        recent_lost_window_s=cfg.m3.recent_lost_window_s,
        min_track_hits=3,
    )
    dt = 0.1
    for i in range(5):
        tracks = tracker.update([_det(300.0 + i * 2.0, 300.0)], _make_packet(i, i * dt))
        assert len(tracks) == 1
    tid = tracks[0].track_id

    # Immediately lost (dt = 0.1..0.5 s): still emitted as lost.
    for i in range(5, 10):
        tracks = tracker.update([], _make_packet(i, i * dt))
        assert any(tr.track_id == tid and tr.state == TrackState.lost for tr in tracks)

    # Past recent_lost_window_s (last_seen_t=0.4, now=1.0 -> 0.6 > 0.5): expired from output.
    tracks = tracker.update([], _make_packet(10, 1.0))
    assert all(tr.track_id != tid for tr in tracks)

    # Also test expiry after ByteTrack removes the track (short track_buffer=2, longer window=0.5).
    cfg2 = load_config(overrides=["m3.recent_lost_window_s=0.5", "m1.tracker.track_buffer=2"])
    tracker2 = VehicleTracker(
        cfg2.m1,
        recent_lost_window_s=cfg2.m3.recent_lost_window_s,
        min_track_hits=2,
    )
    for i in range(3):
        tracker2.update([_det(300.0, 300.0)], _make_packet(i, i * 0.1))
    # t=0.6 -> 0.4 s since last_seen_t=0.2 (still inside 0.5 s window even though track_buffer=2 elapsed).
    tracks2 = tracker2.update([], _make_packet(6, 0.6))
    assert len(tracks2) == 1 and tracks2[0].state == TrackState.lost
    # t=0.8 -> 0.6 s > 0.5 s: expired and cleaned up.
    tracks2_exp = tracker2.update([], _make_packet(8, 0.8))
    assert tracks2_exp == []


def test_history_length_is_capped() -> None:
    cfg = load_config(overrides=["m1.history_len=8"])
    tracker = VehicleTracker(
        cfg.m1,
        recent_lost_window_s=cfg.m3.recent_lost_window_s,
        min_track_hits=3,
    )
    for i in range(25):
        tracks = tracker.update([_det(100.0 + i * 3.0, 250.0)], _make_packet(i, i * 0.05))
    assert len(tracks) == 1
    hist = tracks[0].history
    assert len(hist) == 8
    # Oldest-first ordering preserved.
    ts = [item[0] for item in hist]
    assert ts == sorted(ts)
    assert abs(ts[-1] - 24 * 0.05) < 1e-9
    assert abs(ts[0] - 17 * 0.05) < 1e-9


def test_low_conf_filtering_default_vs_enabled() -> None:
    low_det = _det(300.0, 300.0, conf=0.20)
    high_det = _det(300.0, 300.0, conf=0.80)

    # Default use_low_conf=False: detections below m1.conf (0.40) are discarded before ByteTrack.
    cfg_default = load_config()
    tracker_default = VehicleTracker(cfg_default.m1, recent_lost_window_s=1.0, min_track_hits=2)
    tracker_default.update([high_det], _make_packet(0, 0.0))
    tracks = tracker_default.update([low_det], _make_packet(1, 0.1))
    assert len(tracks) == 1
    assert tracks[0].state == TrackState.lost

    # Experimental use_low_conf=True: ByteTrack second association matches the low-conf box.
    cfg_low = load_config(overrides=["m1.tracker.use_low_conf=true"])
    tracker_low = VehicleTracker(cfg_low.m1, recent_lost_window_s=1.0, min_track_hits=2)
    tracker_low.update([high_det], _make_packet(0, 0.0))
    tracks_low = tracker_low.update([low_det], _make_packet(1, 0.1))
    assert len(tracks_low) == 1
    assert tracks_low[0].state != TrackState.lost
    assert tracks_low[0].time_since_update == 0


def test_vehicle_perception_catches_exceptions_and_returns_ok_false() -> None:
    cfg = load_config()

    class _ExplodingDetector:
        class_id_to_name = {2: "car"}
        last_far_roi_rect = None

        def detect(self, image: np.ndarray, *, conf_override: float | None = None) -> list[Detection]:
            raise RuntimeError("boom")

    m1 = VehiclePerception(cfg, detector=_ExplodingDetector())  # type: ignore[arg-type]
    pkt = _make_packet(7, 1.25)
    out = m1.process(pkt)
    assert out.ok is False
    assert out.frame_id == 7
    assert out.t == 1.25
    assert out.tracks == []
    assert out.n_detections == 0
    assert out.latency_ms >= 0.0


def test_draw_tracks_and_m1_stats() -> None:
    cfg = load_config()
    tracker = VehicleTracker(cfg.m1, recent_lost_window_s=1.0, min_track_hits=2)
    records = []
    for i in range(10):
        dets = [_det(100.0 + i * 5.0, 200.0)]
        if i == 0:
            dets.append(_det(600.0, 220.0))  # 1-frame transient track
        pkt = _make_packet(i, i * 0.5)
        tracks = tracker.update(dets, pkt)
        canvas = pkt.image.copy()
        draw_tracks(canvas, tracks)
        assert canvas.shape == pkt.image.shape
        records.append(
            {
                "frame_id": i,
                "t": i * 0.5,
                "n_detections": len(dets),
                "ok": True,
                "tracks": [tr.to_dict() for tr in tracks],
            }
        )

    stats = compute_m1_stats(records, short_frames=5)
    assert stats["n_frames"] == 10
    assert stats["unique_tracks"] == 2
    assert stats["very_short_tracks"] == 1
    assert abs(stats["tracks_per_minute"] - (2 / (4.5 / 60.0))) < 1e-6
    report = format_report(Path("logs/m1_test.jsonl"), stats)
    assert "fragmentation proxy" in report.lower()
    assert "day 16" in report.lower()


def test_m1_run_writes_jsonl_using_synthetic_video(tmp_path: Path, monkeypatch) -> None:
    import cv2

    video_path = tmp_path / "synth.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for i in range(5):
        writer.write(np.full((240, 320, 3), i * 30, dtype=np.uint8))
    writer.release()

    class _StubDetector:
        class_id_to_name = {2: "car"}
        last_far_roi_rect = None

        def __init__(self, *args, **kwargs) -> None:
            pass

        def detect(self, image: np.ndarray, *, conf_override: float | None = None) -> list[Detection]:
            return [_det(80.0, 100.0, 60.0, 40.0)]

    monkeypatch.setattr("sova.m1_perception.module.VehicleDetector", _StubDetector)
    out_jsonl = tmp_path / "m1_out.jsonl"
    cfg = replace(load_config())
    rc = m1_run_command(video_path.as_posix(), out_jsonl, cfg, show=False, deterministic=True)
    assert rc == 0
    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 5
    assert all(row["ok"] is True for row in lines)
    assert all(len(row["tracks"]) == 1 for row in lines)
