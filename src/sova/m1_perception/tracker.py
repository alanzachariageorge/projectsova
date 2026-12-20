"""M1 vehicle tracker wrapping Ultralytics BYTETracker with SOVA track metadata."""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import yaml
from ultralytics.trackers.basetrack import TrackState as BTState
from ultralytics.trackers.byte_tracker import BYTETracker

from sova.config import M1Config
from sova.m1_perception.detector import clip_xyxy
from sova.types import Detection, FramePacket, Track, TrackState

logger = logging.getLogger("sova.m1_perception.tracker")


def default_bytetrack_yaml_path() -> Path:
    """Return the path to configs/bytetrack.yaml relative to the repository root."""
    return Path(__file__).resolve().parents[3] / "configs" / "bytetrack.yaml"


def load_bytetrack_args(
    m1_config: M1Config,
    bytetrack_yaml: str | Path | None = None,
) -> SimpleNamespace:
    """Load configs/bytetrack.yaml and apply config.m1 / config.m1.tracker overrides."""
    yaml_path = Path(bytetrack_yaml) if bytetrack_yaml is not None else default_bytetrack_yaml_path()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"ByteTrack config not found: {yaml_path}")

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in ByteTrack config {yaml_path}")

    track_low_thresh = float(raw.get("track_low_thresh", 0.1))
    fuse_score = bool(raw.get("fuse_score", True))
    tracker_type = str(raw.get("tracker_type", "bytetrack"))

    if not math.isfinite(track_low_thresh) or not (0.0 <= track_low_thresh <= 1.0):
        raise ValueError(f"track_low_thresh must be in [0, 1], got {track_low_thresh}")

    # Report design: discard detections below config.m1.conf before first-stage tracking.
    high_thresh = float(m1_config.conf)
    return SimpleNamespace(
        tracker_type=tracker_type,
        track_high_thresh=high_thresh,
        track_low_thresh=track_low_thresh,
        new_track_thresh=high_thresh,
        track_buffer=int(m1_config.tracker.track_buffer),
        match_thresh=float(m1_config.tracker.match_thresh),
        fuse_score=fuse_score,
    )


class _DetectionsAdapter:
    """Minimal NumPy-backed container matching Ultralytics BYTETracker input expectations.

    BYTETracker._split_detections and parse_bboxes read `.conf`, `.cls`, `.xywh`,
    `len(results)`, and boolean indexing `results[mask]`.
    """

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return int(len(self.conf))

    def __getitem__(self, mask: Any) -> _DetectionsAdapter:
        return _DetectionsAdapter(self.xywh[mask], self.conf[mask], self.cls[mask])

    @classmethod
    def from_detections(cls, detections: Sequence[Detection]) -> _DetectionsAdapter:
        if not detections:
            return cls(
                xywh=np.empty((0, 4), dtype=np.float32),
                conf=np.empty((0,), dtype=np.float32),
                cls=np.empty((0,), dtype=np.float32),
            )
        xywh_rows: list[list[float]] = []
        conf_rows: list[float] = []
        cls_rows: list[float] = []
        for det in detections:
            x1, y1, x2, y2 = det.xyxy
            w = max(0.0, float(x2 - x1))
            h = max(0.0, float(y2 - y1))
            cx = float(x1) + w * 0.5
            cy = float(y1) + h * 0.5
            xywh_rows.append([cx, cy, w, h])
            conf_rows.append(float(det.conf))
            cls_rows.append(float(det.cls_id))
        return cls(
            xywh=np.asarray(xywh_rows, dtype=np.float32),
            conf=np.asarray(conf_rows, dtype=np.float32),
            cls=np.asarray(cls_rows, dtype=np.float32),
        )


@dataclass
class _TrackMeta:
    first_frame_idx: int
    last_seen_idx: int
    last_seen_t: float
    hits: int
    cls_name: str
    last_xyxy: tuple[float, float, float, float]
    last_conf: float
    ever_activated: bool
    history: deque[tuple[float, float, float]] = field(default_factory=deque)


def _safe_xyxy(
    raw_xyxy: Any,
    frame_w: int,
    frame_h: int,
    fallback: tuple[float, float, float, float] | None = None,
) -> tuple[float, float, float, float] | None:
    try:
        vals = [float(raw_xyxy[i]) for i in range(4)]
    except Exception:
        return fallback
    if not all(math.isfinite(v) for v in vals):
        return fallback
    clipped = clip_xyxy(vals, frame_w, frame_h)
    if clipped is not None:
        return clipped
    return fallback


class VehicleTracker:
    """ByteTrack-based multi-object tracker returning SOVA Track contracts."""

    def __init__(
        self,
        m1_config: M1Config,
        *,
        recent_lost_window_s: float = 2.0,
        min_track_hits: int = 5,
        bytetrack_yaml: str | Path | None = None,
        class_id_to_name: Mapping[int, str] | None = None,
    ) -> None:
        self.m1_config = m1_config
        self.recent_lost_window_s = float(recent_lost_window_s)
        self.min_track_hits = int(min_track_hits)
        self.args = load_bytetrack_args(m1_config, bytetrack_yaml=bytetrack_yaml)
        self.track_low_thresh: float = float(self.args.track_low_thresh)
        self.use_low_conf: bool = bool(m1_config.tracker.use_low_conf)

        self._tracker = BYTETracker(self.args)
        self._class_id_to_name: dict[int, str] = (
            {int(k): str(v) for k, v in class_id_to_name.items()} if class_id_to_name else {}
        )
        self._meta: dict[int, _TrackMeta] = {}

    def reset(self) -> None:
        """Reset tracker state, IDs, and per-track metadata."""
        self._tracker.reset()
        self._meta.clear()

    def _filter_detections(self, detections: Sequence[Detection]) -> list[Detection]:
        if self.use_low_conf:
            # Keep detections above track_low_thresh (or >= conf) for two-stage ByteTrack.
            low = float(self.track_low_thresh)
            high = float(self.m1_config.conf)
            return [d for d in detections if d.conf > low or d.conf >= high]
        min_conf = float(self.m1_config.conf)
        return [d for d in detections if d.conf >= min_conf]

    def _resolve_cls_name(self, raw_cls: Any, fallback: str = "unknown") -> str:
        try:
            cls_id = int(round(float(raw_cls)))
        except Exception:
            return fallback
        return self._class_id_to_name.get(cls_id, fallback)

    def _make_track(
        self,
        *,
        track_id: int,
        meta: _TrackMeta,
        xyxy: tuple[float, float, float, float],
        conf: float,
        state: TrackState,
        current_idx: int,
        time_since_update: int,
        packet: FramePacket,
    ) -> Track:
        bottom_center = ((xyxy[0] + xyxy[2]) * 0.5, xyxy[3])
        age = max(1, current_idx - meta.first_frame_idx + 1)
        return Track(
            track_id=int(track_id),
            cls_name=meta.cls_name,
            conf=max(0.0, min(1.0, float(conf))),
            xyxy=xyxy,
            bottom_center=bottom_center,
            history=tuple(meta.history),
            state=state,
            age=age,
            hits=meta.hits,
            time_since_update=max(0, int(time_since_update)),
            frame_id=int(packet.frame_id),
            t=float(packet.t),
        )

    def update(self, detections: Sequence[Detection], packet: FramePacket) -> list[Track]:
        """Update tracker with detections for the current FramePacket and return Track list."""
        frame_h, frame_w = int(packet.image.shape[0]), int(packet.image.shape[1])

        filtered = self._filter_detections(detections)
        for det in filtered:
            self._class_id_to_name[int(det.cls_id)] = det.cls_name

        adapter = _DetectionsAdapter.from_detections(filtered)
        self._tracker.update(adapter, img=packet.image)
        current_idx = int(self._tracker.frame_id)
        now_t = float(packet.t)

        output_tracks: list[Track] = []
        active_ids: set[int] = set()
        lost_pool_ids: set[int] = set()

        # 1. Active (matched this frame) tracks: tentative or confirmed.
        for st in self._tracker.tracked_stracks:
            if st.state != BTState.Tracked:
                continue
            tid = int(st.track_id)
            active_ids.add(tid)
            prev = self._meta.get(tid)
            fallback_box = prev.last_xyxy if prev is not None else None
            xyxy = _safe_xyxy(st.xyxy, frame_w, frame_h, fallback=fallback_box)
            if xyxy is None:
                continue

            raw_score = float(st.score) if math.isfinite(float(st.score)) else (
                prev.last_conf if prev is not None else 0.0
            )
            conf = max(0.0, min(1.0, raw_score))
            cls_name = self._resolve_cls_name(
                st.cls, fallback=prev.cls_name if prev is not None else "unknown"
            )
            bc = ((xyxy[0] + xyxy[2]) * 0.5, xyxy[3])

            if prev is None:
                hist: deque[tuple[float, float, float]] = deque(maxlen=self.m1_config.history_len)
                hist.append((now_t, bc[0], bc[1]))
                meta = _TrackMeta(
                    first_frame_idx=current_idx,
                    last_seen_idx=current_idx,
                    last_seen_t=now_t,
                    hits=1,
                    cls_name=cls_name,
                    last_xyxy=xyxy,
                    last_conf=conf,
                    ever_activated=bool(st.is_activated),
                    history=hist,
                )
                self._meta[tid] = meta
            else:
                prev.last_seen_idx = current_idx
                prev.last_seen_t = now_t
                prev.hits += 1
                prev.cls_name = cls_name
                prev.last_xyxy = xyxy
                prev.last_conf = conf
                prev.ever_activated = prev.ever_activated or bool(st.is_activated)
                prev.history.append((now_t, bc[0], bc[1]))
                meta = prev

            state = TrackState.confirmed if meta.hits >= self.min_track_hits else TrackState.tentative
            output_tracks.append(
                self._make_track(
                    track_id=tid,
                    meta=meta,
                    xyxy=xyxy,
                    conf=conf,
                    state=state,
                    current_idx=current_idx,
                    time_since_update=0,
                    packet=packet,
                )
            )

        # 2. Lost tracks still inside BYTETracker's lost pool (eligible for re-association).
        for st in self._tracker.lost_stracks:
            tid = int(st.track_id)
            if tid in active_ids:
                continue
            lost_pool_ids.add(tid)
            meta = self._meta.get(tid)
            if meta is None:
                continue
            lost_dt = now_t - meta.last_seen_t
            if lost_dt > self.recent_lost_window_s:
                continue
            xyxy = _safe_xyxy(st.xyxy, frame_w, frame_h, fallback=meta.last_xyxy)
            if xyxy is None:
                continue
            time_since_update = max(1, current_idx - meta.last_seen_idx)
            output_tracks.append(
                self._make_track(
                    track_id=tid,
                    meta=meta,
                    xyxy=xyxy,
                    conf=meta.last_conf,
                    state=TrackState.lost,
                    current_idx=current_idx,
                    time_since_update=time_since_update,
                    packet=packet,
                )
            )

        # 3. Recently removed tracks that were activated and are still within recent_lost_window_s.
        to_delete: list[int] = []
        for tid, meta in self._meta.items():
            if tid in active_ids or tid in lost_pool_ids:
                continue
            lost_dt = now_t - meta.last_seen_t
            if meta.ever_activated and lost_dt <= self.recent_lost_window_s:
                time_since_update = max(1, current_idx - meta.last_seen_idx)
                output_tracks.append(
                    self._make_track(
                        track_id=tid,
                        meta=meta,
                        xyxy=meta.last_xyxy,
                        conf=meta.last_conf,
                        state=TrackState.lost,
                        current_idx=current_idx,
                        time_since_update=time_since_update,
                        packet=packet,
                    )
                )
            else:
                to_delete.append(tid)

        for tid in to_delete:
            del self._meta[tid]

        output_tracks.sort(key=lambda tr: tr.track_id)
        return output_tracks
