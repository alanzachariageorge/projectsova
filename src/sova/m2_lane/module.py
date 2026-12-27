"""M2 public module entry: LaneUnderstanding (UFLD-v2 Direct-ROI + Classical + Road Edge).

Supports ``config.m2.backend = ufld | classical | hybrid | auto``:
- ``ufld``: runs UFLD-v2 only (Direct ROI when ``m2.ufld_roi.enabled``); init or
  runtime failure yields ``ok=False``.
- ``classical``: runs ``ClassicalLaneBackend`` (HSV bilateral pavement-flank ridge)
  plus integrated Lab drivable road-edge fallback (``road_edge.py``).
- ``hybrid``: strided UFLD-v2 Direct ROI (every ``m2.hybrid.ufld_stride`` frames)
  paired with classical markings + Lab road-edge fallback when UFLD has no fresh
  valid lane pair. Prevents flickering by keeping smooth UFLD geometry on
  intermediate frames instead of letting classical mirror/grass lines overwrite it.
- ``auto``: uses ``hybrid`` when UFLD-v2 weights load; falls back permanently to
  ``classical`` if weights fail to load or UFLD-v2 raises at runtime.

Interactive (non-deterministic) ``m2-demo`` runs UFLD-v2 on a background worker
thread (:class:`AsyncUFLDWorker`) so video playback stays buttery-smooth at
1.0x real-time speed with zero 500 ms display freezes.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from sova.config import M2UfldRoiConfig, SovaConfig
from sova.io.sources import FileSource, create_source
from sova.m2_lane.classical_backend import ClassicalLaneBackend
from sova.m2_lane.geometry import LaneStructureEstimator
from sova.m2_lane.road_edge import detect_road_edges
from sova.m2_lane.ufld_backend import RawLanes, UFLDv2Backend
from sova.pipeline.hud import (
    ACTION_PAUSE,
    ACTION_QUIT,
    ACTION_STEP,
    COLOR_WHITE,
    draw_fps_latency,
    draw_state_banner,
    handle_hud_key,
)
from sova.timing import FpsMeter, StageTimers
from sova.types import FramePacket, M2Output

logger = logging.getLogger("sova.m2_lane.module")

_FONT = cv2.FONT_HERSHEY_SIMPLEX

_ROLE_COLORS: dict[str, tuple[int, int, int]] = {
    "EGO": (60, 200, 60),           # green
    "OPPOSITE": (40, 80, 230),      # red-orange
    "ADJACENT_SAME": (220, 150, 40),  # blue
    "UNKNOWN": (140, 140, 140),     # grey
}
_SYNTHETIC_COLOR: tuple[int, int, int] = (0, 190, 230)  # amber/yellow


def compute_ufld_roi(
    width: int,
    height: int,
    roi_cfg: M2UfldRoiConfig,
) -> tuple[int, int, int, int] | None:
    """Compute pixel ``(x1, y1, x2, y2)`` Direct ROI box from fractional config."""
    if not roi_cfg.enabled:
        return None
    x1 = int(np.clip(round(roi_cfg.x1_frac * width), 0, max(0, width - 2)))
    x2 = int(np.clip(round(roi_cfg.x2_frac * width), x1 + 2, width))
    y1 = int(np.clip(round(roi_cfg.top_y_frac * height), 0, max(0, height - 2)))
    y2 = int(np.clip(round(roi_cfg.bottom_y_frac * height), y1 + 2, height))
    return (x1, y1, x2, y2)


def _merge_raw_lanes(
    primary: RawLanes,
    secondary: RawLanes,
    *,
    backend_label: str,
    total_latency_ms: float,
) -> RawLanes:
    """Combine two RawLanes payloads preserving per-lane loc_probs and sources."""
    p_loc = primary.loc_probs if primary.loc_probs is not None else [1.0] * len(primary.lanes)
    s_loc = secondary.loc_probs if secondary.loc_probs is not None else [1.0] * len(secondary.lanes)
    p_src = primary.sources if primary.sources is not None else [primary.backend] * len(primary.lanes)
    s_src = secondary.sources if secondary.sources is not None else [secondary.backend] * len(secondary.lanes)

    lanes = list(primary.lanes) + list(secondary.lanes)
    confs = list(primary.confidences) + list(secondary.confidences)
    locs = list(p_loc) + list(s_loc)
    srcs = list(p_src) + list(s_src)
    return RawLanes(
        lanes=lanes,
        confidences=confs,
        lane_indices=list(range(len(lanes))),
        latency_ms=max(0.0, float(total_latency_ms)),
        backend=backend_label,
        loc_probs=locs,
        sources=srcs,
    )


def _failed_output(
    packet: FramePacket,
    *,
    backend: str,
    ego_ref_x_bottom: float,
    latency_ms: float = 0.0,
) -> M2Output:
    return M2Output(
        frame_id=packet.frame_id,
        t=packet.t,
        boundaries=[],
        regions=[],
        ego_region_id=None,
        lane_conf=0.0,
        ego_ref_x_bottom=float(ego_ref_x_bottom),
        synthetic=True,
        backend=backend,
        age_frames=0,
        latency_ms=max(0.0, float(latency_ms)),
        ok=False,
    )


class AsyncUFLDWorker:
    """Non-blocking single-slot background worker for UFLD-v2 inference.

    Allows the display/video loop to run smoothly at 1.0x real-time speed
    (30-60 FPS) while UFLD-v2 refreshes lane estimates in the background.
    """

    def __init__(self, ufld_backend: Any) -> None:
        self._backend = ufld_backend
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._busy = False
        self._pending: tuple[np.ndarray, int, float, tuple[int, int, int, int] | None] | None = None
        self._latest: tuple[RawLanes, int, float] | None = None
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._run, name="sova-ufld-worker", daemon=True)
        self._thread.start()

    def submit(
        self,
        image_bgr: np.ndarray,
        frame_id: int,
        t: float,
        roi: tuple[int, int, int, int] | None,
    ) -> bool:
        """Offer the latest frame without blocking. Returns True if queued."""
        with self._lock:
            if self._stop or self._busy:
                return False
            self._pending = (image_bgr.copy(), int(frame_id), float(t), roi)
            self._event.set()
            return True

    def get_latest(self) -> tuple[RawLanes, int, float] | None:
        with self._lock:
            return self._latest

    @property
    def last_error(self) -> Exception | None:
        with self._lock:
            return self._error

    def _run(self) -> None:
        while True:
            self._event.wait(timeout=0.1)
            with self._lock:
                if self._stop:
                    return
                item = self._pending
                self._pending = None
                self._event.clear()
                if item is None:
                    continue
                self._busy = True

            img, fid, t_val, roi = item
            try:
                if isinstance(self._backend, UFLDv2Backend):
                    raw = self._backend.detect(img, roi=roi)
                else:
                    raw = self._backend.detect(img)
                with self._lock:
                    self._latest = (raw, fid, t_val)
                    self._error = None
            except Exception as exc:
                logger.warning("AsyncUFLDWorker error on frame %d: %s", fid, exc)
                with self._lock:
                    self._error = exc
            finally:
                with self._lock:
                    self._busy = False

    def close(self) -> None:
        with self._lock:
            self._stop = True
            self._event.set()
        self._thread.join(timeout=1.5)


class LaneUnderstanding:
    """Public M2 entry point producing :class:`M2Output` for every frame."""

    def __init__(
        self,
        cfg: SovaConfig,
        *,
        backend_override: str | None = None,
        ufld_backend: Any | None = None,
        classical_backend: Any | None = None,
        ego_ref_provider: Callable[[int, int], float | None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.requested_backend = (backend_override or cfg.m2.backend).strip().lower()
        if self.requested_backend not in ("ufld", "classical", "hybrid", "auto"):
            raise ValueError(f"Unsupported M2 backend: {self.requested_backend!r}")

        self.timers = StageTimers()
        self.estimator = LaneStructureEstimator(
            cfg.m2,
            traffic_side=cfg.traffic_side,
            road_type=cfg.road_type,
        )
        self._ego_ref_provider = ego_ref_provider

        self._ufld_backend: Any | None = ufld_backend
        self._classical_backend: Any | None = classical_backend
        self._active_mode: str = "none"
        self._active_backend: Any | None = None
        self._fell_back: bool = False
        self._init_error: str | None = None
        self._call_count: int = 0
        self._stride_step: int = 0
        self._last_output: M2Output | None = None
        self._last_ufld_raw: RawLanes | None = None
        self._last_ufld_t: float | None = None
        self._last_ufld_fid: int | None = None
        self._async_worker: AsyncUFLDWorker | None = None

        self._init_backends()

    @property
    def active_backend_name(self) -> str:
        if self._active_mode == "hybrid":
            return "hybrid"
        if self._active_backend is None:
            return self.requested_backend
        return str(getattr(self._active_backend, "backend_name", self._active_mode))

    @property
    def fell_back_to_classical(self) -> bool:
        return self._fell_back

    def _get_or_create_classical(self) -> Any:
        if self._classical_backend is None:
            self._classical_backend = ClassicalLaneBackend(self.cfg.m2.classical)
        return self._classical_backend

    def _init_backends(self) -> None:
        if self.requested_backend == "classical":
            self._active_backend = self._get_or_create_classical()
            self._active_mode = "classical"
            return

        if self._ufld_backend is not None:
            if self.requested_backend in ("hybrid", "auto"):
                self._active_mode = "hybrid"
                self._active_backend = self._ufld_backend
                self._get_or_create_classical()
            else:
                self._active_mode = "ufld"
                self._active_backend = self._ufld_backend
            return

        try:
            self._ufld_backend = UFLDv2Backend(self.cfg.m2.weights, device="auto")
            if self.requested_backend in ("hybrid", "auto"):
                self._active_mode = "hybrid"
                self._active_backend = self._ufld_backend
                self._get_or_create_classical()
            else:
                self._active_mode = "ufld"
                self._active_backend = self._ufld_backend
        except Exception as exc:
            if self.requested_backend == "ufld":
                self._init_error = str(exc)
                self._active_backend = None
                self._active_mode = "none"
                logger.error("M2 UFLD-v2 backend failed to initialize: %s", exc)
            else:
                logger.warning(
                    "M2 %s mode: UFLD-v2 unavailable (%s); using classical fallback.",
                    self.requested_backend,
                    exc,
                )
                self._active_backend = self._get_or_create_classical()
                self._active_mode = "classical"
                self._fell_back = True

    def enable_async_ufld(self) -> bool:
        """Start background UFLD-v2 worker for smooth real-time display playback."""
        if self._active_mode in ("ufld", "hybrid") and self._ufld_backend is not None:
            if self._async_worker is None:
                self._async_worker = AsyncUFLDWorker(self._ufld_backend)
            return True
        return False

    def close(self) -> None:
        """Stop any background inference worker cleanly."""
        if self._async_worker is not None:
            self._async_worker.close()
            self._async_worker = None

    def reset(self) -> None:
        """Reset temporal smoothing, stride counter, and run_every_n cache."""
        self.estimator.reset()
        self._call_count = 0
        self._stride_step = 0
        self._last_output = None
        self._last_ufld_raw = None
        self._last_ufld_t = None
        self._last_ufld_fid = None

    def _run_ufld(self, image_bgr: np.ndarray, roi: tuple[int, int, int, int] | None) -> RawLanes:
        if isinstance(self._ufld_backend, UFLDv2Backend):
            return self._ufld_backend.detect(image_bgr, roi=roi)
        return self._ufld_backend.detect(image_bgr)

    def _run_classical_with_road_edge(self, image_bgr: np.ndarray) -> RawLanes:
        cls_backend = self._get_or_create_classical()
        raw_markings = cls_backend.detect(image_bgr)
        if not self.cfg.m2.road_edge.enabled or len(raw_markings.lanes) >= 2:
            return raw_markings
        t0 = time.perf_counter()
        re_res = detect_road_edges(image_bgr, self.cfg.m2.road_edge)
        re_ms = (time.perf_counter() - t0) * 1000.0
        if not re_res.lanes:
            return raw_markings
        re_raw = RawLanes(
            lanes=re_res.lanes,
            confidences=re_res.confidences,
            lane_indices=list(range(len(re_res.lanes))),
            latency_ms=re_ms,
            backend="classical_road_edge",
            loc_probs=[1.0] * len(re_res.lanes),
            sources=["classical_road_edge"] * len(re_res.lanes),
        )
        label = (
            f"{raw_markings.backend}+road_edge"
            if raw_markings.lanes
            else "classical_road_edge"
        )
        return _merge_raw_lanes(
            raw_markings,
            re_raw,
            backend_label=label,
            total_latency_ms=raw_markings.latency_ms + re_ms,
        )

    def _process_async(
        self,
        packet: FramePacket,
        *,
        ego_x: float,
    ) -> M2Output:
        """Non-blocking frame processing using the latest completed async UFLD result."""
        h, w = packet.image.shape[:2]
        roi = compute_ufld_roi(w, h, self.cfg.m2.ufld_roi)
        worker = self._async_worker
        assert worker is not None

        worker.submit(packet.image, packet.frame_id, packet.t, roi)

        if worker.last_error is not None and self._active_mode == "hybrid":
            logger.warning(
                "Async UFLD-v2 failed (%s); switching permanently to classical fallback.",
                worker.last_error,
            )
            self.close()
            self._active_backend = self._get_or_create_classical()
            self._active_mode = "classical"
            self._fell_back = True
            raw = self._run_classical_with_road_edge(packet.image)
            return self.estimator.update(
                raw,
                frame_id=packet.frame_id,
                t=packet.t,
                img_width=w,
                img_height=h,
                image_bgr=packet.image,
                ego_ref_x_bottom=ego_x,
            )

        latest = worker.get_latest()
        max_age_s = float(self.cfg.m2.hybrid.async_max_age_s)

        if latest is not None:
            raw_u, u_fid, u_t = latest
            age_s = max(0.0, packet.t - u_t)
            age_f = max(0, packet.frame_id - u_fid)
            if age_s <= max_age_s and len(raw_u.lanes) >= 2:
                u_tag = "hybrid:ufld" if self._active_mode == "hybrid" else raw_u.backend
                tagged = RawLanes(
                    lanes=raw_u.lanes,
                    confidences=raw_u.confidences,
                    lane_indices=raw_u.lane_indices,
                    latency_ms=raw_u.latency_ms,
                    backend=u_tag,
                    loc_probs=raw_u.loc_probs,
                    sources=raw_u.sources,
                )
                out = self.estimator.update(
                    tagged,
                    frame_id=packet.frame_id,
                    t=packet.t,
                    img_width=w,
                    img_height=h,
                    image_bgr=packet.image,
                    ego_ref_x_bottom=ego_x,
                    latency_ms=0.0,
                )
                if not out.synthetic:
                    return M2Output(
                        frame_id=out.frame_id,
                        t=out.t,
                        boundaries=out.boundaries,
                        regions=out.regions,
                        ego_region_id=out.ego_region_id,
                        lane_conf=out.lane_conf,
                        ego_ref_x_bottom=out.ego_ref_x_bottom,
                        synthetic=out.synthetic,
                        backend=out.backend,
                        age_frames=age_f,
                        latency_ms=out.latency_ms,
                        ok=out.ok,
                    )

        # No fresh valid 2-lane UFLD output yet (or rejected by surface check).
        if self._active_mode == "ufld":
            empty = RawLanes(lanes=[], confidences=[], lane_indices=[], latency_ms=0.0, backend="ufld_v2")
            return self.estimator.update(
                empty,
                frame_id=packet.frame_id,
                t=packet.t,
                img_width=w,
                img_height=h,
                image_bgr=packet.image,
                ego_ref_x_bottom=ego_x,
                latency_ms=0.0,
            )

        raw_cls = self._run_classical_with_road_edge(packet.image)
        return self.estimator.update(
            raw_cls,
            frame_id=packet.frame_id,
            t=packet.t,
            img_width=w,
            img_height=h,
            image_bgr=packet.image,
            ego_ref_x_bottom=ego_x,
            latency_ms=raw_cls.latency_ms,
        )

    def _detect_with_fallback(self, image_bgr: np.ndarray, *, t: float, frame_id: int) -> RawLanes:
        if self._active_backend is None:
            raise RuntimeError(self._init_error or "No active M2 backend initialized.")

        h, w = image_bgr.shape[:2]
        roi = compute_ufld_roi(w, h, self.cfg.m2.ufld_roi)

        if self._active_mode == "classical":
            return self._run_classical_with_road_edge(image_bgr)

        if self._active_mode == "ufld":
            return self._run_ufld(image_bgr, roi)

        # Synchronous hybrid mode (used in --deterministic / unit tests).
        stride = max(1, int(self.cfg.m2.hybrid.ufld_stride))
        run_ufld_now = (self._stride_step % stride) == 0
        self._stride_step += 1

        if run_ufld_now:
            try:
                raw_ufld = self._run_ufld(image_bgr, roi)
            except Exception as exc:
                logger.warning(
                    "M2 UFLD-v2 raised at runtime (%s); switching to classical fallback for this session.",
                    exc,
                )
                self._active_backend = self._get_or_create_classical()
                self._active_mode = "classical"
                self._fell_back = True
                return self._run_classical_with_road_edge(image_bgr)

            if len(raw_ufld.lanes) >= 2:
                self._last_ufld_raw = raw_ufld
                self._last_ufld_t = t
                self._last_ufld_fid = frame_id
                return RawLanes(
                    lanes=raw_ufld.lanes,
                    confidences=raw_ufld.confidences,
                    lane_indices=raw_ufld.lane_indices,
                    latency_ms=raw_ufld.latency_ms,
                    backend="hybrid:ufld",
                    loc_probs=raw_ufld.loc_probs,
                    sources=raw_ufld.sources,
                )

            self._last_ufld_raw = None
            raw_cls = self._run_classical_with_road_edge(image_bgr)
            if not raw_cls.lanes:
                return RawLanes(
                    lanes=raw_ufld.lanes,
                    confidences=raw_ufld.confidences,
                    lane_indices=raw_ufld.lane_indices,
                    latency_ms=raw_ufld.latency_ms + raw_cls.latency_ms,
                    backend="hybrid:ufld",
                    loc_probs=raw_ufld.loc_probs,
                    sources=raw_ufld.sources,
                )
            return _merge_raw_lanes(
                raw_ufld,
                raw_cls,
                backend_label="hybrid:ufld+classical" if raw_ufld.lanes else "hybrid:classical",
                total_latency_ms=raw_ufld.latency_ms + raw_cls.latency_ms,
            )

        # Intermediate stride frame: reuse smooth UFLD geometry if valid instead of
        # letting classical mirror/grass lines overwrite it (eliminates flickering).
        if self._last_ufld_raw is not None and len(self._last_ufld_raw.lanes) >= 2:
            return RawLanes(
                lanes=self._last_ufld_raw.lanes,
                confidences=self._last_ufld_raw.confidences,
                lane_indices=self._last_ufld_raw.lane_indices,
                latency_ms=0.0,
                backend="hybrid:ufld_hold",
                loc_probs=self._last_ufld_raw.loc_probs,
                sources=self._last_ufld_raw.sources,
            )

        raw_cls = self._run_classical_with_road_edge(image_bgr)
        return RawLanes(
            lanes=raw_cls.lanes,
            confidences=raw_cls.confidences,
            lane_indices=raw_cls.lane_indices,
            latency_ms=raw_cls.latency_ms,
            backend=f"hybrid:{raw_cls.backend}",
            loc_probs=raw_cls.loc_probs,
            sources=raw_cls.sources,
        )

    def _resolve_ego_ref_x(
        self,
        width: int,
        height: int,
        explicit_ego_x: float | None,
    ) -> float:
        if explicit_ego_x is not None:
            return float(explicit_ego_x)
        if self._ego_ref_provider is not None:
            try:
                val = self._ego_ref_provider(int(width), int(height))
                if val is not None and np.isfinite(val) and 0.0 <= float(val) <= float(width - 1):
                    return float(val)
            except Exception as exc:
                logger.warning("M2 ego_ref_provider failed (%s); falling back to camera centre.", exc)
        return float((width - 1) / 2.0)

    def process(
        self,
        packet: FramePacket,
        *,
        ego_ref_x_bottom: float | None = None,
    ) -> M2Output:
        """Process one frame packet and return :class:`M2Output` (never raises)."""
        h, w = packet.image.shape[:2]
        ego_x = self._resolve_ego_ref_x(w, h, ego_ref_x_bottom)

        try:
            if self._async_worker is not None:
                with self.timers.time("m2_total") as total_timer:
                    out = self._process_async(packet, ego_x=ego_x)
                final_out = M2Output(
                    frame_id=out.frame_id,
                    t=out.t,
                    boundaries=out.boundaries,
                    regions=out.regions,
                    ego_region_id=out.ego_region_id,
                    lane_conf=out.lane_conf,
                    ego_ref_x_bottom=out.ego_ref_x_bottom,
                    synthetic=out.synthetic,
                    backend=out.backend,
                    age_frames=out.age_frames,
                    latency_ms=max(0.0, float(total_timer.elapsed_ms)),
                    ok=out.ok,
                )
                self._call_count += 1
                self._last_output = final_out
                return final_out

            run_every = int(self.cfg.m2.run_every_n)
            if (
                run_every > 1
                and self._last_output is not None
                and self._last_output.ok
                and (self._call_count % run_every) != 0
            ):
                self._call_count += 1
                cached = M2Output(
                    frame_id=packet.frame_id,
                    t=packet.t,
                    boundaries=list(self._last_output.boundaries),
                    regions=list(self._last_output.regions),
                    ego_region_id=self._last_output.ego_region_id,
                    lane_conf=self._last_output.lane_conf,
                    ego_ref_x_bottom=ego_x,
                    synthetic=self._last_output.synthetic,
                    backend=self._last_output.backend,
                    age_frames=self._last_output.age_frames + 1,
                    latency_ms=0.0,
                    ok=True,
                )
                self._last_output = cached
                return cached

            with self.timers.time("m2_total") as total_timer:
                raw = self._detect_with_fallback(packet.image, t=packet.t, frame_id=packet.frame_id)
                out = self.estimator.update(
                    raw,
                    frame_id=packet.frame_id,
                    t=packet.t,
                    img_width=w,
                    img_height=h,
                    image_bgr=packet.image,
                    ego_ref_x_bottom=ego_x,
                    latency_ms=0.0,
                )

            final_out = M2Output(
                frame_id=out.frame_id,
                t=out.t,
                boundaries=out.boundaries,
                regions=out.regions,
                ego_region_id=out.ego_region_id,
                lane_conf=out.lane_conf,
                ego_ref_x_bottom=out.ego_ref_x_bottom,
                synthetic=out.synthetic,
                backend=out.backend,
                age_frames=out.age_frames,
                latency_ms=max(0.0, float(total_timer.elapsed_ms)),
                ok=out.ok,
            )
            self._call_count += 1
            self._last_output = final_out
            return final_out
        except Exception:
            logger.exception("M2 LaneUnderstanding.process failed on frame %d", packet.frame_id)
            return _failed_output(
                packet,
                backend=self.active_backend_name,
                ego_ref_x_bottom=ego_x,
                latency_ms=0.0,
            )


# ---------------------------------------------------------------------------
# Overlay helper and CLI command
# ---------------------------------------------------------------------------


def draw_m2_output(
    frame: np.ndarray,
    m2_out: M2Output,
    *,
    region_alpha: float = 0.24,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Draw lane regions, boundaries, ego marker, confidence, and backend name."""
    h, w = frame.shape[:2]
    alpha = float(np.clip(region_alpha if not m2_out.synthetic else region_alpha * 0.65, 0.0, 1.0))

    if roi is not None:
        rx1, ry1, rx2, ry2 = roi
        cv2.rectangle(frame, (rx1, ry1), (rx2 - 1, ry2 - 1), (0, 220, 220), 1, cv2.LINE_AA)

    if m2_out.regions:
        overlay = frame.copy()
        for reg in m2_out.regions:
            if reg.polygon.shape[0] < 3:
                continue
            pts_i32 = np.round(reg.polygon).astype(np.int32)
            color = _SYNTHETIC_COLOR if m2_out.synthetic else _ROLE_COLORS.get(reg.role, _ROLE_COLORS["UNKNOWN"])
            cv2.fillPoly(overlay, [pts_i32], color)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0.0, dst=frame)

        for reg in m2_out.regions:
            if reg.polygon.shape[0] < 3:
                continue
            cx = int(np.clip(np.mean(reg.polygon[:, 0]), 20, max(20, w - 100)))
            cy = int(np.clip(np.mean(reg.polygon[:, 1]), 20, max(20, h - 70)))
            text = f"{reg.role} (SYN)" if m2_out.synthetic else reg.role
            cv2.putText(frame, text, (cx - 28, cy), _FONT, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, (cx - 28, cy), _FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    for b in m2_out.boundaries:
        if b.points.shape[0] < 2:
            continue
        pts_i32 = np.round(b.points).astype(np.int32)
        color = _SYNTHETIC_COLOR if b.synthetic else (0, 255, 255)
        thickness = 2 if b.synthetic else 3
        cv2.polylines(frame, [pts_i32], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)
        anchor = pts_i32[-1]
        cv2.putText(
            frame,
            f"B{b.idx} {b.conf:.2f}",
            (int(np.clip(anchor[0] + 4, 4, max(4, w - 80))), int(np.clip(anchor[1] - 8, 18, h - 62))),
            _FONT,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

    ego_x = int(np.clip(round(m2_out.ego_ref_x_bottom), 0, w - 1))
    marker_base_y = max(12, h - 62)
    tri = np.array(
        [[ego_x, marker_base_y - 14], [ego_x - 9, marker_base_y], [ego_x + 9, marker_base_y]],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [tri], (255, 255, 255))
    cv2.polylines(frame, [tri], isClosed=True, color=(0, 0, 0), thickness=1, lineType=cv2.LINE_AA)
    cv2.line(frame, (ego_x, marker_base_y), (ego_x, h - 56), (255, 255, 255), 2, cv2.LINE_AA)

    badge = (
        f"M2 {m2_out.backend} | conf={m2_out.lane_conf:.2f}"
        f" | {'SYNTH' if m2_out.synthetic else 'REAL'} | age={m2_out.age_frames}"
    )
    (bw, _bh), _ = cv2.getTextSize(badge, _FONT, 0.55, 1)
    bx = max(12, w - bw - 14)
    by = 28
    cv2.putText(frame, badge, (bx, by), _FONT, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, badge, (bx, by), _FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def m2_demo_command(
    source_spec: str,
    cfg: SovaConfig,
    *,
    backend: str = "auto",
    show: bool = False,
    deterministic: bool = False,
    speed: float = 1.0,
    max_frames: int | None = None,
    save_screenshots: str | None = None,
    screenshot_count: int = 3,
    ego_ref_provider: Callable[[int, int], float | None] | None = None,
) -> int:
    """Run ``python -m sova m2-demo`` with smooth async UFLD and 1x wall-clock pacing."""
    if speed <= 0.0:
        print(f"Invalid --speed {speed}: must be > 0", file=sys.stderr)
        return 2

    m2 = LaneUnderstanding(cfg, backend_override=backend, ego_ref_provider=ego_ref_provider)
    if backend == "ufld" and m2._active_backend is None:
        print(f"M2 UFLD-v2 init failed: {m2._init_error}", file=sys.stderr)
        return 2

    # Interactive playback runs UFLD-v2 asynchronously so the video never stalls/freezes.
    async_active = False
    if not deterministic:
        async_active = m2.enable_async_ufld()

    src = create_source(source_spec, cfg, mode="deterministic")
    src.open()
    props = src.properties()
    use_wall_pacing = (not deterministic) and (not props.is_live) and isinstance(src, FileSource)

    out_dir: Path | None = None
    screenshot_targets: set[int] = set()
    if save_screenshots:
        out_dir = Path(save_screenshots)
        out_dir.mkdir(parents=True, exist_ok=True)
        src_count = props.frame_count or 0
        total = max_frames if max_frames is not None else int(src_count)
        if total > 0 and screenshot_count > 0:
            idxs = np.linspace(0, max(0, total - 1), screenshot_count, dtype=int)
            screenshot_targets = {int(i) for i in idxs}
        else:
            screenshot_targets = {0, 30, 60}

    fps_meter = FpsMeter()
    window_name = "SOVA M2 Lane Understanding Demo"
    paused = False
    last_vis: np.ndarray | None = None
    processed = 0
    real_frames = 0
    conf_sum = 0.0
    stem = Path(source_spec).stem if Path(source_spec).exists() else "stream"
    start_wall: float | None = None
    pause_started: float | None = None
    last_video_t: float = 0.0

    try:
        while True:
            if max_frames is not None and processed >= max_frames:
                break
            if not paused:
                if use_wall_pacing and start_wall is not None and props.fps > 0.0:
                    elapsed_wall = time.monotonic() - start_wall
                    target_idx = int(elapsed_wall * float(speed) * props.fps)
                    if target_idx > src._frame_idx:
                        src.skip_to_frame(target_idx)

                packet = src.read()
                if packet is None:
                    break
                if use_wall_pacing and start_wall is None:
                    start_wall = time.monotonic() - (packet.t / float(speed))
                last_video_t = packet.t

                out = m2.process(packet)
                if not out.synthetic and out.ok:
                    real_frames += 1
                conf_sum += out.lane_conf
                fps = fps_meter.tick()

                actual_speed = 0.0
                if start_wall is not None:
                    wall_dt = max(1e-6, time.monotonic() - start_wall)
                    actual_speed = packet.t / wall_dt

                if show or (out_dir is not None and processed in screenshot_targets):
                    vis = packet.image.copy()
                    roi_box = compute_ufld_roi(vis.shape[1], vis.shape[0], cfg.m2.ufld_roi)
                    draw_m2_output(vis, out, roi=roi_box)
                    mode_tag = "async" if async_active else ("det" if deterministic else "sync")
                    speed_line = (
                        f"Speed: {actual_speed:.2f}x ({mode_tag}, target {speed:.2f}x, f={packet.frame_id})"
                        if use_wall_pacing
                        else f"Mode: deterministic (f={packet.frame_id})"
                    )
                    draw_fps_latency(
                        vis,
                        fps,
                        latency_ms=out.latency_ms,
                        stage_stats=m2.timers.summary(),
                        extra_lines=[
                            f"Backend: {out.backend} (req={backend}, side={cfg.traffic_side})",
                            f"Conf: {out.lane_conf:.2f}  Synth: {out.synthetic}  Age: {out.age_frames}",
                            f"Bounds: {len(out.boundaries)}  Regions: {len(out.regions)}  EGO: {out.ego_region_id}",
                            speed_line,
                        ],
                    )
                    banner_label = "M2 SYNTHETIC FALLBACK" if out.synthetic else "M2 LANE STRUCTURE"
                    draw_state_banner(
                        vis,
                        banner_label,
                        color=COLOR_WHITE,
                        subtitle="NO DECISION LOGIC - DIAGNOSTIC DEMO ONLY",
                    )
                    last_vis = vis

                    if out_dir is not None and processed in screenshot_targets:
                        shot_path = out_dir / f"{stem}_f{packet.frame_id:05d}.png"
                        cv2.imwrite(str(shot_path), vis)
                processed += 1

                wait_ms = 1
                if use_wall_pacing and start_wall is not None and props.fps > 0.0:
                    next_t = (packet.frame_id + 1) / props.fps
                    delay_s = (start_wall + next_t / float(speed)) - time.monotonic()
                    if delay_s > 0.002:
                        wait_ms = max(1, int(delay_s * 1000.0))
                if show and last_vis is not None:
                    cv2.imshow(window_name, last_vis)
                    action, _ = handle_hud_key(
                        cv2.waitKey(wait_ms),
                        frame=last_vis,
                        prefix="m2_demo",
                    )
                    if action == ACTION_QUIT:
                        break
                    if action == ACTION_PAUSE:
                        paused = True
                        pause_started = time.monotonic()
                    elif action == ACTION_STEP:
                        paused = True
                        pause_started = time.monotonic()
                elif use_wall_pacing and start_wall is not None and props.fps > 0.0:
                    next_t = (packet.frame_id + 1) / props.fps
                    delay_s = (start_wall + next_t / float(speed)) - time.monotonic()
                    if delay_s > 0.0:
                        time.sleep(delay_s)
            elif show and last_vis is not None:
                cv2.imshow(window_name, last_vis)
                action, _ = handle_hud_key(
                    cv2.waitKey(30),
                    frame=last_vis,
                    prefix="m2_demo",
                )
                if action == ACTION_QUIT:
                    break
                if action == ACTION_PAUSE:
                    paused = False
                    if start_wall is not None and pause_started is not None:
                        start_wall += time.monotonic() - pause_started
                    pause_started = None
                elif action == ACTION_STEP:
                    packet = src.read()
                    if packet is None:
                        break
                    last_video_t = packet.t
                    out = m2.process(packet)
                    vis = packet.image.copy()
                    roi_box = compute_ufld_roi(vis.shape[1], vis.shape[0], cfg.m2.ufld_roi)
                    draw_m2_output(vis, out, roi=roi_box)
                    draw_fps_latency(
                        vis,
                        fps_meter.tick(),
                        latency_ms=out.latency_ms,
                        stage_stats=m2.timers.summary(),
                        extra_lines=[
                            f"Backend: {out.backend} (req={backend}, side={cfg.traffic_side})",
                            f"Conf: {out.lane_conf:.2f}  Synth: {out.synthetic}  Age: {out.age_frames}",
                        ],
                    )
                    draw_state_banner(
                        vis,
                        "M2 SYNTHETIC FALLBACK" if out.synthetic else "M2 LANE STRUCTURE",
                        color=COLOR_WHITE,
                        subtitle="NO DECISION LOGIC - DIAGNOSTIC DEMO ONLY",
                    )
                    last_vis = vis
                    processed += 1
    finally:
        m2.close()
        src.close()
        if show:
            cv2.destroyAllWindows()

    summary = m2.timers.summary()
    total_st = summary.get("m2_total")
    avg_fps = (1000.0 / total_st.mean_ms) if total_st and total_st.mean_ms > 0 else 0.0
    avg_conf = (conf_sum / processed) if processed else 0.0
    pct_real = (100.0 * real_frames / processed) if processed else 0.0
    speed_note = ""
    if use_wall_pacing and start_wall is not None:
        wall_total = max(1e-6, time.monotonic() - start_wall)
        speed_note = f" playback={last_video_t / wall_total:.2f}x"
    print(
        f"m2-demo done: frames={processed} backend={m2.active_backend_name} "
        f"async={async_active} fallback={m2.fell_back_to_classical} avg_fps={avg_fps:.2f}{speed_note} "
        f"real_lanes={pct_real:.1f}% mean_conf={avg_conf:.3f}"
    )
    if total_st:
        print(
            f"  m2_total mean={total_st.mean_ms:.2f}ms p50={total_st.p50_ms:.2f}ms p95={total_st.p95_ms:.2f}ms"
        )
    return 0
