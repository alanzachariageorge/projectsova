"""M2 classical lane detection backend (grayscale + CLAHE + Canny + Hough).

Produces :class:`RawLanes` in the exact same original-frame pixel format as
:class:`sova.m2_lane.ufld_backend.UFLDv2Backend`. Serves as an explicit backend
and as the automatic fallback when UFLD-v2 weights are unavailable or fail at
runtime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from sova.config import M2ClassicalConfig
from sova.m2_lane.ufld_backend import RawLanes
from sova.timing import StageTimers


@dataclass
class _Segment:
    x1: float
    y1: float
    x2: float
    y2: float
    slope_dy_dx: float
    sign: int
    length: float
    x_ref: float


@dataclass
class _Cluster:
    sign: int
    segments: list[_Segment]
    total_length: float
    weighted_x_ref: float

    def add(self, seg: _Segment) -> None:
        self.segments.append(seg)
        new_total = self.total_length + seg.length
        self.weighted_x_ref = (
            self.weighted_x_ref * self.total_length + seg.x_ref * seg.length
        ) / new_total
        self.total_length = new_total


def _build_roi_mask(height: int, width: int, cfg: M2ClassicalConfig) -> tuple[np.ndarray, float, float]:
    """Build a binary trapezoidal ROI mask in image coordinates."""
    top_y = float(np.clip(cfg.roi_top_y_frac * (height - 1), 0.0, height - 1))
    bot_y = float(np.clip(cfg.roi_bottom_y_frac * (height - 1), 0.0, height - 1))
    cx = 0.5 * float(width - 1)
    top_hw = cfg.roi_top_half_width_frac * float(width)
    bot_hw = cfg.roi_bottom_half_width_frac * float(width)

    poly = np.array(
        [
            [max(0.0, cx - bot_hw), bot_y],
            [max(0.0, cx - top_hw), top_y],
            [min(float(width - 1), cx + top_hw), top_y],
            [min(float(width - 1), cx + bot_hw), bot_y],
        ],
        dtype=np.int32,
    )
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    return mask, top_y, bot_y


class ClassicalLaneBackend:
    """Edge/Hough classical lane detector returning :class:`RawLanes`."""

    backend_name: str = "classical"

    def __init__(self, cfg: M2ClassicalConfig) -> None:
        self.cfg = cfg
        self.timers = StageTimers()
        self._clahe = cv2.createCLAHE(
            clipLimit=float(cfg.clahe_clip_limit),
            tileGridSize=(int(cfg.clahe_tile_grid), int(cfg.clahe_tile_grid)),
        )

    def detect(self, image_bgr: np.ndarray) -> RawLanes:
        """Detect candidate lane polylines in original-frame BGR pixels."""
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(f"Expected BGR image (H, W, 3), got {image_bgr.shape}")

        h, w = image_bgr.shape[:2]
        cfg = self.cfg

        with self.timers.time("classical_total") as total_timer:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            enhanced = self._clahe.apply(gray)
            k = int(cfg.blur_ksize)
            blurred = cv2.GaussianBlur(enhanced, (k, k), 0) if k > 1 else enhanced
            edges = cv2.Canny(blurred, int(cfg.canny_low), int(cfg.canny_high))

            roi_mask, roi_top_y, roi_bot_y = _build_roi_mask(h, w, cfg)
            masked_edges = cv2.bitwise_and(edges, roi_mask)

            lines = cv2.HoughLinesP(
                masked_edges,
                rho=float(cfg.hough_rho),
                theta=math.radians(float(cfg.hough_theta_deg)),
                threshold=int(cfg.hough_threshold),
                minLineLength=int(cfg.hough_min_line_length),
                maxLineGap=int(cfg.hough_max_line_gap),
            )

            segments: list[_Segment] = []
            if lines is not None:
                for row in np.asarray(lines, dtype=np.float64).reshape(-1, 4):
                    x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    dx = x2 - x1
                    dy = y2 - y1
                    if abs(dy) < 1e-6:
                        continue
                    length = math.hypot(dx, dy)
                    if length < float(cfg.hough_min_line_length):
                        continue
                    if abs(dx) < 1e-6:
                        continue
                    slope = dy / dx
                    abs_slope = abs(slope)
                    if abs_slope < float(cfg.min_abs_slope) or abs_slope > float(cfg.max_abs_slope):
                        continue
                    x_ref = x1 + (roi_bot_y - y1) * (dx / dy)
                    sign = -1 if slope < 0.0 else 1
                    segments.append(
                        _Segment(
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            slope_dy_dx=slope,
                            sign=sign,
                            length=length,
                            x_ref=x_ref,
                        )
                    )

            clusters = self._cluster_segments(segments)
            lanes, confidences, indices = self._clusters_to_lanes(
                clusters,
                width=w,
                height=h,
                roi_top_y=roi_top_y,
                roi_bot_y=roi_bot_y,
            )

        return RawLanes(
            lanes=lanes,
            confidences=confidences,
            lane_indices=indices,
            latency_ms=max(0.0, float(total_timer.elapsed_ms)),
            backend=self.backend_name,
        )

    def _cluster_segments(self, segments: list[_Segment]) -> list[_Cluster]:
        if not segments:
            return []
        sorted_segs = sorted(segments, key=lambda s: (s.sign, s.x_ref))
        clusters: list[_Cluster] = []
        gap = float(self.cfg.cluster_x_gap_px)

        for seg in sorted_segs:
            best_cluster: _Cluster | None = None
            best_dist = math.inf
            for cluster in clusters:
                if cluster.sign != seg.sign:
                    continue
                dist = abs(seg.x_ref - cluster.weighted_x_ref)
                if dist <= gap and dist < best_dist:
                    best_dist = dist
                    best_cluster = cluster
            if best_cluster is not None:
                best_cluster.add(seg)
            else:
                clusters.append(
                    _Cluster(
                        sign=seg.sign,
                        segments=[seg],
                        total_length=seg.length,
                        weighted_x_ref=seg.x_ref,
                    )
                )

        min_len = float(self.cfg.cluster_min_total_length_px)
        return [c for c in clusters if c.total_length >= min_len]

    def _clusters_to_lanes(
        self,
        clusters: list[_Cluster],
        *,
        width: int,
        height: int,
        roi_top_y: float,
        roi_bot_y: float,
    ) -> tuple[list[np.ndarray], list[float], list[int]]:
        if not clusters:
            return [], [], []

        roi_span = max(1.0, roi_bot_y - roi_top_y)
        n_samples = int(self.cfg.sample_points)
        max_conf = float(self.cfg.max_conf)

        ordered = sorted(clusters, key=lambda c: c.weighted_x_ref)
        lanes: list[np.ndarray] = []
        confidences: list[float] = []
        indices: list[int] = []

        for idx, cluster in enumerate(ordered):
            xs: list[float] = []
            ys: list[float] = []
            ws: list[float] = []
            for seg in cluster.segments:
                xs.extend((seg.x1, seg.x2))
                ys.extend((seg.y1, seg.y2))
                ws.extend((seg.length, seg.length))

            y_arr = np.asarray(ys, dtype=np.float64)
            x_arr = np.asarray(xs, dtype=np.float64)
            w_arr = np.asarray(ws, dtype=np.float64)

            y_min = float(np.clip(np.min(y_arr), 0.0, height - 1))
            y_max = float(np.clip(np.max(y_arr), 0.0, height - 1))
            if y_max - y_min < 2.0:
                continue

            # Fit x = m * y + b (avoids vertical slope singularities).
            y_mean = float(np.average(y_arr, weights=w_arr))
            y_centered = y_arr - y_mean
            if float(np.sum(w_arr * y_centered * y_centered)) < 1e-6:
                continue
            m, b_c = np.polyfit(y_centered, x_arr, deg=1, w=w_arr)

            sample_y = np.linspace(y_min, y_max, n_samples, dtype=np.float64)
            sample_x = np.clip(m * (sample_y - y_mean) + b_c, 0.0, float(width - 1))
            pts = np.stack([sample_x, sample_y], axis=1).astype(np.float32)

            length_factor = min(1.0, cluster.total_length / max(1.0, 0.5 * float(height)))
            span_factor = min(1.0, (y_max - y_min) / max(1.0, 0.6 * roi_span))
            conf = float(np.clip(max_conf * (0.5 * length_factor + 0.5 * span_factor), 0.0, max_conf))

            lanes.append(pts)
            confidences.append(conf)
            indices.append(idx)

        return lanes, confidences, indices
