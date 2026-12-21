"""M2 classical lane detection backend (HSV bilateral pavement-flank ridge + Hough).

Resizes frames down to ``config.m2.classical.proc_width`` for fast CPU
execution (~10-15 ms/frame on 720p), detects bright narrow white or yellow
stripes flanked by darker low-saturation pavement (suppressing helmet edges,
mirror rims, shadows, and foliage), runs probabilistic Hough + slope filtering +
slope-consistent clustering, and maps coordinates back to original pixels.

Produces :class:`RawLanes` in the exact same format as
:class:`sova.m2_lane.ufld_backend.UFLDv2Backend`.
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
    weighted_slope: float

    def add(self, seg: _Segment) -> None:
        self.segments.append(seg)
        new_total = self.total_length + seg.length
        self.weighted_x_ref = (
            self.weighted_x_ref * self.total_length + seg.x_ref * seg.length
        ) / new_total
        self.weighted_slope = (
            self.weighted_slope * self.total_length + seg.slope_dy_dx * seg.length
        ) / new_total
        self.total_length = new_total


def _build_roi_mask(height: int, width: int, cfg: M2ClassicalConfig) -> tuple[np.ndarray, float, float]:
    """Build a binary trapezoidal ROI mask in processing-image coordinates."""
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


def _bilateral_ridge_response(
    v_blur: np.ndarray,
    v_side: np.ndarray,
    s_side: np.ndarray,
    offset: int,
    flank_max_sat: float,
) -> np.ndarray:
    """Return positive ridge only when pixel is brighter than both low-sat flanks.

    Step edges (helmets, mirrors, road/grass borders, shadows) have one bright
    and one dark flank, so ``min(v - left, v - right) <= 0``. Painted lane
    stripes flanked by darker neutral asphalt yield strong positive peaks.
    """
    proc_w = v_blur.shape[1]
    off = max(2, int(offset))
    pad = off + 4
    pv = cv2.copyMakeBorder(v_side, 0, 0, pad, pad, cv2.BORDER_REPLICATE)
    ps = cv2.copyMakeBorder(s_side, 0, 0, pad, pad, cv2.BORDER_REPLICATE)
    l_v = pv[:, pad - off : pad - off + proc_w]
    r_v = pv[:, pad + off : pad + off + proc_w]
    l_s = ps[:, pad - off : pad - off + proc_w]
    r_s = ps[:, pad + off : pad + off + proc_w]
    ridge = np.minimum(v_blur - l_v, v_blur - r_v)
    pavement_flank = (l_s <= flank_max_sat) & (r_s <= flank_max_sat)
    return np.where(pavement_flank, ridge, 0.0)


class ClassicalLaneBackend:
    """Fast HSV bilateral pavement-flank ridge lane detector returning :class:`RawLanes`."""

    backend_name: str = "classical"

    def __init__(self, cfg: M2ClassicalConfig) -> None:
        self.cfg = cfg
        self.timers = StageTimers()
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))

    def detect(self, image_bgr: np.ndarray) -> RawLanes:
        """Detect candidate lane polylines in original-frame BGR pixels."""
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(f"Expected BGR image (H, W, 3), got {image_bgr.shape}")

        h, w = image_bgr.shape[:2]
        cfg = self.cfg

        with self.timers.time("classical_total") as total_timer:
            proc_w = min(int(cfg.proc_width), w)
            scale = float(proc_w) / float(w)
            proc_h = max(32, int(round(float(h) * scale)))
            small = (
                image_bgr
                if proc_w == w
                else cv2.resize(image_bgr, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            )

            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hue = hsv[:, :, 0]
            sat = hsv[:, :, 1]
            val = hsv[:, :, 2].astype(np.float32)

            v_blur = cv2.GaussianBlur(val, (3, 3), 0)
            v_side = cv2.blur(v_blur, (5, 3))
            s_side = cv2.blur(sat.astype(np.float32), (9, 3))

            off_narrow = max(4, int(round(float(proc_w) * float(cfg.ridge_offset_frac_narrow))))
            off_wide = max(off_narrow + 2, int(round(float(proc_w) * float(cfg.ridge_offset_frac_wide))))
            flank_sat = float(cfg.flank_max_sat)
            ridge_n = _bilateral_ridge_response(v_blur, v_side, s_side, off_narrow, flank_sat)
            ridge_w = _bilateral_ridge_response(v_blur, v_side, s_side, off_wide, flank_sat)
            ridge = np.maximum(ridge_n, ridge_w)

            white_mask = (
                (ridge >= float(cfg.white_ridge_min))
                & (val >= float(cfg.white_val_min))
                & (sat <= int(cfg.white_sat_max))
            )
            yellow_mask = (
                (ridge >= float(cfg.yellow_ridge_min))
                & (hue >= int(cfg.yellow_hue_min))
                & (hue <= int(cfg.yellow_hue_max))
                & (sat >= int(cfg.yellow_sat_min))
                & (val >= float(cfg.yellow_val_min))
            )
            mask = (white_mask | yellow_mask).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._open_kernel)

            # Suppress dense textured clutter (grass, gravel, foliage).
            dwin = int(cfg.density_window_px)
            density = cv2.blur((mask > 0).astype(np.float32), (dwin, dwin))
            mask[density > float(cfg.density_max_frac)] = 0

            roi_mask, roi_top_y, roi_bot_y = _build_roi_mask(proc_h, proc_w, cfg)
            masked = cv2.bitwise_and(mask, roi_mask)

            lines = cv2.HoughLinesP(
                masked,
                rho=float(cfg.hough_rho),
                theta=math.radians(float(cfg.hough_theta_deg)),
                threshold=int(cfg.hough_threshold),
                minLineLength=int(cfg.hough_min_line_length),
                maxLineGap=int(cfg.hough_max_line_gap),
            )

            segments: list[_Segment] = []
            inv_scale = 1.0 / scale
            if lines is not None:
                for row in np.asarray(lines, dtype=np.float64).reshape(-1, 4):
                    x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    dx = x2 - x1
                    dy = y2 - y1
                    if abs(dx) < 1e-3 or abs(dy) < 1e-3:
                        continue
                    slope = dy / dx
                    abs_slope = abs(slope)
                    if abs_slope < float(cfg.min_abs_slope) or abs_slope > float(cfg.max_abs_slope):
                        continue
                    x_ref_p = x1 + (roi_bot_y - y1) * (dx / dy)
                    sign = -1 if slope < 0.0 else 1
                    length_orig = math.hypot(dx, dy) * inv_scale
                    segments.append(
                        _Segment(
                            x1=x1 * inv_scale,
                            y1=y1 * inv_scale,
                            x2=x2 * inv_scale,
                            y2=y2 * inv_scale,
                            slope_dy_dx=slope,
                            sign=sign,
                            length=length_orig,
                            x_ref=x_ref_p * inv_scale,
                        )
                    )

            clusters = self._cluster_segments(segments, width=w, height=h)
            lanes, confidences, indices = self._clusters_to_lanes(
                clusters,
                width=w,
                height=h,
                roi_top_y=roi_top_y * inv_scale,
                roi_bot_y=roi_bot_y * inv_scale,
            )

        return RawLanes(
            lanes=lanes,
            confidences=confidences,
            lane_indices=indices,
            latency_ms=max(0.0, float(total_timer.elapsed_ms)),
            backend=self.backend_name,
        )

    def _cluster_segments(self, segments: list[_Segment], *, width: int, height: int) -> list[_Cluster]:
        if not segments:
            return []
        sorted_segs = sorted(segments, key=lambda s: (s.sign, s.x_ref))
        clusters: list[_Cluster] = []
        gap = float(self.cfg.cluster_x_gap_frac) * float(width)
        slope_ratio_max = float(self.cfg.cluster_slope_ratio_max)

        for seg in sorted_segs:
            best_cluster: _Cluster | None = None
            best_dist = math.inf
            for cluster in clusters:
                if cluster.sign != seg.sign:
                    continue
                dist = abs(seg.x_ref - cluster.weighted_x_ref)
                lo_s = min(abs(seg.slope_dy_dx), abs(cluster.weighted_slope))
                hi_s = max(abs(seg.slope_dy_dx), abs(cluster.weighted_slope))
                if dist <= gap and (hi_s / max(1e-6, lo_s)) <= slope_ratio_max and dist < best_dist:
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
                        weighted_slope=seg.slope_dy_dx,
                    )
                )

        min_len = float(self.cfg.cluster_min_length_frac) * float(height)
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
        max_res = float(self.cfg.cluster_max_residual_frac) * float(width)

        ordered = sorted(clusters, key=lambda c: c.weighted_x_ref)
        lanes: list[np.ndarray] = []
        confidences: list[float] = []
        indices: list[int] = []

        for cluster in ordered:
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

            # Reject tangled/chaotic clusters with poor straight-line fit.
            pred_x = m * y_centered + b_c
            mean_res = float(np.average(np.abs(x_arr - pred_x), weights=w_arr))
            if mean_res > max_res:
                continue

            sample_y = np.linspace(y_min, y_max, n_samples, dtype=np.float64)
            sample_x = np.clip(m * (sample_y - y_mean) + b_c, 0.0, float(width - 1))
            pts = np.stack([sample_x, sample_y], axis=1).astype(np.float32)

            length_factor = min(1.0, cluster.total_length / max(1.0, 0.5 * float(height)))
            span_factor = min(1.0, (y_max - y_min) / max(1.0, 0.6 * roi_span))
            conf = float(np.clip(max_conf * (0.5 * length_factor + 0.5 * span_factor), 0.0, max_conf))

            lanes.append(pts)
            confidences.append(conf)
            indices.append(len(lanes) - 1)

        return lanes, confidences, indices
