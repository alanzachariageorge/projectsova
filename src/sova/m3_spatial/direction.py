"""Rolling-window vehicle direction classification (Day 9).

Classifies each track as ``ONCOMING``, ``SAME_DIR``, ``STATIONARY``, or
``UNKNOWN`` using:
- Smoothed linear distance trend ``dd/dt`` (m/s, negative = closing, matching
  the repository sign convention).
- Bounding-box scale growth rate ``(1 / mean_s) * ds/dt`` (1/s, positive =
  growing / approaching), where ``s = sqrt(w_px * h_px)``.
- Associated ``LaneRole`` (CRITICAL: a slower vehicle ahead in ``EGO_AHEAD``
  also has a closing distance because the ego truck approaches it, so it must
  be classified as ``SAME_DIR``, NEVER ``ONCOMING``).

Requires at least ``config.m3.min_track_hits`` observations and a minimum time
span of ``config.m3.direction_min_span_s``; otherwise returns ``UNKNOWN``.
No Kalman filter, velocity output, or TTC is produced here (Day 10).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from sova.config import M3Config
from sova.types import Direction, LaneRole, Track, TrackState


@dataclass(frozen=True)
class DirectionResult:
    """Diagnostic result from :class:`DirectionClassifier`."""

    direction: Direction
    dist_slope_mps: float | None
    bbox_growth_rate: float | None
    n_obs: int
    flags: tuple[str, ...] = ()


def _linear_slope(t_arr: np.ndarray, y_arr: np.ndarray) -> float | None:
    """Ordinary least-squares slope dy/dt, guarded against degenerate time arrays."""
    if t_arr.size < 2:
        return None
    t_rel = t_arr - t_arr[0]
    if float(np.ptp(t_rel)) <= 1e-6:
        return None
    t_mean = float(np.mean(t_rel))
    dt = t_rel - t_mean
    denom = float(np.dot(dt, dt))
    if denom <= 1e-12:
        return None
    y_mean = float(np.mean(y_arr))
    slope = float(np.dot(dt, y_arr - y_mean) / denom)
    return slope if math.isfinite(slope) else None


class DirectionClassifier:
    """Stateful per-track direction classifier over a recent observation window."""

    def __init__(self, m3_cfg: M3Config) -> None:
        self.m3_cfg = m3_cfg
        self._buffers: dict[int, deque[tuple[float, float | None, float]]] = {}

    def reset(self) -> None:
        self._buffers.clear()

    def prune(self, active_track_ids: Iterable[int]) -> None:
        keep = set(int(tid) for tid in active_track_ids)
        for tid in list(self._buffers.keys()):
            if tid not in keep:
                del self._buffers[tid]

    def update(
        self,
        track: Track,
        lane_role: LaneRole,
        dist_m: float | None,
    ) -> DirectionResult:
        """Record one observation and classify direction for ``track``."""
        buf = self._buffers.get(track.track_id)
        if buf is None:
            buf = deque(maxlen=int(self.m3_cfg.direction_window_frames))
            self._buffers[track.track_id] = buf

        w_px = max(0.0, float(track.xyxy[2] - track.xyxy[0]))
        h_px = max(0.0, float(track.xyxy[3] - track.xyxy[1]))
        bbox_scale = math.sqrt(w_px * h_px)

        if track.state != TrackState.lost:
            if not buf or abs(float(track.t) - buf[-1][0]) > 1e-9:
                buf.append((float(track.t), None if dist_m is None else float(dist_m), bbox_scale))

        min_hits = max(2, int(self.m3_cfg.min_track_hits))
        n_obs = len(buf)
        if track.hits < min_hits or n_obs < min_hits:
            return DirectionResult(
                direction=Direction.UNKNOWN,
                dist_slope_mps=None,
                bbox_growth_rate=None,
                n_obs=n_obs,
                flags=("dir_insufficient_obs",),
            )

        t_span = buf[-1][0] - buf[0][0]
        if t_span < float(self.m3_cfg.direction_min_span_s):
            return DirectionResult(
                direction=Direction.UNKNOWN,
                dist_slope_mps=None,
                bbox_growth_rate=None,
                n_obs=n_obs,
                flags=("dir_short_span",),
            )

        # Smoothed distance trend from valid distance observations in the window.
        valid_d = [(t, d) for t, d, _s in buf if d is not None and math.isfinite(d)]
        if len(valid_d) < 2:
            return DirectionResult(
                direction=Direction.UNKNOWN,
                dist_slope_mps=None,
                bbox_growth_rate=None,
                n_obs=n_obs,
                flags=("dir_no_dist",),
            )
        t_d = np.array([x[0] for x in valid_d], dtype=np.float64)
        y_d = np.array([x[1] for x in valid_d], dtype=np.float64)
        if float(t_d[-1] - t_d[0]) < float(self.m3_cfg.direction_min_span_s):
            return DirectionResult(
                direction=Direction.UNKNOWN,
                dist_slope_mps=None,
                bbox_growth_rate=None,
                n_obs=n_obs,
                flags=("dir_short_span",),
            )
        dist_slope = _linear_slope(t_d, y_d)
        if dist_slope is None:
            return DirectionResult(
                direction=Direction.UNKNOWN,
                dist_slope_mps=None,
                bbox_growth_rate=None,
                n_obs=n_obs,
                flags=("dir_no_dist",),
            )

        # Smoothed fractional bounding-box scale growth rate (1/s).
        t_s = np.array([x[0] for x in buf], dtype=np.float64)
        y_s = np.array([x[2] for x in buf], dtype=np.float64)
        mean_s = float(np.mean(y_s))
        slope_s = _linear_slope(t_s, y_s)
        growth_rate = (slope_s / mean_s) if (slope_s is not None and mean_s > 1e-6) else 0.0

        eps_v = float(self.m3_cfg.eps_v_closing_mps)
        eps_g = float(self.m3_cfg.direction_bbox_growth_eps)

        closing = dist_slope < -eps_v
        receding = dist_slope > eps_v
        stationary = abs(dist_slope) <= eps_v and abs(growth_rate) <= eps_g

        # Reject strongly contradictory distance vs bbox-size cues.
        if (closing and growth_rate < -eps_g) or (receding and growth_rate > eps_g):
            return DirectionResult(
                direction=Direction.UNKNOWN,
                dist_slope_mps=dist_slope,
                bbox_growth_rate=growth_rate,
                n_obs=n_obs,
                flags=("dir_cue_conflict",),
            )

        if lane_role == LaneRole.OPPOSITE:
            if closing:
                direction = Direction.ONCOMING
            elif receding:
                direction = Direction.SAME_DIR
            elif stationary:
                direction = Direction.STATIONARY
            else:
                direction = Direction.UNKNOWN
        elif lane_role in (LaneRole.EGO_AHEAD, LaneRole.ADJACENT_SAME):
            # Slower vehicles ahead also have closing distance (ego is faster);
            # lane role separates them from oncoming traffic.
            if closing or receding:
                direction = Direction.SAME_DIR
            elif stationary:
                direction = Direction.STATIONARY
            else:
                direction = Direction.UNKNOWN
        elif lane_role in (LaneRole.OFF_ROAD, LaneRole.UNKNOWN):
            direction = Direction.STATIONARY if stationary else Direction.UNKNOWN
        else:
            direction = Direction.UNKNOWN

        return DirectionResult(
            direction=direction,
            dist_slope_mps=dist_slope,
            bbox_growth_rate=growth_rate,
            n_obs=n_obs,
            flags=(),
        )
