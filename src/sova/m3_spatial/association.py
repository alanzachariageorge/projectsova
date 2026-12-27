"""Lane-role association with lateral-band fallback and per-track hysteresis (Day 9).

For each tracked vehicle:
1. Tests ``track.bottom_center`` against M2 ``LaneRegion`` polygons using
   ``cv2.pointPolygonTest`` when M2 is valid (``ok=True``, ``not synthetic``,
   ``lane_conf >= config.m2.lane_conf_min``).
2. Otherwise falls back to ground-plane lateral bands using
   ``config.m3.lane_width_m`` and ``config.traffic_side``, adding the flag
   ``'lane_fallback'``.
3. Applies per-``track_id`` hysteresis so a track changes role only after
   ``config.m3.lane_role_min_frames`` consecutive frames of the new role.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np

from sova.config import M3Config
from sova.m3_spatial.calibration import CameraModel
from sova.m3_spatial.ground_plane import pixel_to_ground
from sova.types import LaneRole, M2Output, Track

_M2_ROLE_TO_LANE_ROLE: dict[str, LaneRole] = {
    "EGO": LaneRole.EGO_AHEAD,
    "OPPOSITE": LaneRole.OPPOSITE,
    "ADJACENT_SAME": LaneRole.ADJACENT_SAME,
    "UNKNOWN": LaneRole.UNKNOWN,
}


@dataclass(frozen=True)
class RoleAssociation:
    """Lane association output for one tracked vehicle."""

    lane_role: LaneRole
    raw_role: LaneRole
    lateral_m: float | None
    flags: tuple[str, ...]
    stable_count: int


@dataclass
class _RoleTrackState:
    committed_role: LaneRole
    pending_role: LaneRole | None = None
    pending_count: int = 0
    stable_count: int = 1


def classify_lateral_band(
    lateral_m: float,
    *,
    lane_width_m: float,
    off_road_half_width_lanes: float,
    traffic_side: str,
    road_type: str = "two_lane",
) -> LaneRole:
    """Assign a lane role from ground-plane lateral offset ``X`` (positive right)."""
    half_lane = 0.5 * float(lane_width_m)
    outer_edge = float(off_road_half_width_lanes) * float(lane_width_m)

    if abs(lateral_m) <= half_lane:
        return LaneRole.EGO_AHEAD
    if abs(lateral_m) > outer_edge:
        return LaneRole.OFF_ROAD

    if road_type == "multi_lane":
        return LaneRole.ADJACENT_SAME
    if traffic_side == "left":
        return LaneRole.OPPOSITE if lateral_m > 0.0 else LaneRole.ADJACENT_SAME
    if traffic_side == "right":
        return LaneRole.OPPOSITE if lateral_m < 0.0 else LaneRole.ADJACENT_SAME
    return LaneRole.UNKNOWN


def _match_m2_regions(
    point_xy: tuple[float, float],
    m2_out: M2Output,
) -> LaneRole:
    """Test image point against M2 lane-region polygons via ``cv2.pointPolygonTest``."""
    px, py = float(point_xy[0]), float(point_xy[1])
    min_poly_y: float | None = None
    max_poly_y: float | None = None

    for reg in m2_out.regions:
        if reg.polygon.shape[0] < 3:
            continue
        poly = np.asarray(reg.polygon, dtype=np.float32)
        y_vals = poly[:, 1]
        reg_min_y = float(np.min(y_vals))
        reg_max_y = float(np.max(y_vals))
        min_poly_y = reg_min_y if min_poly_y is None else min(min_poly_y, reg_min_y)
        max_poly_y = reg_max_y if max_poly_y is None else max(max_poly_y, reg_max_y)

        if cv2.pointPolygonTest(poly, (px, py), False) >= 0.0:
            return _M2_ROLE_TO_LANE_ROLE.get(reg.role, LaneRole.UNKNOWN)

    # Point lies outside every region polygon.
    if min_poly_y is not None and max_poly_y is not None and min_poly_y <= py <= max_poly_y:
        return LaneRole.OFF_ROAD
    return LaneRole.UNKNOWN


class LaneAssociator:
    """Stateful per-track lane-role associator with hysteresis."""

    def __init__(
        self,
        m3_cfg: M3Config,
        *,
        lane_conf_min: float,
        traffic_side: str,
        road_type: str = "two_lane",
    ) -> None:
        self.m3_cfg = m3_cfg
        self.lane_conf_min = float(lane_conf_min)
        if traffic_side not in ("left", "right"):
            raise ValueError(f"traffic_side must be 'left' or 'right', got {traffic_side!r}")
        if road_type not in ("two_lane", "multi_lane"):
            raise ValueError(f"road_type must be 'two_lane' or 'multi_lane', got {road_type!r}")
        self.traffic_side = traffic_side
        self.road_type = road_type
        self._states: dict[int, _RoleTrackState] = {}

    def reset(self) -> None:
        self._states.clear()

    def prune(self, active_track_ids: Iterable[int]) -> None:
        keep = set(int(tid) for tid in active_track_ids)
        for tid in list(self._states.keys()):
            if tid not in keep:
                del self._states[tid]

    def _m2_is_usable(self, m2_out: M2Output | None) -> bool:
        if m2_out is None:
            return False
        if not m2_out.ok or m2_out.synthetic:
            return False
        if m2_out.lane_conf < self.lane_conf_min:
            return False
        return len(m2_out.regions) > 0

    def _apply_hysteresis(self, track_id: int, raw_role: LaneRole) -> tuple[LaneRole, int]:
        min_frames = max(1, int(self.m3_cfg.lane_role_min_frames))
        state = self._states.get(track_id)
        if state is None:
            self._states[track_id] = _RoleTrackState(
                committed_role=raw_role,
                pending_role=None,
                pending_count=0,
                stable_count=1,
            )
            return (raw_role, 1)

        if raw_role == state.committed_role:
            state.pending_role = None
            state.pending_count = 0
            state.stable_count += 1
            return (state.committed_role, state.stable_count)

        if raw_role == state.pending_role:
            state.pending_count += 1
        else:
            state.pending_role = raw_role
            state.pending_count = 1

        if state.pending_count >= min_frames:
            state.committed_role = raw_role
            state.stable_count = state.pending_count
            state.pending_role = None
            state.pending_count = 0
            return (state.committed_role, state.stable_count)

        return (state.committed_role, state.stable_count)

    def associate(
        self,
        track: Track,
        m2_out: M2Output | None,
        cam: CameraModel | None,
        *,
        frame_size: tuple[int, int] | None = None,
        lateral_m: float | None = None,
    ) -> RoleAssociation:
        """Compute lateral offset and hysteresis-filtered lane role for ``track``."""
        lat = lateral_m
        if lat is None and cam is not None:
            size_ok = frame_size is None or cam.matches_size(frame_size[0], frame_size[1])
            if size_ok:
                gp = pixel_to_ground(track.bottom_center[0], track.bottom_center[1], cam)
                if gp is not None:
                    lat = float(gp[0])

        flags: list[str] = []
        if self._m2_is_usable(m2_out):
            assert m2_out is not None
            raw_role = _match_m2_regions(track.bottom_center, m2_out)
            # When the vehicle sits vertically outside M2's ROI band (e.g. closer than
            # bottom_y_frac=0.68 or farther than top_y_frac=0.32), extrapolate its lane
            # from ground-plane lateral offset instead of discarding it as UNKNOWN.
            if raw_role == LaneRole.UNKNOWN and lat is not None:
                raw_role = classify_lateral_band(
                    lat,
                    lane_width_m=self.m3_cfg.lane_width_m,
                    off_road_half_width_lanes=self.m3_cfg.off_road_half_width_lanes,
                    traffic_side=self.traffic_side,
                    road_type=self.road_type,
                )
                flags.append("lane_extrapolated")
        else:
            flags.append("lane_fallback")
            if lat is not None:
                raw_role = classify_lateral_band(
                    lat,
                    lane_width_m=self.m3_cfg.lane_width_m,
                    off_road_half_width_lanes=self.m3_cfg.off_road_half_width_lanes,
                    traffic_side=self.traffic_side,
                    road_type=self.road_type,
                )
            else:
                raw_role = LaneRole.UNKNOWN

        committed, stable_count = self._apply_hysteresis(track.track_id, raw_role)
        return RoleAssociation(
            lane_role=committed,
            raw_role=raw_role,
            lateral_m=lat,
            flags=tuple(flags),
            stable_count=stable_count,
        )
