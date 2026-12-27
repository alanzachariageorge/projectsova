"""Day 9 M3 vehicle overlay helper and state assembly (no Kalman/v_rel/TTC)."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from sova.config import SovaConfig
from sova.m3_spatial.association import LaneAssociator
from sova.m3_spatial.calibration import CameraModel
from sova.m3_spatial.direction import DirectionClassifier
from sova.m3_spatial.distance import estimate_vehicle_distance
from sova.types import Direction, LaneRole, M1Output, M2Output, Track, VehicleState

_FONT = cv2.FONT_HERSHEY_SIMPLEX

_ROLE_BGR: dict[LaneRole, tuple[int, int, int]] = {
    LaneRole.OPPOSITE: (40, 60, 240),       # red-orange
    LaneRole.EGO_AHEAD: (60, 210, 60),      # green
    LaneRole.ADJACENT_SAME: (230, 160, 40), # blue
    LaneRole.OFF_ROAD: (140, 140, 140),     # grey
    LaneRole.UNKNOWN: (0, 210, 230),        # amber
}

_DIRECTION_SHORT: dict[Direction, str] = {
    Direction.ONCOMING: "ONC",
    Direction.SAME_DIR: "SAME",
    Direction.STATIONARY: "STAT",
    Direction.UNKNOWN: "UNK",
}


class Day9SpatialEstimator:
    """Thin Day 9 wrapper combining association, fused distance, and direction.

    Leaves ``dist_filtered_m``, ``v_rel_mps``, and ``ttc_s`` as ``None``
    (``ttc_valid=False``) until Day 10 adds Kalman filtering and TTC.
    """

    def __init__(self, cfg: SovaConfig) -> None:
        self.cfg = cfg
        self.associator = LaneAssociator(
            cfg.m3,
            lane_conf_min=cfg.m2.lane_conf_min,
            traffic_side=cfg.traffic_side,
            road_type=cfg.road_type,
        )
        self.direction_clf = DirectionClassifier(cfg.m3)

    def reset(self) -> None:
        self.associator.reset()
        self.direction_clf.reset()

    def process_tracks(
        self,
        m1_out: M1Output,
        m2_out: M2Output | None,
        cam: CameraModel | None,
        frame_size: tuple[int, int],
    ) -> list[VehicleState]:
        """Build Day 9 ``VehicleState`` records for every track in ``m1_out``."""
        active_ids = [tr.track_id for tr in m1_out.tracks]
        self.associator.prune(active_ids)
        self.direction_clf.prune(active_ids)

        vehicles: list[VehicleState] = []
        for tr in m1_out.tracks:
            dist_est = estimate_vehicle_distance(tr, cam, self.cfg.m3, frame_size)
            role_assoc = self.associator.associate(
                tr,
                m2_out,
                cam,
                frame_size=frame_size,
                lateral_m=dist_est.lateral_m,
            )
            dir_res = self.direction_clf.update(tr, role_assoc.lane_role, dist_est.dist_m)

            flags = tuple(
                dict.fromkeys((*role_assoc.flags, *dist_est.flags, *dir_res.flags))
            )

            # Day 9 preliminary confidence (Day 10 replaces with full formula).
            if dist_est.dist_m is None:
                est_conf = 0.0
            else:
                conf = float(tr.conf) * float(dist_est.conf_scale)
                if "lane_fallback" in role_assoc.flags:
                    conf *= float(self.cfg.m3.lane_fallback_conf_scale)
                est_conf = float(max(0.0, min(1.0, conf)))

            vehicles.append(
                VehicleState(
                    track_id=tr.track_id,
                    cls_name=tr.cls_name,
                    lane_role=role_assoc.lane_role,
                    lateral_m=role_assoc.lateral_m,
                    dist_m=dist_est.dist_m,
                    dist_sigma_m=dist_est.sigma_m,
                    dist_filtered_m=None,
                    v_rel_mps=None,
                    ttc_s=None,
                    ttc_valid=False,
                    direction=dir_res.direction,
                    est_conf=est_conf,
                    flags=flags,
                )
            )
        return vehicles


def format_vehicle_label(vs: VehicleState) -> str:
    """Format a compact HUD label showing ID, role, distance, v_rel, TTC, and direction."""
    if vs.dist_filtered_m is not None:
        dist_txt = f"{vs.dist_filtered_m:.1f}m"
    elif vs.dist_m is not None:
        if vs.dist_sigma_m is not None:
            dist_txt = f"{vs.dist_m:.1f}+-{vs.dist_sigma_m:.1f}m"
        else:
            dist_txt = f"{vs.dist_m:.1f}m"
    else:
        dist_txt = "n/a"

    parts = [f"#{vs.track_id}", vs.lane_role.value, dist_txt]
    if vs.v_rel_mps is not None:
        parts.append(f"v={vs.v_rel_mps:+.1f}m/s")
    if vs.ttc_valid and vs.ttc_s is not None:
        parts.append(f"TTC={vs.ttc_s:.1f}s")
    elif vs.v_rel_mps is not None:
        parts.append("TTC=-")
    parts.append(_DIRECTION_SHORT.get(vs.direction, "UNK"))
    label = " ".join(parts)

    key_flags = [
        tag
        for tag in (
            "dist_inconsistent",
            "lane_fallback",
            "above_horizon",
            "no_calibration",
            "calib_size_mismatch",
            "occluded",
            "kf_outlier_rejected",
        )
        if tag in vs.flags
    ]
    if key_flags:
        short_map = {
            "dist_inconsistent": "INC",
            "lane_fallback": "LFB",
            "above_horizon": "ABV",
            "no_calibration": "NOCAL",
            "calib_size_mismatch": "SZMIS",
            "occluded": "OCC",
            "kf_outlier_rejected": "OUT",
        }
        label += " [" + ",".join(short_map[k] for k in key_flags) + "]"
    return label


def draw_vehicles(
    frame: np.ndarray,
    tracks: Sequence[Track],
    vehicles: Sequence[VehicleState],
    *,
    thickness: int = 2,
    font_scale: float = 0.50,
) -> np.ndarray:
    """Draw tracked boxes labelled with ID, lane role, distance, sigma, and direction."""
    h, w = frame.shape[:2]
    track_map = {tr.track_id: tr for tr in tracks}

    for vs in vehicles:
        tr = track_map.get(vs.track_id)
        if tr is None:
            continue
        color = _ROLE_BGR.get(vs.lane_role, _ROLE_BGR[LaneRole.UNKNOWN])
        x1, y1, x2, y2 = (int(round(v)) for v in tr.xyxy)
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        bcx = max(0, min(w - 1, int(round(tr.bottom_center[0]))))
        bcy = max(0, min(h - 1, int(round(tr.bottom_center[1]))))
        cv2.circle(frame, (bcx, bcy), 4, color, -1, cv2.LINE_AA)

        label = format_vehicle_label(vs)
        (tw, th), baseline = cv2.getTextSize(label, _FONT, font_scale, 1)
        pad = 3
        ly2 = y1 if y1 - (th + baseline + 2 * pad) >= 0 else min(h, y1 + th + baseline + 2 * pad)
        ly1 = max(0, ly2 - (th + baseline + 2 * pad))
        lx2 = min(w, x1 + tw + 2 * pad)
        cv2.rectangle(frame, (x1, ly1), (lx2, ly2), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + pad, ly2 - baseline - pad),
            _FONT,
            font_scale,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    return frame
