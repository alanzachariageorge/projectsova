"""Shared SOVA data contracts (contract v1).

Implements EXACTLY sections 2 and 3 of docs/INTERFACES.md.
Any change here must update docs/INTERFACES.md and tests in the same commit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Section 2: Enums and mappings
# ---------------------------------------------------------------------------


class Decision(str, Enum):
    SAFE = "SAFE"
    UNSAFE = "UNSAFE"
    UNCERTAIN = "UNCERTAIN"


class Led(str, Enum):
    GREEN = "GREEN"
    RED = "RED"
    WHITE = "WHITE"


LED_TO_CODE: dict[Led, str] = {
    Led.GREEN: "G",
    Led.RED: "R",
    Led.WHITE: "W",
}

CODE_TO_LED: dict[str, Led] = {v: k for k, v in LED_TO_CODE.items()}

DECISION_TO_LED: dict[Decision, Led] = {
    Decision.SAFE: Led.GREEN,
    Decision.UNSAFE: Led.RED,
    Decision.UNCERTAIN: Led.WHITE,
}


class LaneRole(str, Enum):
    EGO_AHEAD = "EGO_AHEAD"
    OPPOSITE = "OPPOSITE"
    ADJACENT_SAME = "ADJACENT_SAME"
    OFF_ROAD = "OFF_ROAD"
    UNKNOWN = "UNKNOWN"


class Direction(str, Enum):
    ONCOMING = "ONCOMING"
    SAME_DIR = "SAME_DIR"
    STATIONARY = "STATIONARY"
    UNKNOWN = "UNKNOWN"


class TrackState(str, Enum):
    tentative = "tentative"
    confirmed = "confirmed"
    lost = "lost"


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

_VALID_LANE_REGION_ROLES = frozenset({"EGO", "OPPOSITE", "ADJACENT_SAME", "UNKNOWN"})
_VALID_EGO_SPEED_SOURCES = frozenset({"manual", "file", "gps", "none"})


def _check_bool(name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")


def _check_int(name: str, value: Any, *, min_value: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if min_value is not None and int(value) < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")


def _check_finite_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value}")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fval}")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fval}")


def _check_conf(name: str, value: Any) -> None:
    _check_finite_float(name, value, min_value=0.0, max_value=1.0)


def _check_xyxy(name: str, xyxy: tuple[float, float, float, float]) -> None:
    if not isinstance(xyxy, tuple) or len(xyxy) != 4:
        raise ValueError(f"{name} must be a 4-tuple (x1, y1, x2, y2)")
    for i, coord in enumerate(xyxy):
        _check_finite_float(f"{name}[{i}]", coord)
    x1, y1, x2, y2 = xyxy
    if x2 < x1 or y2 < y1:
        raise ValueError(f"{name} must satisfy x1 <= x2 and y1 <= y2, got {xyxy}")


def _check_point2(name: str, pt: tuple[float, float]) -> None:
    if not isinstance(pt, tuple) or len(pt) != 2:
        raise ValueError(f"{name} must be a 2-tuple (x, y)")
    _check_finite_float(f"{name}[0]", pt[0])
    _check_finite_float(f"{name}[1]", pt[1])


def _check_points_2d(name: str, arr: Any) -> None:
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{name} must be a numpy.ndarray, got {type(arr).__name__}")
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2), got {arr.shape}")


# ---------------------------------------------------------------------------
# Section 3: Data types (frozen dataclasses, exact fields, no extras)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FramePacket:
    frame_id: int
    t: float
    image: np.ndarray
    source_id: str

    def __post_init__(self) -> None:
        _check_int("frame_id", self.frame_id, min_value=0)
        _check_finite_float("t", self.t)
        if not isinstance(self.image, np.ndarray):
            raise ValueError(f"image must be a numpy.ndarray, got {type(self.image).__name__}")
        if self.image.ndim != 3 or self.image.shape[2] != 3 or self.image.dtype != np.uint8:
            raise ValueError(
                f"image must have shape (H, W, 3) and dtype uint8, "
                f"got shape={self.image.shape}, dtype={self.image.dtype}"
            )
        if not isinstance(self.source_id, str):
            raise ValueError(f"source_id must be a str, got {type(self.source_id).__name__}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": int(self.frame_id),
            "t": float(self.t),
            "image_shape": [int(d) for d in self.image.shape],
            "image_dtype": str(self.image.dtype),
            "source_id": self.source_id,
        }


@dataclass(frozen=True)
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    xyxy: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        _check_int("cls_id", self.cls_id, min_value=0)
        if not isinstance(self.cls_name, str):
            raise ValueError(f"cls_name must be a str, got {type(self.cls_name).__name__}")
        _check_conf("conf", self.conf)
        _check_xyxy("xyxy", self.xyxy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cls_id": int(self.cls_id),
            "cls_name": self.cls_name,
            "conf": float(self.conf),
            "xyxy": [float(v) for v in self.xyxy],
        }


@dataclass(frozen=True)
class Track:
    track_id: int
    cls_name: str
    conf: float
    xyxy: tuple[float, float, float, float]
    bottom_center: tuple[float, float]
    history: tuple[tuple[float, float, float], ...]
    state: TrackState
    age: int
    hits: int
    time_since_update: int
    frame_id: int
    t: float

    def __post_init__(self) -> None:
        _check_int("track_id", self.track_id, min_value=0)
        if not isinstance(self.cls_name, str):
            raise ValueError(f"cls_name must be a str, got {type(self.cls_name).__name__}")
        _check_conf("conf", self.conf)
        _check_xyxy("xyxy", self.xyxy)
        _check_point2("bottom_center", self.bottom_center)
        if not isinstance(self.history, tuple):
            raise ValueError("history must be a tuple of (t, x, y) tuples")
        for idx, item in enumerate(self.history):
            if not isinstance(item, tuple) or len(item) != 3:
                raise ValueError(f"history[{idx}] must be a 3-tuple (t, x, y)")
            _check_finite_float(f"history[{idx}][0]", item[0])
            _check_finite_float(f"history[{idx}][1]", item[1])
            _check_finite_float(f"history[{idx}][2]", item[2])
        if not isinstance(self.state, TrackState):
            raise ValueError(f"state must be a TrackState, got {type(self.state).__name__}")
        _check_int("age", self.age, min_value=0)
        _check_int("hits", self.hits, min_value=0)
        _check_int("time_since_update", self.time_since_update, min_value=0)
        _check_int("frame_id", self.frame_id, min_value=0)
        _check_finite_float("t", self.t)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": int(self.track_id),
            "cls_name": self.cls_name,
            "conf": float(self.conf),
            "xyxy": [float(v) for v in self.xyxy],
            "bottom_center": [float(v) for v in self.bottom_center],
            "history": [[float(x) for x in item] for item in self.history],
            "state": self.state.value,
            "age": int(self.age),
            "hits": int(self.hits),
            "time_since_update": int(self.time_since_update),
            "frame_id": int(self.frame_id),
            "t": float(self.t),
        }


@dataclass(frozen=True)
class M1Output:
    frame_id: int
    t: float
    tracks: list[Track]
    n_detections: int
    latency_ms: float
    ok: bool

    def __post_init__(self) -> None:
        _check_int("frame_id", self.frame_id, min_value=0)
        _check_finite_float("t", self.t)
        if not isinstance(self.tracks, list) or not all(
            isinstance(tr, Track) for tr in self.tracks
        ):
            raise ValueError("tracks must be a list of Track instances")
        _check_int("n_detections", self.n_detections, min_value=0)
        _check_finite_float("latency_ms", self.latency_ms, min_value=0.0)
        _check_bool("ok", self.ok)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": int(self.frame_id),
            "t": float(self.t),
            "tracks": [tr.to_dict() for tr in self.tracks],
            "n_detections": int(self.n_detections),
            "latency_ms": float(self.latency_ms),
            "ok": self.ok,
        }


@dataclass(frozen=True)
class LaneBoundary:
    idx: int
    points: np.ndarray
    poly: tuple[float, ...]
    conf: float
    synthetic: bool

    def __post_init__(self) -> None:
        _check_int("idx", self.idx, min_value=0)
        _check_points_2d("points", self.points)
        if not isinstance(self.poly, tuple):
            raise ValueError("poly must be a tuple of floats")
        for i, coeff in enumerate(self.poly):
            _check_finite_float(f"poly[{i}]", coeff)
        _check_conf("conf", self.conf)
        _check_bool("synthetic", self.synthetic)

    def to_dict(self) -> dict[str, Any]:
        return {
            "idx": int(self.idx),
            "points": self.points.tolist(),
            "poly": [float(c) for c in self.poly],
            "conf": float(self.conf),
            "synthetic": self.synthetic,
        }


@dataclass(frozen=True)
class LaneRegion:
    region_id: int
    polygon: np.ndarray
    left_boundary: int | None
    right_boundary: int | None
    role: str

    def __post_init__(self) -> None:
        _check_int("region_id", self.region_id, min_value=0)
        _check_points_2d("polygon", self.polygon)
        if self.left_boundary is not None:
            _check_int("left_boundary", self.left_boundary, min_value=0)
        if self.right_boundary is not None:
            _check_int("right_boundary", self.right_boundary, min_value=0)
        if self.role not in _VALID_LANE_REGION_ROLES:
            raise ValueError(
                f"role must be one of {sorted(_VALID_LANE_REGION_ROLES)}, got {self.role!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_id": int(self.region_id),
            "polygon": self.polygon.tolist(),
            "left_boundary": None if self.left_boundary is None else int(self.left_boundary),
            "right_boundary": None if self.right_boundary is None else int(self.right_boundary),
            "role": self.role,
        }


@dataclass(frozen=True)
class M2Output:
    frame_id: int
    t: float
    boundaries: list[LaneBoundary]
    regions: list[LaneRegion]
    ego_region_id: int | None
    lane_conf: float
    ego_ref_x_bottom: float
    synthetic: bool
    backend: str
    age_frames: int
    latency_ms: float
    ok: bool

    def __post_init__(self) -> None:
        _check_int("frame_id", self.frame_id, min_value=0)
        _check_finite_float("t", self.t)
        if not isinstance(self.boundaries, list) or not all(
            isinstance(b, LaneBoundary) for b in self.boundaries
        ):
            raise ValueError("boundaries must be a list of LaneBoundary instances")
        if not isinstance(self.regions, list) or not all(
            isinstance(r, LaneRegion) for r in self.regions
        ):
            raise ValueError("regions must be a list of LaneRegion instances")
        if self.ego_region_id is not None:
            _check_int("ego_region_id", self.ego_region_id, min_value=0)
        _check_conf("lane_conf", self.lane_conf)
        _check_finite_float("ego_ref_x_bottom", self.ego_ref_x_bottom)
        _check_bool("synthetic", self.synthetic)
        if not isinstance(self.backend, str):
            raise ValueError(f"backend must be a str, got {type(self.backend).__name__}")
        _check_int("age_frames", self.age_frames, min_value=0)
        _check_finite_float("latency_ms", self.latency_ms, min_value=0.0)
        _check_bool("ok", self.ok)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": int(self.frame_id),
            "t": float(self.t),
            "boundaries": [b.to_dict() for b in self.boundaries],
            "regions": [r.to_dict() for r in self.regions],
            "ego_region_id": None if self.ego_region_id is None else int(self.ego_region_id),
            "lane_conf": float(self.lane_conf),
            "ego_ref_x_bottom": float(self.ego_ref_x_bottom),
            "synthetic": self.synthetic,
            "backend": self.backend,
            "age_frames": int(self.age_frames),
            "latency_ms": float(self.latency_ms),
            "ok": self.ok,
        }


@dataclass(frozen=True)
class VehicleState:
    track_id: int
    cls_name: str
    lane_role: LaneRole
    lateral_m: float | None
    dist_m: float | None
    dist_sigma_m: float | None
    dist_filtered_m: float | None
    v_rel_mps: float | None
    ttc_s: float | None
    ttc_valid: bool
    direction: Direction
    est_conf: float
    flags: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_int("track_id", self.track_id, min_value=0)
        if not isinstance(self.cls_name, str):
            raise ValueError(f"cls_name must be a str, got {type(self.cls_name).__name__}")
        if not isinstance(self.lane_role, LaneRole):
            raise ValueError(f"lane_role must be a LaneRole, got {type(self.lane_role).__name__}")
        if self.lateral_m is not None:
            _check_finite_float("lateral_m", self.lateral_m)
        if self.dist_m is not None:
            _check_finite_float("dist_m", self.dist_m, min_value=0.0)
        if self.dist_sigma_m is not None:
            _check_finite_float("dist_sigma_m", self.dist_sigma_m, min_value=0.0)
        if self.dist_filtered_m is not None:
            _check_finite_float("dist_filtered_m", self.dist_filtered_m, min_value=0.0)
        if self.v_rel_mps is not None:
            _check_finite_float("v_rel_mps", self.v_rel_mps)
        _check_bool("ttc_valid", self.ttc_valid)
        if self.ttc_s is not None:
            _check_finite_float("ttc_s", self.ttc_s, min_value=0.0)
        if self.ttc_valid and self.ttc_s is None:
            raise ValueError("ttc_s must not be None when ttc_valid is True")
        if not isinstance(self.direction, Direction):
            raise ValueError(f"direction must be a Direction, got {type(self.direction).__name__}")
        _check_conf("est_conf", self.est_conf)
        if not isinstance(self.flags, tuple) or not all(isinstance(f, str) for f in self.flags):
            raise ValueError("flags must be a tuple of strings")

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": int(self.track_id),
            "cls_name": self.cls_name,
            "lane_role": self.lane_role.value,
            "lateral_m": None if self.lateral_m is None else float(self.lateral_m),
            "dist_m": None if self.dist_m is None else float(self.dist_m),
            "dist_sigma_m": None if self.dist_sigma_m is None else float(self.dist_sigma_m),
            "dist_filtered_m": (
                None if self.dist_filtered_m is None else float(self.dist_filtered_m)
            ),
            "v_rel_mps": None if self.v_rel_mps is None else float(self.v_rel_mps),
            "ttc_s": None if self.ttc_s is None else float(self.ttc_s),
            "ttc_valid": self.ttc_valid,
            "direction": self.direction.value,
            "est_conf": float(self.est_conf),
            "flags": list(self.flags),
        }


@dataclass(frozen=True)
class SceneSummary:
    nearest_oncoming: VehicleState | None
    lead_ahead: VehicleState | None
    recent_oncoming_lost: bool
    n_oncoming: int

    def __post_init__(self) -> None:
        if self.nearest_oncoming is not None and not isinstance(
            self.nearest_oncoming, VehicleState
        ):
            raise ValueError("nearest_oncoming must be a VehicleState or None")
        if self.lead_ahead is not None and not isinstance(self.lead_ahead, VehicleState):
            raise ValueError("lead_ahead must be a VehicleState or None")
        _check_bool("recent_oncoming_lost", self.recent_oncoming_lost)
        _check_int("n_oncoming", self.n_oncoming, min_value=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nearest_oncoming": (
                None if self.nearest_oncoming is None else self.nearest_oncoming.to_dict()
            ),
            "lead_ahead": None if self.lead_ahead is None else self.lead_ahead.to_dict(),
            "recent_oncoming_lost": self.recent_oncoming_lost,
            "n_oncoming": int(self.n_oncoming),
        }


@dataclass(frozen=True)
class EgoSpeed:
    mps: float | None
    t: float
    source: str
    valid: bool

    def __post_init__(self) -> None:
        if self.mps is not None:
            _check_finite_float("mps", self.mps, min_value=0.0)
        _check_finite_float("t", self.t)
        if self.source not in _VALID_EGO_SPEED_SOURCES:
            raise ValueError(
                f"source must be one of {sorted(_VALID_EGO_SPEED_SOURCES)}, got {self.source!r}"
            )
        _check_bool("valid", self.valid)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mps": None if self.mps is None else float(self.mps),
            "t": float(self.t),
            "source": self.source,
            "valid": self.valid,
        }


@dataclass(frozen=True)
class M3Output:
    frame_id: int
    t: float
    vehicles: list[VehicleState]
    scene: SceneSummary
    ego_speed: EgoSpeed
    calib_ok: bool
    image_quality: float
    latency_ms: float
    ok: bool

    def __post_init__(self) -> None:
        _check_int("frame_id", self.frame_id, min_value=0)
        _check_finite_float("t", self.t)
        if not isinstance(self.vehicles, list) or not all(
            isinstance(v, VehicleState) for v in self.vehicles
        ):
            raise ValueError("vehicles must be a list of VehicleState instances")
        if not isinstance(self.scene, SceneSummary):
            raise ValueError("scene must be a SceneSummary instance")
        if not isinstance(self.ego_speed, EgoSpeed):
            raise ValueError("ego_speed must be an EgoSpeed instance")
        _check_bool("calib_ok", self.calib_ok)
        _check_conf("image_quality", self.image_quality)
        _check_finite_float("latency_ms", self.latency_ms, min_value=0.0)
        _check_bool("ok", self.ok)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": int(self.frame_id),
            "t": float(self.t),
            "vehicles": [v.to_dict() for v in self.vehicles],
            "scene": self.scene.to_dict(),
            "ego_speed": self.ego_speed.to_dict(),
            "calib_ok": self.calib_ok,
            "image_quality": float(self.image_quality),
            "latency_ms": float(self.latency_ms),
            "ok": self.ok,
        }


@dataclass(frozen=True)
class M4Output:
    frame_id: int
    t: float
    raw: Decision
    final: Decision
    risk: float
    confidence: float
    d_required_m: float | None
    d_available_m: float | None
    reasons: tuple[str, ...]
    fsm_state: str
    ok: bool

    def __post_init__(self) -> None:
        _check_int("frame_id", self.frame_id, min_value=0)
        _check_finite_float("t", self.t)
        if not isinstance(self.raw, Decision):
            raise ValueError(f"raw must be a Decision, got {type(self.raw).__name__}")
        if not isinstance(self.final, Decision):
            raise ValueError(f"final must be a Decision, got {type(self.final).__name__}")
        _check_conf("risk", self.risk)
        _check_conf("confidence", self.confidence)
        if self.d_required_m is not None:
            _check_finite_float("d_required_m", self.d_required_m, min_value=0.0)
        if self.d_available_m is not None:
            _check_finite_float("d_available_m", self.d_available_m, min_value=0.0)
        if not isinstance(self.reasons, tuple) or not all(isinstance(r, str) for r in self.reasons):
            raise ValueError("reasons must be a tuple of strings")
        if not isinstance(self.fsm_state, str):
            raise ValueError(f"fsm_state must be a str, got {type(self.fsm_state).__name__}")
        _check_bool("ok", self.ok)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": int(self.frame_id),
            "t": float(self.t),
            "raw": self.raw.value,
            "final": self.final.value,
            "risk": float(self.risk),
            "confidence": float(self.confidence),
            "d_required_m": None if self.d_required_m is None else float(self.d_required_m),
            "d_available_m": None if self.d_available_m is None else float(self.d_available_m),
            "reasons": list(self.reasons),
            "fsm_state": self.fsm_state,
            "ok": self.ok,
        }
