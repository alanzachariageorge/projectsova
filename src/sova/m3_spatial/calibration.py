"""Camera calibration model, YAML persistence, and sanity checks (Day 8).

Conventions (matching docs/INTERFACES.md section 1):
- Image coordinates: pixels, origin top-left, x right, y down.
- Road coordinates: metres on the flat road plane; Z forward from the camera's
  ground projection point, X lateral, positive to the RIGHT of the vehicle
  centre line.
- Camera height ``h_cam_m > 0`` above the flat road plane.
- Camera ``lateral_offset_m``: camera lateral position relative to the vehicle
  centre line (positive = camera mounted to the RIGHT of centre).
- Camera ``pitch_rad``: positive when tilted **downward** toward the road, so
  ``horizon_y = cy - fy * tan(pitch_rad)``.
- Camera roll is assumed to be **0.0 rad**. Tilt/banking/vibration violate this
  assumption and must be noted in ``docs/CALIBRATION.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import yaml


class CalibrationError(ValueError):
    """Raised when camera calibration data fails validation or cannot be loaded."""


def horizon_y_from_pitch(cy: float, fy: float, pitch_rad: float) -> float:
    """Compute the undistorted horizon row ``v`` from pitch (positive = tilted down)."""
    return float(cy - fy * math.tan(pitch_rad))


def pitch_from_horizon_y(cy: float, fy: float, horizon_y: float) -> float:
    """Compute camera pitch (radians, positive = tilted down) from horizon row."""
    if fy <= 0.0:
        raise CalibrationError(f"fy must be > 0, got {fy}")
    return float(math.atan2(cy - horizon_y, fy))


def _as_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CalibrationError(f"{name}: expected number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise CalibrationError(f"{name}: must be finite, got {val!r}")
    return f


@dataclass(frozen=True)
class CameraModel:
    """Pinhole + Brown-Conrady distortion camera model and road extrinsics."""

    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]  # (width, height)
    h_cam_m: float
    pitch_rad: float = 0.0
    lateral_offset_m: float = 0.0
    horizon_y: float | None = None
    source: str = "unknown"  # chessboard | nominal_hfov | unknown
    rms_reproj_err_px: float | None = None
    calibrated_on: str | None = None
    extrinsics_set: bool = False
    notes: str = ""
    _horizon_computed: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        k_arr = np.asarray(self.K, dtype=np.float64)
        if k_arr.shape != (3, 3):
            raise CalibrationError(f"K must have shape (3, 3), got {k_arr.shape}")
        if not np.all(np.isfinite(k_arr)):
            raise CalibrationError("K must contain only finite values")

        d_arr = np.asarray(self.dist, dtype=np.float64).reshape(-1)
        if d_arr.size == 0:
            d_arr = np.zeros(5, dtype=np.float64)
        if d_arr.size not in (4, 5, 8, 12, 14):
            raise CalibrationError(
                f"dist must have 4, 5, 8, 12, or 14 coefficients, got {d_arr.size}"
            )
        if not np.all(np.isfinite(d_arr)):
            raise CalibrationError("dist must contain only finite values")

        if len(self.image_size) != 2:
            raise CalibrationError("image_size must be (width, height)")
        w, h = int(self.image_size[0]), int(self.image_size[1])
        if w <= 0 or h <= 0:
            raise CalibrationError(f"image_size must be positive, got ({w}, {h})")

        fx = float(k_arr[0, 0])
        fy = float(k_arr[1, 1])
        cx = float(k_arr[0, 2])
        cy = float(k_arr[1, 2])
        if fx <= 0.0 or fy <= 0.0:
            raise CalibrationError(f"Focal lengths must be > 0, got fx={fx}, fy={fy}")
        if not (0.0 <= cx <= float(w)) or not (0.0 <= cy <= float(h)):
            raise CalibrationError(
                f"Principal point (cx={cx:.1f}, cy={cy:.1f}) outside image bounds ({w}x{h})"
            )

        h_cam = _as_finite_float(self.h_cam_m, "h_cam_m")
        if h_cam <= 0.0:
            raise CalibrationError(f"h_cam_m must be > 0, got {h_cam}")

        pitch = _as_finite_float(self.pitch_rad, "pitch_rad")
        if abs(pitch) >= (math.pi / 2.0 - 1e-3):
            raise CalibrationError(f"pitch_rad out of range (-pi/2, pi/2): {pitch}")

        lat = _as_finite_float(self.lateral_offset_m, "lateral_offset_m")

        expected_hy = horizon_y_from_pitch(cy, fy, pitch)
        if self.horizon_y is None:
            hy = expected_hy
        else:
            hy = _as_finite_float(self.horizon_y, "horizon_y")
            if abs(hy - expected_hy) > 2.0:
                raise CalibrationError(
                    f"horizon_y ({hy:.2f}) inconsistent with pitch_rad ({math.degrees(pitch):.2f} deg "
                    f"-> expected {expected_hy:.2f})"
                )

        if self.rms_reproj_err_px is not None:
            rms = _as_finite_float(self.rms_reproj_err_px, "rms_reproj_err_px")
            if rms < 0.0:
                raise CalibrationError(f"rms_reproj_err_px must be >= 0, got {rms}")

        # Freeze copies so external mutation cannot corrupt the model.
        k_arr.setflags(write=False)
        d_arr.setflags(write=False)
        object.__setattr__(self, "K", k_arr)
        object.__setattr__(self, "dist", d_arr)
        object.__setattr__(self, "image_size", (w, h))
        object.__setattr__(self, "h_cam_m", h_cam)
        object.__setattr__(self, "pitch_rad", pitch)
        object.__setattr__(self, "lateral_offset_m", lat)
        object.__setattr__(self, "horizon_y", hy)
        object.__setattr__(self, "_horizon_computed", hy)

    @property
    def width(self) -> int:
        return self.image_size[0]

    @property
    def height(self) -> int:
        return self.image_size[1]

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])

    @property
    def is_low_accuracy_fallback(self) -> bool:
        return self.source != "chessboard"

    def matches_size(self, width: int, height: int) -> bool:
        return self.image_size == (int(width), int(height))

    def with_extrinsics(
        self,
        *,
        h_cam_m: float,
        pitch_rad: float,
        lateral_offset_m: float | None = None,
        notes: str | None = None,
    ) -> CameraModel:
        """Return a copy with updated road extrinsics and recomputed ``horizon_y``."""
        lat = self.lateral_offset_m if lateral_offset_m is None else float(lateral_offset_m)
        hy = horizon_y_from_pitch(self.cy, self.fy, pitch_rad)
        return CameraModel(
            K=self.K.copy(),
            dist=self.dist.copy(),
            image_size=self.image_size,
            h_cam_m=h_cam_m,
            pitch_rad=pitch_rad,
            lateral_offset_m=lat,
            horizon_y=hy,
            source=self.source,
            rms_reproj_err_px=self.rms_reproj_err_px,
            calibrated_on=date.today().isoformat(),
            extrinsics_set=True,
            notes=self.notes if notes is None else notes,
        )

    @classmethod
    def from_nominal_hfov(
        cls,
        image_size: tuple[int, int],
        hfov_deg: float,
        *,
        h_cam_m: float,
        pitch_rad: float = 0.0,
        lateral_offset_m: float = 0.0,
        notes: str = "Nominal HFOV fallback (lower accuracy; replace with chessboard calibration).",
    ) -> CameraModel:
        """Construct a lower-accuracy ideal pinhole model from a nominal HFOV."""
        w, h = int(image_size[0]), int(image_size[1])
        fov = _as_finite_float(hfov_deg, "hfov_deg")
        if not (10.0 <= fov <= 170.0):
            raise CalibrationError(f"hfov_deg must be in [10, 170], got {fov}")
        fx = float(w) / (2.0 * math.tan(math.radians(fov) / 2.0))
        fy = fx  # assume square pixels
        cx = (w - 1) / 2.0
        cy = (h - 1) / 2.0
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.zeros(5, dtype=np.float64)
        hy = horizon_y_from_pitch(cy, fy, pitch_rad)
        return cls(
            K=K,
            dist=dist,
            image_size=(w, h),
            h_cam_m=h_cam_m,
            pitch_rad=pitch_rad,
            lateral_offset_m=lateral_offset_m,
            horizon_y=hy,
            source="nominal_hfov",
            rms_reproj_err_px=None,
            calibrated_on=date.today().isoformat(),
            extrinsics_set=False,
            notes=notes,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "K": [[float(x) for x in row] for row in self.K],
            "dist": [float(x) for x in self.dist],
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "h_cam_m": float(self.h_cam_m),
            "pitch_rad": float(self.pitch_rad),
            "pitch_deg": float(math.degrees(self.pitch_rad)),
            "roll_rad": 0.0,
            "lateral_offset_m": float(self.lateral_offset_m),
            "horizon_y": float(self._horizon_computed),
            "source": str(self.source),
            "rms_reproj_err_px": None
            if self.rms_reproj_err_px is None
            else float(self.rms_reproj_err_px),
            "calibrated_on": self.calibrated_on,
            "extrinsics_set": bool(self.extrinsics_set),
            "notes": str(self.notes),
        }

    def save_yaml(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False),
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraModel:
        if not isinstance(data, dict):
            raise CalibrationError(f"Expected mapping in calibration YAML, got {type(data).__name__}")
        required = {"K", "dist", "image_size", "h_cam_m"}
        missing = sorted(required - set(data.keys()))
        if missing:
            raise CalibrationError(f"Missing required calibration field(s): {', '.join(missing)}")

        img_sz = data["image_size"]
        if not isinstance(img_sz, (list, tuple)) or len(img_sz) != 2:
            raise CalibrationError("image_size must be a 2-element list [width, height]")
        size = (int(img_sz[0]), int(img_sz[1]))

        pitch_val = data.get("pitch_rad", 0.0)
        hy_val = data.get("horizon_y", None)
        return cls(
            K=np.asarray(data["K"], dtype=np.float64),
            dist=np.asarray(data["dist"], dtype=np.float64),
            image_size=size,
            h_cam_m=float(data["h_cam_m"]),
            pitch_rad=float(pitch_val),
            lateral_offset_m=float(data.get("lateral_offset_m", 0.0)),
            horizon_y=None if hy_val is None else float(hy_val),
            source=str(data.get("source", "unknown")),
            rms_reproj_err_px=(
                None if data.get("rms_reproj_err_px") is None else float(data["rms_reproj_err_px"])
            ),
            calibrated_on=data.get("calibrated_on"),
            extrinsics_set=bool(data.get("extrinsics_set", False)),
            notes=str(data.get("notes", "")),
        )

    @classmethod
    def load_yaml(cls, path: str | Path) -> CameraModel:
        p = Path(path)
        if not p.is_file():
            raise CalibrationError(f"Calibration file not found: {p}")
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise CalibrationError(f"Failed to parse calibration YAML {p}: {exc}") from exc
        if raw is None:
            raise CalibrationError(f"Calibration file is empty: {p}")
        return cls.from_dict(raw)


def try_load_camera_model(path: str | Path) -> CameraModel | None:
    """Return a validated :class:`CameraModel`, or ``None`` if absent or invalid."""
    try:
        return CameraModel.load_yaml(path)
    except Exception:
        return None
