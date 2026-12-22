"""Flat-road ground-plane projection and first-order uncertainty (Day 8).

Model assumptions (documented in docs/CALIBRATION.md):
- Flat planar road ahead of the camera.
- Roll angle is assumed to be 0.0 rad.
- Pitch angle ``pitch_rad`` is positive when the camera tilts downward toward
  the road.
- Points are undistorted individually with ``cv2.undistortPoints``; whole frames
  are never undistorted.
"""

from __future__ import annotations

import math
from typing import Callable

import cv2
import numpy as np

from sova.m3_spatial.calibration import CameraModel, try_load_camera_model


def _undistort_point(u: float, v: float, cam: CameraModel) -> tuple[float, float] | None:
    """Return undistorted normalized coordinates ``(xn, yn)`` for pixel ``(u, v)``."""
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
    undist = cv2.undistortPoints(pt, cam.K, cam.dist)
    xn = float(undist[0, 0, 0])
    yn = float(undist[0, 0, 1])
    if not (math.isfinite(xn) and math.isfinite(yn)):
        return None
    return (xn, yn)


def _pixel_to_ground_normalized(
    xn: float,
    yn: float,
    cam: CameraModel,
) -> tuple[float, float] | None:
    """Intersect an undistorted normalized ray ``(xn, yn, 1)`` with the road plane."""
    cos_p = math.cos(cam.pitch_rad)
    sin_p = math.sin(cam.pitch_rad)

    # Rotate ray from camera frame (x right, y down, z forward) into road frame
    # (X_rel right, Y_rel down, Z forward). Camera tilted down by pitch_rad.
    dx = xn
    dy = yn * cos_p + sin_p
    dz = -yn * sin_p + cos_p

    # Horizontal or upward ray never intersects the ground plane ahead.
    if dy <= 1e-6:
        return None

    scale = cam.h_cam_m / dy
    Z = scale * dz
    if Z <= 0.0 or not math.isfinite(Z):
        return None

    X = scale * dx + cam.lateral_offset_m
    if not math.isfinite(X):
        return None
    return (float(X), float(Z))


def pixel_to_ground(u: float, v: float, cam: CameraModel) -> tuple[float, float] | None:
    """Project distorted image pixel ``(u, v)`` onto flat road coordinates ``(X, Z)`` metres.

    Returns ``None`` if the pixel lies at/above the horizon, behind the camera,
    or contains non-finite values.
    """
    norm = _undistort_point(u, v, cam)
    if norm is None:
        return None
    return _pixel_to_ground_normalized(norm[0], norm[1], cam)


def ground_to_pixel(X: float, Z: float, cam: CameraModel) -> tuple[float, float] | None:
    """Project flat road coordinates ``(X, Z)`` metres into distorted pixel ``(u, v)``.

    Returns ``None`` if the point lies behind the camera (``z_c <= 0``) or is
    non-finite.
    """
    if not (math.isfinite(X) and math.isfinite(Z)) or Z <= 0.0:
        return None

    X_rel = float(X) - cam.lateral_offset_m
    Y_rel = cam.h_cam_m
    cos_p = math.cos(cam.pitch_rad)
    sin_p = math.sin(cam.pitch_rad)

    # Rotate road-relative point into camera frame.
    x_c = X_rel
    y_c = Y_rel * cos_p - float(Z) * sin_p
    z_c = Y_rel * sin_p + float(Z) * cos_p
    if z_c <= 1e-6 or not math.isfinite(z_c):
        return None

    obj = np.array([[[x_c, y_c, z_c]]], dtype=np.float64)
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)
    img_pts, _ = cv2.projectPoints(obj, rvec, tvec, cam.K, cam.dist)
    u = float(img_pts[0, 0, 0])
    v = float(img_pts[0, 0, 1])
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return (u, v)


def distance_uncertainty(
    Z: float,
    sigma_px: float,
    cam: CameraModel,
    *,
    X: float = 0.0,
    eps_px: float = 0.25,
) -> float | None:
    """Compute first-order forward-distance uncertainty ``sigma_Z`` (metres).

    For ``pitch_rad == 0`` (and ideal closed form):
        sigma_Z = Z^2 * sigma_px / (fy * h_cam_m)

    For ``pitch_rad != 0``, evaluates ``|dZ/dv| * sigma_px`` numerically via
    central finite differences through :func:`ground_to_pixel` and
    :func:`pixel_to_ground`.
    """
    if not (math.isfinite(Z) and math.isfinite(sigma_px)) or Z <= 0.0 or sigma_px < 0.0:
        return None

    if abs(cam.pitch_rad) < 1e-9:
        return float((Z * Z * sigma_px) / (cam.fy * cam.h_cam_m))

    px = ground_to_pixel(X, Z, cam)
    if px is None:
        return None
    u, v = px
    step = max(1e-3, float(eps_px))
    g_minus = pixel_to_ground(u, v - step, cam)
    g_plus = pixel_to_ground(u, v + step, cam)
    if g_minus is not None and g_plus is not None:
        dZ_dv = abs(g_minus[1] - g_plus[1]) / (2.0 * step)
        return float(dZ_dv * sigma_px)
    if g_plus is not None:
        dZ_dv = abs(Z - g_plus[1]) / step
        return float(dZ_dv * sigma_px)
    # Fallback closed form if finite-difference point steps above horizon.
    return float(((Z * Z + cam.h_cam_m * cam.h_cam_m) * sigma_px) / (cam.fy * cam.h_cam_m))


def calibrated_ego_ref_x_bottom(
    cam: CameraModel,
    *,
    img_width: int | None = None,
    img_height: int | None = None,
) -> float | None:
    """Return the bottom-row pixel ``x`` of the calibrated vehicle centre line (``X = 0``).

    Returns ``None`` if calibration resolution does not match the frame or if
    the projected point falls outside ``[0, img_width - 1]``.
    """
    w = cam.width if img_width is None else int(img_width)
    h = cam.height if img_height is None else int(img_height)
    if not cam.matches_size(w, h):
        return None

    bottom_y = float(h - 1)
    # Find forward distance Z where the image centre column intersects the road at bottom_y.
    ground_pt = pixel_to_ground(cam.cx, bottom_y, cam)
    if ground_pt is None:
        return None
    Z_bottom = ground_pt[1]
    proj = ground_to_pixel(0.0, Z_bottom, cam)
    if proj is None:
        return None
    u_ego = float(proj[0])
    if not (0.0 <= u_ego <= float(w - 1)):
        return None
    return u_ego


def make_ego_ref_provider(
    calib_path: str,
) -> Callable[[int, int], float | None] | None:
    """Load calibration once and return a ``(w, h) -> ego_x | None`` callback."""
    cam = try_load_camera_model(calib_path)
    if cam is None:
        return None

    def _provider(img_width: int, img_height: int) -> float | None:
        return calibrated_ego_ref_x_bottom(cam, img_width=img_width, img_height=img_height)

    return _provider


def vanishing_point_from_two_lines(
    line1: tuple[tuple[float, float], tuple[float, float]],
    line2: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[float, float] | None:
    """Intersect two 2D lines given as pairs of pixel points."""
    (x1, y1), (x2, y2) = line1
    (x3, y3), (x4, y4) = line2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return None
    t1 = x1 * y2 - y1 * x2
    t2 = x3 * y4 - y3 * x4
    vx = (t1 * (x3 - x4) - (x1 - x2) * t2) / denom
    vy = (t1 * (y3 - y4) - (y1 - y2) * t2) / denom
    if not (math.isfinite(vx) and math.isfinite(vy)):
        return None
    return (float(vx), float(vy))
