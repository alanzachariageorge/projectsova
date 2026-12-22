"""Dual-cue monocular distance estimation and conservative fusion (Day 9).

Combines two camera-based distance cues (and NOTHING else — no radar/LiDAR):
  (a) Ground-plane projection from the bounding-box bottom centre (Day 8),
      using point-wise ``cv2.undistortPoints`` and first-order uncertainty.
  (b) Class-width size prior: ``Z = fx * W_class / w_px`` using
      ``config.m3.class_width_m``. Class widths are PRIORS, not measured
      ground truths; the estimator is disabled whenever the bounding box
      touches the frame edge (truncation corrupts ``w_px``).

Fusion rule:
- If calibration is missing, image size mismatches calibration, or the box
  bottom centre lies at/above the horizon: return ``dist_m = None`` with a flag.
- If only ground plane is valid: return the ground-plane estimate.
- If both are valid and agree within ``config.m3.dist_consistency_tol``
  (symmetric relative difference ``|a - b| / ((a + b) / 2)``): compute the
  inverse-variance weighted average and combined sigma.
- If both are valid and disagree beyond ``dist_consistency_tol``: add flag
  ``'dist_inconsistent'``, lower ``conf_scale`` to
  ``config.m3.inconsistent_conf_scale``, and report the SMALLER distance
  for safety (underestimating distance is conservative).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from sova.config import M3Config
from sova.m3_spatial.calibration import CameraModel
from sova.m3_spatial.ground_plane import distance_uncertainty, pixel_to_ground
from sova.types import Track


@dataclass(frozen=True)
class DistanceEstimate:
    """Result of single-cue or fused monocular distance estimation."""

    dist_m: float | None
    sigma_m: float | None
    source: str  # "fused" | "fused_conservative" | "ground_plane" | "none"
    flags: tuple[str, ...]
    lateral_m: float | None = None
    ground_est: tuple[float, float] | None = None  # (Z_m, sigma_m)
    size_est: tuple[float, float] | None = None  # (Z_m, sigma_m)
    conf_scale: float = 1.0


def _bbox_touches_edge(
    xyxy: tuple[float, float, float, float],
    frame_size: tuple[int, int],
    margin_px: float,
) -> bool:
    w, h = frame_size
    x1, y1, x2, y2 = xyxy
    m = max(0.0, float(margin_px))
    return (
        x1 <= m
        or y1 <= m
        or x2 >= (float(w - 1) - m)
        or y2 >= (float(h - 1) - m)
    )


def estimate_ground_plane_distance(
    bottom_center: tuple[float, float],
    cam: CameraModel | None,
    pixel_sigma_px: float,
    *,
    frame_size: tuple[int, int] | None = None,
) -> tuple[float | None, float | None, float | None, tuple[str, ...]]:
    """Estimate ``(X_lat, Z, sigma_Z, flags)`` from the road-plane projection."""
    if cam is None:
        return (None, None, None, ("no_calibration",))
    if frame_size is not None and not cam.matches_size(frame_size[0], frame_size[1]):
        return (None, None, None, ("calib_size_mismatch",))

    u, v = bottom_center
    ground_pt = pixel_to_ground(u, v, cam)
    if ground_pt is None:
        return (None, None, None, ("above_horizon",))

    X, Z = ground_pt
    if not (math.isfinite(Z) and Z > 0.0 and math.isfinite(X)):
        return (None, None, None, ("above_horizon",))

    sigma_z = distance_uncertainty(Z, pixel_sigma_px, cam, X=X)
    if sigma_z is None or not (math.isfinite(sigma_z) and sigma_z >= 0.0):
        return (X, Z, None, ("sigma_invalid",))

    return (X, Z, float(sigma_z), ())


def estimate_size_prior_distance(
    track: Track,
    cam: CameraModel | None,
    m3_cfg: M3Config,
    frame_size: tuple[int, int],
) -> tuple[float | None, float | None, tuple[str, ...]]:
    """Estimate ``(Z, sigma_Z, flags)`` from class-width prior ``fx * W / w_px``."""
    if cam is None:
        return (None, None, ("no_calibration",))
    if not cam.matches_size(frame_size[0], frame_size[1]):
        return (None, None, ("calib_size_mismatch",))

    class_w = m3_cfg.class_width_m.get(track.cls_name)
    if class_w is None or class_w <= 0.0:
        return (None, None, ("unknown_class_width",))

    if _bbox_touches_edge(track.xyxy, frame_size, m3_cfg.edge_margin_px):
        return (None, None, ("box_truncated",))

    w_px = float(track.xyxy[2] - track.xyxy[0])
    if not (math.isfinite(w_px) and w_px > 1.0):
        return (None, None, ("invalid_bbox",))

    z_size = (cam.fx * float(class_w)) / w_px
    if not (math.isfinite(z_size) and z_size > 0.0):
        return (None, None, ("invalid_bbox",))

    rel_prior = float(m3_cfg.size_prior_rel_sigma)
    rel_px = float(m3_cfg.bbox_width_sigma_px) / w_px
    sigma_size = z_size * math.sqrt(rel_prior * rel_prior + rel_px * rel_px)
    return (float(z_size), float(sigma_size), ())


def fuse_distance_estimates(
    ground_est: tuple[float, float] | None,
    size_est: tuple[float, float] | None,
    m3_cfg: M3Config,
    *,
    lateral_m: float | None = None,
    gp_flags: tuple[str, ...] = (),
    sz_flags: tuple[str, ...] = (),
) -> DistanceEstimate:
    """Fuse ground-plane and size-prior estimates with conservative mismatch handling."""
    # Safety contract: above-horizon or uncalibrated frames return dist_m = None.
    if ground_est is None:
        all_flags = tuple(dict.fromkeys((*gp_flags, *sz_flags)))
        return DistanceEstimate(
            dist_m=None,
            sigma_m=None,
            source="none",
            flags=all_flags if all_flags else ("no_distance",),
            lateral_m=lateral_m,
            ground_est=None,
            size_est=size_est,
            conf_scale=0.0,
        )

    z_gp, sig_gp = ground_est
    if size_est is None:
        all_flags = tuple(dict.fromkeys((*gp_flags, *sz_flags)))
        return DistanceEstimate(
            dist_m=float(z_gp),
            sigma_m=float(sig_gp),
            source="ground_plane",
            flags=all_flags,
            lateral_m=lateral_m,
            ground_est=ground_est,
            size_est=None,
            conf_scale=1.0,
        )

    z_sz, sig_sz = size_est
    mean_z = 0.5 * (z_gp + z_sz)
    rel_diff = abs(z_gp - z_sz) / max(mean_z, 1e-6)

    if rel_diff > float(m3_cfg.dist_consistency_tol):
        # Conservative safety choice: report the SMALLER distance and its sigma.
        if z_gp <= z_sz:
            chosen_z, chosen_sig = z_gp, sig_gp
        else:
            chosen_z, chosen_sig = z_sz, sig_sz
        all_flags = tuple(dict.fromkeys((*gp_flags, *sz_flags, "dist_inconsistent")))
        return DistanceEstimate(
            dist_m=float(chosen_z),
            sigma_m=float(chosen_sig),
            source="fused_conservative",
            flags=all_flags,
            lateral_m=lateral_m,
            ground_est=ground_est,
            size_est=size_est,
            conf_scale=float(m3_cfg.inconsistent_conf_scale),
        )

    # Consistent cues: inverse-variance weighted average.
    eps_var = 1e-6
    w_gp = 1.0 / max(sig_gp * sig_gp, eps_var)
    w_sz = 1.0 / max(sig_sz * sig_sz, eps_var)
    w_sum = w_gp + w_sz
    z_fused = (w_gp * z_gp + w_sz * z_sz) / w_sum
    sig_fused = math.sqrt(1.0 / w_sum)
    all_flags = tuple(dict.fromkeys((*gp_flags, *sz_flags)))
    return DistanceEstimate(
        dist_m=float(z_fused),
        sigma_m=float(sig_fused),
        source="fused",
        flags=all_flags,
        lateral_m=lateral_m,
        ground_est=ground_est,
        size_est=size_est,
        conf_scale=1.0,
    )


def estimate_vehicle_distance(
    track: Track,
    cam: CameraModel | None,
    m3_cfg: M3Config,
    frame_size: tuple[int, int],
) -> DistanceEstimate:
    """Run ground-plane estimator, size-prior estimator, and fusion for one track."""
    lat_m, z_gp, sig_gp, gp_flags = estimate_ground_plane_distance(
        track.bottom_center,
        cam,
        m3_cfg.pixel_sigma_px,
        frame_size=frame_size,
    )
    ground_est = (
        (z_gp, sig_gp)
        if (z_gp is not None and sig_gp is not None)
        else None
    )

    # Only run size prior if ground plane is valid; keep flags honest otherwise.
    if ground_est is None:
        return fuse_distance_estimates(
            None,
            None,
            m3_cfg,
            lateral_m=lat_m,
            gp_flags=gp_flags,
        )

    z_sz, sig_sz, sz_flags = estimate_size_prior_distance(track, cam, m3_cfg, frame_size)
    size_est = (
        (z_sz, sig_sz)
        if (z_sz is not None and sig_sz is not None)
        else None
    )
    return fuse_distance_estimates(
        ground_est,
        size_est,
        m3_cfg,
        lateral_m=lat_m,
        gp_flags=gp_flags,
        sz_flags=sz_flags,
    )
