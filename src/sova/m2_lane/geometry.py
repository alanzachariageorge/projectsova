"""M2 lane geometry, region role assignment, smoothing, fallback, and confidence.

Converts internal :class:`RawLanes` polylines into contract-v1
:class:`LaneBoundary`, :class:`LaneRegion`, and :class:`M2Output` objects.

Notes on safety:
- Raw UFLD-v2 existence probabilities (~0.8) must NEVER be used alone as
  ``lane_conf``. :func:`compute_lane_conf` combines existence confidence,
  usable boundary count, quadratic fit residual, temporal stability, and
  hold-age decay.
- When fewer than 2 usable boundaries are detected (and any hold window has
  expired), a virtual ego corridor is synthesized with ``synthetic=True`` and
  ``lane_conf <= config.m2.synthetic.max_conf`` so downstream modules never
  mistake a fallback corridor for a detected lane.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from sova.config import M2Config
from sova.m2_lane.ufld_backend import RawLanes
from sova.types import LaneBoundary, LaneRegion, M2Output


@dataclass(frozen=True)
class _FittedBoundary:
    poly: tuple[float, float, float]
    points: np.ndarray
    conf: float
    residual_px: float
    x_ref: float
    y_lo: float
    y_hi: float

    @property
    def quality_score(self) -> float:
        span = max(1.0, self.y_hi - self.y_lo)
        return self.conf * span / (1.0 + self.residual_px)


def compute_lane_conf(
    *,
    mean_exist_conf: float,
    n_boundaries: int,
    mean_residual_px: float,
    mean_shift_px: float | None,
    hold_age: int,
    synthetic: bool,
    cfg: M2Config,
) -> float:
    """Compute bounded monotonic ``lane_conf`` in ``[0, 1]``.

    Formula (documented in ``docs/ARCHITECTURE.md``):
      c_exist     = clip(mean_exist_conf, 0, 1)
      c_count     = clip(n_boundaries / target_boundaries, 0, 1)
      c_residual  = exp(-max(0, mean_residual_px) / residual_scale_px)
      c_stability = 0.5 if mean_shift_px is None
                    else exp(-max(0, mean_shift_px) / stability_scale_px)
      base_conf   = (w_exist*c_exist + w_count*c_count
                     + w_residual*c_residual + w_stability*c_stability) / w_sum
      decayed     = base_conf * (hold_decay ** max(0, hold_age))

    When ``synthetic=True`` or ``n_boundaries < 2``, the result is capped at
    ``cfg.synthetic.max_conf`` so synthetic corridors remain low-confidence.
    """
    cc = cfg.confidence
    c_exist = float(np.clip(mean_exist_conf, 0.0, 1.0)) if math.isfinite(mean_exist_conf) else 0.0
    c_count = float(np.clip(max(0, int(n_boundaries)) / float(cc.target_boundaries), 0.0, 1.0))
    res = max(0.0, float(mean_residual_px)) if math.isfinite(mean_residual_px) else math.inf
    c_residual = 0.0 if not math.isfinite(res) else math.exp(-res / float(cc.residual_scale_px))

    if mean_shift_px is None:
        c_stability = 0.5
    elif not math.isfinite(mean_shift_px):
        c_stability = 0.0
    else:
        c_stability = math.exp(-max(0.0, float(mean_shift_px)) / float(cc.stability_scale_px))

    w_sum = cc.w_exist + cc.w_count + cc.w_residual + cc.w_stability
    base = (
        cc.w_exist * c_exist
        + cc.w_count * c_count
        + cc.w_residual * c_residual
        + cc.w_stability * c_stability
    ) / w_sum

    if hold_age > 0:
        base *= float(cfg.geometry.hold_decay) ** int(hold_age)

    if synthetic or n_boundaries < 2:
        base = min(base, float(cfg.synthetic.max_conf))

    return float(np.clip(base, 0.0, 1.0))


def _fit_quadratic_normalized(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float] | None:
    """Fit ``x = a*y^2 + b*y + c`` using normalized y for numerical stability."""
    if y.size < 3:
        return None
    y_mean = float(np.mean(y))
    y_std = float(np.std(y))
    if y_std < 1e-6:
        return None
    yn = (y - y_mean) / y_std
    try:
        p2, p1, p0 = np.polyfit(yn, x, deg=2)
    except np.linalg.LinAlgError:
        return None
    if not (math.isfinite(p2) and math.isfinite(p1) and math.isfinite(p0)):
        return None
    # Expand p2*((y - m)/s)^2 + p1*((y - m)/s) + p0 into pixel-space (a, b, c).
    inv_s = 1.0 / y_std
    inv_s2 = inv_s * inv_s
    a = float(p2 * inv_s2)
    b = float(-2.0 * p2 * y_mean * inv_s2 + p1 * inv_s)
    c = float(p2 * y_mean * y_mean * inv_s2 - p1 * y_mean * inv_s + p0)
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return None
    return (a, b, c)


def fit_boundary_ransac(
    points: np.ndarray,
    *,
    img_height: int,
    img_width: int,
    conf: float,
    cfg: M2Config,
    loc_prob: float | None = None,
    source: str = "",
    rng: np.random.Generator | None = None,
) -> _FittedBoundary | None:
    """Filter, resample, and fit a quadratic ``x = f(y)`` with deterministic RANSAC."""
    geo = cfg.geometry
    # Gate low localization-peak softmax from UFLD-v2 (ref_sova GeometryValidator).
    if source == "ufld" and loc_prob is not None and float(loc_prob) < float(geo.min_ufld_loc_prob):
        return None

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < int(geo.min_points):
        return None
    finite_mask = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite_mask]
    if pts.shape[0] < int(geo.min_points):
        return None

    ys = pts[:, 1]
    xs = pts[:, 0]
    y_min = float(np.min(ys))
    y_max = float(np.max(ys))
    if (y_max - y_min) < float(geo.min_y_span_frac) * float(img_height):
        return None

    # Reject jagged zigzag polylines via lateral sign-flip count (adapted from ref_sova).
    if int(geo.max_zigzag_flips) >= 0 and pts.shape[0] >= 4:
        order = np.argsort(ys)
        xs_ord = xs[order]
        dxs = np.diff(xs_ord)
        step_thresh = 0.015 * float(img_width)
        flips = 0
        for i in range(len(dxs) - 1):
            if abs(dxs[i]) > step_thresh and abs(dxs[i + 1]) > step_thresh and (dxs[i] * dxs[i + 1] < 0.0):
                flips += 1
        if flips >= int(geo.max_zigzag_flips) and flips > 0:
            # Distinguish sustained zigzag noise (large median step) from isolated spikes
            # (which RANSAC handles cleanly).
            if int(geo.max_zigzag_flips) == 0 or float(np.median(np.abs(dxs))) > step_thresh:
                return None

    generator = rng if rng is not None else np.random.default_rng(0)
    n_pts = pts.shape[0]
    # Scale pixel tolerances with frame width so 1080p and 4K behave like 720p
    # (hardcoded 8 px dropped clean 7-8 px RMSE lanes on 1920x1080 road1 f=528!).
    scale_w = float(img_width) / 1280.0
    inlier_thresh = max(float(geo.ransac_inlier_px), float(geo.ransac_inlier_px) * scale_w)
    max_res_px = max(float(geo.max_raw_residual_px), float(geo.max_raw_residual_px) * scale_w)
    min_inliers = max(3, int(math.ceil(float(geo.ransac_min_inlier_frac) * float(n_pts))))

    best_inliers: np.ndarray | None = None
    best_count = 0
    best_residual = math.inf

    # Fast deterministic path: try direct quadratic fit first (never misses clean curves
    # due to unlucky 3-point RANSAC sampling).
    direct_poly = _fit_quadratic_normalized(ys, xs)
    if direct_poly is not None:
        direct_errs = np.abs(xs - np.polyval(direct_poly, ys))
        direct_inliers = direct_errs <= inlier_thresh
        direct_count = int(np.sum(direct_inliers))
        if direct_count >= min_inliers:
            direct_mean = float(np.mean(direct_errs[direct_inliers]))
            if direct_mean <= max_res_px:
                best_inliers = direct_inliers
                best_count = direct_count
                best_residual = direct_mean

    # Fall back to deterministic RANSAC when direct fit is perturbed by outliers.
    if best_inliers is None:
        for _ in range(int(geo.ransac_iters)):
            sample_idx = generator.choice(n_pts, size=3, replace=False)
            sample_y = ys[sample_idx]
            if float(np.std(sample_y)) < 1e-6:
                continue
            poly_try = _fit_quadratic_normalized(sample_y, xs[sample_idx])
            if poly_try is None:
                continue
            pred_x = np.polyval(poly_try, ys)
            errs = np.abs(xs - pred_x)
            inliers = errs <= inlier_thresh
            count = int(np.sum(inliers))
            if count == 0:
                continue
            mean_err = float(np.mean(errs[inliers]))
            if count > best_count or (count == best_count and mean_err < best_residual):
                best_count = count
                best_inliers = inliers
                best_residual = mean_err

    if best_inliers is None or best_count < min_inliers:
        return None

    poly_refit = _fit_quadratic_normalized(ys[best_inliers], xs[best_inliers])
    if poly_refit is None:
        return None

    inlier_ys = ys[best_inliers]
    inlier_xs = xs[best_inliers]
    residuals = np.abs(inlier_xs - np.polyval(poly_refit, inlier_ys))
    mean_residual = float(np.mean(residuals))
    if mean_residual > max_res_px:
        return None

    y_lo = max(float(np.min(inlier_ys)), float(geo.top_y_frac) * float(img_height - 1))
    y_hi = min(float(np.max(inlier_ys)), float(geo.bottom_y_frac) * float(img_height - 1))
    if y_hi <= y_lo:
        y_lo = float(np.clip(np.min(inlier_ys), 0.0, img_height - 1))
        y_hi = float(np.clip(np.max(inlier_ys), 0.0, img_height - 1))
    if (y_hi - y_lo) < 1.0:
        return None

    # Reject near-horizontal lines (e.g. grass/wall edges across the frame).
    x_top = float(np.polyval(poly_refit, y_lo))
    x_bot = float(np.polyval(poly_refit, y_hi))
    dx_chord = abs(x_bot - x_top)
    dy_chord = y_hi - y_lo
    if dx_chord > 1e-3 and (dy_chord / dx_chord) < float(geo.min_abs_slope):
        return None

    sample_y = np.linspace(y_lo, y_hi, int(geo.resample_points), dtype=np.float64)
    sample_x_raw = np.polyval(poly_refit, sample_y)

    # Reject wild U/S-shaped curves whose deviation from the chord is excessive.
    t_frac = (sample_y - y_lo) / max(1.0, dy_chord)
    chord_x = x_top + t_frac * (x_bot - x_top)
    max_dev = float(np.max(np.abs(sample_x_raw - chord_x)))
    if max_dev > float(geo.max_chord_dev_frac) * float(img_width):
        return None

    sample_x = np.clip(sample_x_raw, 0.0, float(img_width - 1))
    resampled = np.stack([sample_x, sample_y], axis=1).astype(np.float32)

    ref_y = float(geo.ref_row_frac) * float(img_height - 1)
    x_ref = float(np.polyval(poly_refit, ref_y))

    return _FittedBoundary(
        poly=poly_refit,
        points=resampled,
        conf=float(np.clip(conf, 0.0, 1.0)),
        residual_px=mean_residual,
        x_ref=x_ref,
        y_lo=y_lo,
        y_hi=y_hi,
    )


def _suppress_duplicates_and_crossings(
    fitted: list[_FittedBoundary],
    *,
    img_width: int,
    img_height: int,
    cfg: M2Config,
) -> list[_FittedBoundary]:
    """Suppress duplicate overlapping lanes and boundaries that cross in near-field."""
    if len(fitted) <= 1:
        return list(fitted)

    geo = cfg.geometry
    scale_w = float(img_width) / 1280.0
    dup_px = max(float(geo.dup_merge_px), float(geo.dup_merge_px) * scale_w)
    cross_top = float(geo.cross_check_top_frac) * float(img_height - 1)
    cross_bot = float(img_height - 1)

    ranked = sorted(fitted, key=lambda b: b.quality_score, reverse=True)
    kept: list[_FittedBoundary] = []

    for cand in ranked:
        conflict = False
        for existing in kept:
            # 1) Duplicate / overlapping lane suppression on shared vertical span.
            ov_lo = max(cand.y_lo, existing.y_lo)
            ov_hi = min(cand.y_hi, existing.y_hi)
            if ov_hi > ov_lo:
                ys = np.linspace(ov_lo, ov_hi, 12, dtype=np.float64)
                mean_sep = float(
                    np.mean(np.abs(np.polyval(cand.poly, ys) - np.polyval(existing.poly, ys)))
                )
                if mean_sep < dup_px:
                    conflict = True
                    break

            # 2) Crossing suppression inside the OBSERVED overlapping band only
            # (never extrapolate above the vanishing point where converging lanes cross).
            if ov_hi > ov_lo:
                ys_ov = np.linspace(ov_lo, ov_hi, 12, dtype=np.float64)
                diffs_ov = np.polyval(cand.poly, ys_ov) - np.polyval(existing.poly, ys_ov)
                if np.any(diffs_ov < -2.0) and np.any(diffs_ov > 2.0):
                    conflict = True
                    break

        if not conflict:
            kept.append(cand)

    kept.sort(key=lambda b: b.x_ref)
    return kept


def _sample_poly_points(
    poly: tuple[float, float, float],
    *,
    y_lo: float,
    y_hi: float,
    img_width: int,
    img_height: int,
    n_points: int,
) -> np.ndarray:
    y_min = float(np.clip(y_lo, 0.0, img_height - 1))
    y_max = float(np.clip(y_hi, 0.0, img_height - 1))
    ys = np.linspace(y_min, y_max, max(2, int(n_points)), dtype=np.float64)
    xs = np.clip(np.polyval(poly, ys), 0.0, float(img_width - 1))
    return np.stack([xs, ys], axis=1).astype(np.float32)


def is_ego_region_road_like(
    image_bgr: np.ndarray | None,
    polygon: np.ndarray,
    cfg: M2Config,
) -> bool:
    """Reject candidate EGO polygons occluded by coloured cloth, grass, or dark plastic.

    Measured on real clips: asphalt road interior has mean HSV saturation
    ~40-42 and near-zero dark pixels, while a blue shirt occluding the road
    band (`video2 f=3572`) has mean saturation 132.
    """
    if image_bgr is None or polygon.shape[0] < 3:
        return True
    h, w = image_bgr.shape[:2]
    pts = np.round(polygon).astype(np.int32)
    x1 = max(0, int(np.min(pts[:, 0])))
    x2 = min(w, int(np.max(pts[:, 0])) + 1)
    y1 = max(0, int(np.min(pts[:, 1])))
    y2 = min(h, int(np.max(pts[:, 1])) + 1)
    if (x2 - x1) < 12 or (y2 - y1) < 12:
        return True

    crop = image_bgr[y1:y2, x1:x2]
    # Shift polygon into crop coordinates and inset slightly to avoid lane paint.
    local_poly = pts - np.array([[x1, y1]], dtype=np.int32)
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    cv2.fillPoly(mask, [local_poly], 255)
    # Sample at half/quarter resolution when large for sub-millisecond cost.
    cw, ch = x2 - x1, y2 - y1
    if cw > 160 or ch > 160:
        crop = cv2.resize(crop, (max(16, cw // 4), max(16, ch // 4)), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    sel = mask > 0
    if int(np.sum(sel)) < 25:
        return True
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    s_vals = hsv[:, :, 1][sel]
    v_vals = hsv[:, :, 2][sel]
    if float(np.mean(s_vals)) > float(cfg.geometry.ego_max_mean_sat):
        return False
    if float(np.mean(v_vals < 50)) > float(cfg.geometry.ego_max_dark_frac):
        return False
    return True


def build_regions_with_roles(
    boundaries: list[LaneBoundary],
    *,
    img_width: int,
    img_height: int,
    ego_ref_x_bottom: float,
    traffic_side: str,
    cfg: M2Config,
    road_type: str = "two_lane",
) -> tuple[list[LaneRegion], int | None]:
    """Build adjacent-boundary polygons clipped to the image and assign roles.

    Role rules:
    - The region containing ``ego_ref_x_bottom`` at ``ref_y`` is ``EGO``.
    - For ``road_type == 'two_lane'`` (undivided two-way road):
      - If ``traffic_side == 'left'``, immediately RIGHT of EGO is ``OPPOSITE``
        and immediately LEFT is ``ADJACENT_SAME``.
      - If ``traffic_side == 'right'``, immediately LEFT of EGO is ``OPPOSITE``
        and immediately RIGHT is ``ADJACENT_SAME``.
    - For ``road_type == 'multi_lane'`` (divided / 4-lane road with >=2 lanes per
      direction): adjacent regions on both sides of EGO are ``ADJACENT_SAME``
      so the same-direction passing lane is not mislabeled as ``OPPOSITE``.
    - All other regions (or all regions when no region contains
      ``ego_ref_x_bottom``) are ``UNKNOWN``.
    """
    if len(boundaries) < 2:
        return [], None

    geo = cfg.geometry
    ref_y = float(geo.ref_row_frac) * float(img_height - 1)
    min_width = max(float(geo.min_region_width_px), float(geo.min_region_width_px) * (float(img_width) / 1280.0))

    raw_regions: list[tuple[np.ndarray, int, int, float, float]] = []
    for i in range(len(boundaries) - 1):
        b_left = boundaries[i]
        b_right = boundaries[i + 1]
        x_l = float(np.polyval(b_left.poly, ref_y))
        x_r = float(np.polyval(b_right.poly, ref_y))
        if (x_r - x_l) < min_width:
            continue

        left_pts = np.copy(b_left.points)
        right_pts = np.copy(b_right.points)
        # Ensure top-to-bottom ordering before closing polygon down-left, up-right.
        left_pts = left_pts[np.argsort(left_pts[:, 1])]
        right_pts = right_pts[np.argsort(right_pts[:, 1])]
        # Align top/bottom vertical band so adjacent curves form a clean quad-like strip.
        band_top = max(float(left_pts[0, 1]), float(right_pts[0, 1]))
        band_bot = min(float(left_pts[-1, 1]), float(right_pts[-1, 1]))
        if band_bot <= band_top:
            band_top = max(0.0, float(geo.top_y_frac) * float(img_height - 1))
            band_bot = float(geo.bottom_y_frac) * float(img_height - 1)

        poly_l = _sample_poly_points(
            b_left.poly,  # type: ignore[arg-type]
            y_lo=band_top,
            y_hi=band_bot,
            img_width=img_width,
            img_height=img_height,
            n_points=geo.resample_points,
        )
        poly_r = _sample_poly_points(
            b_right.poly,  # type: ignore[arg-type]
            y_lo=band_top,
            y_hi=band_bot,
            img_width=img_width,
            img_height=img_height,
            n_points=geo.resample_points,
        )
        polygon = np.concatenate([poly_l, poly_r[::-1]], axis=0).astype(np.float32)
        polygon[:, 0] = np.clip(polygon[:, 0], 0.0, float(img_width - 1))
        polygon[:, 1] = np.clip(polygon[:, 1], 0.0, float(img_height - 1))
        raw_regions.append((polygon, b_left.idx, b_right.idx, x_l, x_r))

    if not raw_regions:
        return [], None

    ego_list_idx: int | None = None
    for idx, (_poly, _li, _ri, x_l, x_r) in enumerate(raw_regions):
        if x_l <= ego_ref_x_bottom <= x_r:
            ego_list_idx = idx
            break

    if road_type not in ("two_lane", "multi_lane"):
        raise ValueError(f"Unsupported road_type: {road_type!r}")
    if road_type == "multi_lane":
        opp_idx = None
        adj_indices: set[int] = (
            set() if ego_list_idx is None else {ego_list_idx - 1, ego_list_idx + 1}
        )
    elif traffic_side == "left":
        opp_idx = None if ego_list_idx is None else ego_list_idx + 1
        adj_indices = set() if ego_list_idx is None else {ego_list_idx - 1}
    elif traffic_side == "right":
        opp_idx = None if ego_list_idx is None else ego_list_idx - 1
        adj_indices = set() if ego_list_idx is None else {ego_list_idx + 1}
    else:
        raise ValueError(f"Unsupported traffic_side: {traffic_side!r}")

    regions: list[LaneRegion] = []
    for idx, (polygon, left_b_idx, right_b_idx, _x_l, _x_r) in enumerate(raw_regions):
        if idx == ego_list_idx:
            role = "EGO"
        elif idx == opp_idx:
            role = "OPPOSITE"
        elif idx in adj_indices:
            role = "ADJACENT_SAME"
        else:
            role = "UNKNOWN"
        regions.append(
            LaneRegion(
                region_id=idx,
                polygon=polygon,
                left_boundary=left_b_idx,
                right_boundary=right_b_idx,
                role=role,
            )
        )

    return regions, ego_list_idx


def build_synthetic_corridor(
    *,
    img_width: int,
    img_height: int,
    ego_ref_x_bottom: float,
    cfg: M2Config,
    n_real_boundaries: int = 0,
    mean_exist_conf: float = 0.0,
) -> tuple[list[LaneBoundary], list[LaneRegion], int, float]:
    """Synthesize a low-confidence virtual ego corridor around ``ego_ref_x_bottom``."""
    syn = cfg.synthetic
    y_top = float(np.clip(syn.top_y_frac * (img_height - 1), 0.0, img_height - 1))
    y_bot = float(np.clip(syn.bottom_y_frac * (img_height - 1), 0.0, img_height - 1))
    if y_bot <= y_top:
        y_bot = float(img_height - 1)

    top_hw = float(syn.top_half_width_frac) * float(img_width)
    bot_hw = float(syn.bottom_half_width_frac) * float(img_width)
    cx = float(np.clip(ego_ref_x_bottom, 0.0, img_width - 1))

    x_tl = float(np.clip(cx - top_hw, 0.0, img_width - 1))
    x_tr = float(np.clip(cx + top_hw, 0.0, img_width - 1))
    x_bl = float(np.clip(cx - bot_hw, 0.0, img_width - 1))
    x_br = float(np.clip(cx + bot_hw, 0.0, img_width - 1))

    dy = max(1.0, y_bot - y_top)
    m_l = (x_bl - x_tl) / dy
    c_l = x_tl - m_l * y_top
    m_r = (x_br - x_tr) / dy
    c_r = x_tr - m_r * y_top

    n_pts = cfg.geometry.resample_points
    left_poly = (0.0, float(m_l), float(c_l))
    right_poly = (0.0, float(m_r), float(c_r))
    left_pts = _sample_poly_points(
        left_poly,
        y_lo=y_top,
        y_hi=y_bot,
        img_width=img_width,
        img_height=img_height,
        n_points=n_pts,
    )
    right_pts = _sample_poly_points(
        right_poly,
        y_lo=y_top,
        y_hi=y_bot,
        img_width=img_width,
        img_height=img_height,
        n_points=n_pts,
    )

    lane_conf = compute_lane_conf(
        mean_exist_conf=mean_exist_conf,
        n_boundaries=n_real_boundaries,
        mean_residual_px=0.0 if n_real_boundaries > 0 else math.inf,
        mean_shift_px=None,
        hold_age=0,
        synthetic=True,
        cfg=cfg,
    )

    boundaries = [
        LaneBoundary(idx=0, points=left_pts, poly=left_poly, conf=lane_conf, synthetic=True),
        LaneBoundary(idx=1, points=right_pts, poly=right_poly, conf=lane_conf, synthetic=True),
    ]
    polygon = np.concatenate([left_pts, right_pts[::-1]], axis=0).astype(np.float32)
    regions = [
        LaneRegion(
            region_id=0,
            polygon=polygon,
            left_boundary=0,
            right_boundary=1,
            role="EGO",
        )
    ]
    return boundaries, regions, 0, lane_conf


class LaneStructureEstimator:
    """Stateful lane structure builder with smoothing, hold/decay, and fallback."""

    def __init__(
        self,
        cfg: M2Config,
        *,
        traffic_side: str = "left",
        road_type: str = "two_lane",
    ) -> None:
        self.cfg = cfg
        self.traffic_side = traffic_side
        self.road_type = road_type
        self._last_polys: list[tuple[float, float, float]] | None = None
        self._last_x_ref: list[float] | None = None
        self._last_y_bounds: list[tuple[float, float]] | None = None
        self._last_boundaries: list[LaneBoundary] | None = None
        self._last_regions: list[LaneRegion] | None = None
        self._last_ego_region_id: int | None = None
        self._last_base_conf: float = 0.0
        self._last_backend: str = ""
        self._hold_age: int = 0

    def reset(self) -> None:
        """Clear temporal smoothing and held-lane state."""
        self._last_polys = None
        self._last_x_ref = None
        self._last_y_bounds = None
        self._last_boundaries = None
        self._last_regions = None
        self._last_ego_region_id = None
        self._last_base_conf = 0.0
        self._last_backend = ""
        self._hold_age = 0

    def update(
        self,
        raw_lanes: RawLanes,
        *,
        frame_id: int,
        t: float,
        img_width: int,
        img_height: int,
        image_bgr: np.ndarray | None = None,
        ego_ref_x_bottom: float | None = None,
        latency_ms: float | None = None,
    ) -> M2Output:
        """Convert ``raw_lanes`` into a smoothed, role-assigned :class:`M2Output`."""
        ego_x = float((img_width - 1) / 2.0) if ego_ref_x_bottom is None else float(ego_ref_x_bottom)
        lat = float(raw_lanes.latency_ms if latency_ms is None else latency_ms)
        lat = max(0.0, lat)
        geo = self.cfg.geometry
        ref_y = float(geo.ref_row_frac) * float(img_height - 1)

        fitted: list[_FittedBoundary] = []
        loc_list = raw_lanes.loc_probs if raw_lanes.loc_probs is not None else [None] * len(raw_lanes.lanes)
        src_list = raw_lanes.sources if raw_lanes.sources is not None else [raw_lanes.backend] * len(raw_lanes.lanes)
        for idx, (pts, conf, lp, src_tag) in enumerate(
            zip(raw_lanes.lanes, raw_lanes.confidences, loc_list, src_list)
        ):
            fb = fit_boundary_ransac(
                pts,
                img_height=img_height,
                img_width=img_width,
                conf=float(conf),
                cfg=self.cfg,
                loc_prob=lp,
                source=src_tag,
                rng=np.random.default_rng(idx),
            )
            if fb is not None:
                fitted.append(fb)

        fitted = _suppress_duplicates_and_crossings(
            fitted, img_width=img_width, img_height=img_height, cfg=self.cfg
        )

        # Case 1: Enough usable boundaries detected.
        if len(fitted) >= 2:
            cur_x_ref = [b.x_ref for b in fitted]
            mean_shift_px: float | None = None
            smoothed_polys: list[tuple[float, float, float]] = []

            if self._last_polys is not None and self._last_x_ref is not None:
                if len(self._last_x_ref) == len(cur_x_ref):
                    shifts = [abs(a - b) for a, b in zip(cur_x_ref, self._last_x_ref)]
                    mean_shift_px = float(np.mean(shifts))
                    if mean_shift_px > float(geo.scene_change_px):
                        # Abrupt scene change: reset smoothing state.
                        self._last_polys = None
                        self._last_x_ref = None
                        smoothed_polys = [b.poly for b in fitted]
                    else:
                        alpha = float(geo.ema_alpha)
                        for b, prev_poly in zip(fitted, self._last_polys):
                            p_s = tuple(
                                alpha * float(c_new) + (1.0 - alpha) * float(c_old)
                                for c_new, c_old in zip(b.poly, prev_poly)
                            )
                            smoothed_polys.append((p_s[0], p_s[1], p_s[2]))
                else:
                    # Boundary count changed: compute shift against nearest previous lane if any.
                    mean_shift_px = float(
                        np.mean([min(abs(cx - px) for px in self._last_x_ref) for cx in cur_x_ref])
                    )
                    self._last_polys = None
                    self._last_x_ref = None
                    smoothed_polys = [b.poly for b in fitted]
            else:
                smoothed_polys = [b.poly for b in fitted]

            # Build smoothed boundaries sorted left-to-right at ref_y.
            y_bounds = [(float(b.points[0, 1]), float(b.points[-1, 1])) for b in fitted]
            order = sorted(range(len(fitted)), key=lambda i: float(np.polyval(smoothed_polys[i], ref_y)))
            boundaries: list[LaneBoundary] = []
            ordered_polys: list[tuple[float, float, float]] = []
            ordered_x_ref: list[float] = []
            ordered_y_bounds: list[tuple[float, float]] = []

            for out_idx, orig_i in enumerate(order):
                poly = smoothed_polys[orig_i]
                y_lo, y_hi = y_bounds[orig_i]
                pts_s = _sample_poly_points(
                    poly,
                    y_lo=y_lo,
                    y_hi=y_hi,
                    img_width=img_width,
                    img_height=img_height,
                    n_points=geo.resample_points,
                )
                boundaries.append(
                    LaneBoundary(
                        idx=out_idx,
                        points=pts_s,
                        poly=poly,
                        conf=fitted[orig_i].conf,
                        synthetic=False,
                    )
                )
                ordered_polys.append(poly)
                ordered_x_ref.append(float(np.polyval(poly, ref_y)))
                ordered_y_bounds.append((y_lo, y_hi))

            regions, ego_region_id = build_regions_with_roles(
                boundaries,
                img_width=img_width,
                img_height=img_height,
                ego_ref_x_bottom=ego_x,
                traffic_side=self.traffic_side,
                cfg=self.cfg,
                road_type=self.road_type,
            )

            # Reject hallucinated lanes painted over strongly coloured cloth / dark helmet.
            if (
                ego_region_id is not None
                and image_bgr is not None
                and not is_ego_region_road_like(image_bgr, regions[ego_region_id].polygon, self.cfg)
            ):
                self.reset()
                syn_bounds, syn_regions, syn_ego_id, syn_conf = build_synthetic_corridor(
                    img_width=img_width,
                    img_height=img_height,
                    ego_ref_x_bottom=ego_x,
                    cfg=self.cfg,
                    n_real_boundaries=0,
                    mean_exist_conf=0.0,
                )
                return M2Output(
                    frame_id=frame_id,
                    t=t,
                    boundaries=syn_bounds,
                    regions=syn_regions,
                    ego_region_id=syn_ego_id,
                    lane_conf=syn_conf,
                    ego_ref_x_bottom=ego_x,
                    synthetic=True,
                    backend=raw_lanes.backend,
                    age_frames=0,
                    latency_ms=lat,
                    ok=True,
                )

            mean_exist = float(np.mean([b.conf for b in fitted]))
            mean_res = float(np.mean([b.residual_px for b in fitted]))
            lane_conf = compute_lane_conf(
                mean_exist_conf=mean_exist,
                n_boundaries=len(boundaries),
                mean_residual_px=mean_res,
                mean_shift_px=mean_shift_px,
                hold_age=0,
                synthetic=False,
                cfg=self.cfg,
            )

            self._last_polys = ordered_polys
            self._last_x_ref = ordered_x_ref
            self._last_y_bounds = ordered_y_bounds
            self._last_boundaries = boundaries
            self._last_regions = regions
            self._last_ego_region_id = ego_region_id
            self._last_base_conf = lane_conf
            self._last_backend = raw_lanes.backend
            self._hold_age = 0

            return M2Output(
                frame_id=frame_id,
                t=t,
                boundaries=boundaries,
                regions=regions,
                ego_region_id=ego_region_id,
                lane_conf=lane_conf,
                ego_ref_x_bottom=ego_x,
                synthetic=False,
                backend=raw_lanes.backend,
                age_frames=0,
                latency_ms=lat,
                ok=True,
            )

        # Case 2: Fewer than 2 usable boundaries -> hold last good with decay.
        if (
            self._last_boundaries is not None
            and self._last_regions is not None
            and self._hold_age < int(self.cfg.hold_frames)
        ):
            self._hold_age += 1
            decayed_conf = float(
                np.clip(self._last_base_conf * (float(geo.hold_decay) ** self._hold_age), 0.0, 1.0)
            )
            return M2Output(
                frame_id=frame_id,
                t=t,
                boundaries=list(self._last_boundaries),
                regions=list(self._last_regions),
                ego_region_id=self._last_ego_region_id,
                lane_conf=decayed_conf,
                ego_ref_x_bottom=ego_x,
                synthetic=False,
                backend=self._last_backend or raw_lanes.backend,
                age_frames=self._hold_age,
                latency_ms=lat,
                ok=True,
            )

        # Case 3: Hold expired (or no prior good lanes) -> synthetic corridor.
        self.reset()
        mean_exist = float(np.mean([b.conf for b in fitted])) if fitted else 0.0
        syn_bounds, syn_regions, syn_ego_id, syn_conf = build_synthetic_corridor(
            img_width=img_width,
            img_height=img_height,
            ego_ref_x_bottom=ego_x,
            cfg=self.cfg,
            n_real_boundaries=len(fitted),
            mean_exist_conf=mean_exist,
        )
        return M2Output(
            frame_id=frame_id,
            t=t,
            boundaries=syn_bounds,
            regions=syn_regions,
            ego_region_id=syn_ego_id,
            lane_conf=syn_conf,
            ego_ref_x_bottom=ego_x,
            synthetic=True,
            backend=raw_lanes.backend,
            age_frames=0,
            latency_ms=lat,
            ok=True,
        )
