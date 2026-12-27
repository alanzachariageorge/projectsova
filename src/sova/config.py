"""Typed configuration loader, validator, override merger, and hasher."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file or override is invalid."""


# ---------------------------------------------------------------------------
# Typed config dataclasses (matching docs/INTERFACES.md section 5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceConfig:
    width: int
    height: int
    fps: int


@dataclass(frozen=True)
class FarRoiConfig:
    enabled: bool
    x: float
    y: float
    w: float
    h: float


@dataclass(frozen=True)
class SelfMaskConfig:
    enabled: bool
    min_width_frac: float
    max_height_frac: float
    bottom_y_frac: float


@dataclass(frozen=True)
class TrackerConfig:
    use_low_conf: bool
    track_buffer: int
    match_thresh: float


@dataclass(frozen=True)
class M1Config:
    model: str
    imgsz: int
    conf: float
    iou: float
    classes: tuple[str, ...]
    device: str
    far_roi: FarRoiConfig
    self_mask: SelfMaskConfig
    history_len: int
    tracker: TrackerConfig


@dataclass(frozen=True)
class M2UfldRoiConfig:
    enabled: bool
    x1_frac: float
    x2_frac: float
    top_y_frac: float
    bottom_y_frac: float


@dataclass(frozen=True)
class M2RoadEdgeConfig:
    enabled: bool
    proc_width: int
    roi_top_y_frac: float
    roi_bottom_y_frac: float
    seed_y1_frac: float
    seed_y2_frac: float
    seed_x1_frac: float
    seed_x2_frac: float
    seed_max_mean_sat: float
    lab_dist_thresh: float
    min_area_frac: float
    min_row_width_frac: float
    max_conf: float


@dataclass(frozen=True)
class M2HybridConfig:
    ufld_stride: int
    async_max_age_s: float


@dataclass(frozen=True)
class M2GeometryConfig:
    min_points: int
    min_y_span_frac: float
    resample_points: int
    ref_row_frac: float
    top_y_frac: float
    bottom_y_frac: float
    ransac_iters: int
    ransac_inlier_px: float
    ransac_min_inlier_frac: float
    max_raw_residual_px: float
    min_abs_slope: float
    max_chord_dev_frac: float
    min_ufld_loc_prob: float
    max_zigzag_flips: int
    dup_merge_px: float
    cross_check_top_frac: float
    ego_max_mean_sat: float
    ego_max_dark_frac: float
    ema_alpha: float
    scene_change_px: float
    hold_decay: float
    min_region_width_px: float


@dataclass(frozen=True)
class M2SyntheticConfig:
    top_half_width_frac: float
    bottom_half_width_frac: float
    top_y_frac: float
    bottom_y_frac: float
    max_conf: float


@dataclass(frozen=True)
class M2ConfidenceConfig:
    w_exist: float
    w_count: float
    w_residual: float
    w_stability: float
    target_boundaries: int
    residual_scale_px: float
    stability_scale_px: float


@dataclass(frozen=True)
class M2ClassicalConfig:
    proc_width: int
    ridge_offset_frac_narrow: float
    ridge_offset_frac_wide: float
    flank_max_sat: float
    white_ridge_min: float
    white_val_min: int
    white_sat_max: int
    yellow_ridge_min: float
    yellow_hue_min: int
    yellow_hue_max: int
    yellow_sat_min: int
    yellow_val_min: int
    density_window_px: int
    density_max_frac: float
    roi_top_y_frac: float
    roi_bottom_y_frac: float
    roi_top_half_width_frac: float
    roi_bottom_half_width_frac: float
    hough_rho: float
    hough_theta_deg: float
    hough_threshold: int
    hough_min_line_length: int
    hough_max_line_gap: int
    min_abs_slope: float
    max_abs_slope: float
    cluster_x_gap_frac: float
    cluster_slope_ratio_max: float
    cluster_min_length_frac: float
    cluster_max_residual_frac: float
    max_conf: float
    sample_points: int


@dataclass(frozen=True)
class M2Config:
    backend: str
    weights: str
    run_every_n: int
    hold_frames: int
    max_age_frames: int
    lane_conf_min: float
    ufld_roi: M2UfldRoiConfig
    road_edge: M2RoadEdgeConfig
    hybrid: M2HybridConfig
    geometry: M2GeometryConfig
    synthetic: M2SyntheticConfig
    confidence: M2ConfidenceConfig
    classical: M2ClassicalConfig


@dataclass(frozen=True)
class KalmanConfig:
    q_acc: float
    r_scale: float
    gate_chi2: float
    init_vel_sigma_mps: float
    reset_lost_frames: int
    reset_jump_m: float
    reset_max_rejects: int


@dataclass(frozen=True)
class M3ConfidenceConfig:
    min_hits_full: int
    min_age_full: int
    rel_sigma_scale: float
    role_stable_full: int
    innov_nis_scale: float
    reject_penalty: float
    truncated_conf_scale: float
    occlusion_conf_scale: float
    w_det: float
    w_track: float
    w_innov: float
    w_sigma: float
    w_role: float


@dataclass(frozen=True)
class EgoSpeedConfig:
    mode: str
    manual_kmh: float
    stale_s: float
    file_path: str
    serial_port: str
    serial_baud: int


@dataclass(frozen=True)
class M3CalibrationConfig:
    path: str
    nominal_hfov_deg: float
    default_camera_height_m: float
    default_lateral_offset_m: float
    overlay_distances_m: tuple[float, ...]


@dataclass(frozen=True)
class M3Config:
    lane_width_m: float
    class_width_m: dict[str, float]
    pixel_sigma_px: float
    dist_consistency_tol: float
    size_prior_rel_sigma: float
    bbox_width_sigma_px: float
    edge_margin_px: float
    inconsistent_conf_scale: float
    lane_fallback_conf_scale: float
    off_road_half_width_lanes: float
    direction_window_frames: int
    direction_min_span_s: float
    direction_bbox_growth_eps: float
    calibration: M3CalibrationConfig
    kf: KalmanConfig
    motion_fd_window_s: float
    occlusion_iou_thresh: float
    confidence: M3ConfidenceConfig
    eps_v_closing_mps: float
    min_track_hits: int
    lane_role_min_frames: int
    recent_lost_window_s: float
    ego_speed: EgoSpeedConfig


@dataclass(frozen=True)
class FsmConfig:
    n_to_unsafe: int
    n_to_safe: int
    min_dwell_unsafe_s: float
    min_dwell_safe_s: float
    enter_safe_ratio: float
    stay_safe_ratio: float
    max_flicker_per_min: float


@dataclass(frozen=True)
class M4Config:
    delta_v_mps: float
    truck_length_m: float
    follow_gap_m: float
    car_length_m: float
    clear_gap_m: float
    lane_change_time_s: float
    d_margin_m: float
    k_ttc_safety: float
    assumed_oncoming_kmh: float
    perception_range_m: float
    min_return_gap_m: float
    conf_min: float
    stale_s: float
    fsm: FsmConfig


@dataclass(frozen=True)
class M5Config:
    transport: str
    port: str
    baud: int
    heartbeat_hz: float
    esp32_timeout_ms: int


@dataclass(frozen=True)
class PipelineConfig:
    queue_size: int
    drop_policy: str
    target_fps: int


@dataclass(frozen=True)
class SovaConfig:
    traffic_side: str
    road_type: str
    source: SourceConfig
    m1: M1Config
    m2: M2Config
    m3: M3Config
    m4: M4Config
    m5: M5Config
    pipeline: PipelineConfig

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Internal validation helpers
# ---------------------------------------------------------------------------


def _require_mapping(data: Any, path: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected mapping, got {type(data).__name__}")
    return data


def _check_keys(data: dict[str, Any], allowed: set[str], path: str) -> None:
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise ConfigError(f"{path}: unknown key(s): {', '.join(unknown)}")
    missing = sorted(allowed - set(data.keys()))
    if missing:
        raise ConfigError(f"{path}: missing required key(s): {', '.join(missing)}")


def _as_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{path}: expected bool, got {type(value).__name__} ({value!r})")
    return value


def _as_int(
    value: Any,
    path: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path}: expected int, got {type(value).__name__} ({value!r})")
    if min_value is not None and value < min_value:
        raise ConfigError(f"{path}: must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ConfigError(f"{path}: must be <= {max_value}, got {value}")
    return value


def _as_float(
    value: Any,
    path: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    gt_zero: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path}: expected number, got {type(value).__name__} ({value!r})")
    fval = float(value)
    if not math.isfinite(fval):
        raise ConfigError(f"{path}: must be finite, got {value!r}")
    if gt_zero and fval <= 0.0:
        raise ConfigError(f"{path}: must be > 0, got {fval}")
    if min_value is not None and fval < min_value:
        raise ConfigError(f"{path}: must be >= {min_value}, got {fval}")
    if max_value is not None and fval > max_value:
        raise ConfigError(f"{path}: must be <= {max_value}, got {fval}")
    return fval


def _as_str(value: Any, path: str, *, choices: set[str] | None = None, non_empty: bool = True) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{path}: expected str, got {type(value).__name__} ({value!r})")
    if non_empty and not value.strip():
        raise ConfigError(f"{path}: must not be empty")
    if choices is not None and value not in choices:
        raise ConfigError(f"{path}: must be one of {sorted(choices)}, got {value!r}")
    return value


def _deep_merge(base: dict[str, Any], override: dict[str, Any], path: str = "root") -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if key not in merged:
            raise ConfigError(f"{path}: unknown override key '{key}'")
        if isinstance(merged[key], dict) and isinstance(val, dict):
            # Allow replacing/updating class_width_m keys only if they already exist
            merged[key] = _deep_merge(merged[key], val, f"{path}.{key}")
        elif isinstance(merged[key], dict) and not isinstance(val, dict):
            raise ConfigError(
                f"{path}.{key}: expected mapping to override section, got {type(val).__name__}"
            )
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _apply_cli_override(data: dict[str, Any], expr: str) -> None:
    if "=" not in expr:
        raise ConfigError(f"Invalid override {expr!r}: expected dotted.key=value")
    dotted_key, raw_value = expr.split("=", 1)
    parts = [p.strip() for p in dotted_key.split(".")]
    if not parts or any(not p for p in parts):
        raise ConfigError(f"Invalid override key in {expr!r}")

    try:
        parsed_value = yaml.safe_load(raw_value)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse override value in {expr!r}: {exc}") from exc

    target: dict[str, Any] = data
    for idx, part in enumerate(parts[:-1]):
        if part not in target:
            raise ConfigError(f"Unknown override key '{'.'.join(parts[: idx + 1])}'")
        if not isinstance(target[part], dict):
            raise ConfigError(f"Cannot descend into non-mapping key '{'.'.join(parts[: idx + 1])}'")
        target = target[part]

    leaf = parts[-1]
    if leaf not in target:
        raise ConfigError(f"Unknown override key '{dotted_key}'")
    target[leaf] = parsed_value


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML {path}: {exc}") from exc
    if raw is None:
        return {}
    return _require_mapping(raw, str(path))


def _build_config(raw: dict[str, Any]) -> SovaConfig:
    _check_keys(
        raw,
        {"traffic_side", "road_type", "source", "m1", "m2", "m3", "m4", "m5", "pipeline"},
        "root",
    )

    traffic_side = _as_str(raw["traffic_side"], "traffic_side", choices={"left", "right"})
    road_type = _as_str(raw["road_type"], "road_type", choices={"two_lane", "multi_lane"})

    # source
    src_d = _require_mapping(raw["source"], "source")
    _check_keys(src_d, {"width", "height", "fps"}, "source")
    source = SourceConfig(
        width=_as_int(src_d["width"], "source.width", min_value=1),
        height=_as_int(src_d["height"], "source.height", min_value=1),
        fps=_as_int(src_d["fps"], "source.fps", min_value=1),
    )

    # m1
    m1_d = _require_mapping(raw["m1"], "m1")
    _check_keys(
        m1_d,
        {
            "model",
            "imgsz",
            "conf",
            "iou",
            "classes",
            "device",
            "far_roi",
            "self_mask",
            "history_len",
            "tracker",
        },
        "m1",
    )
    classes_raw = m1_d["classes"]
    if not isinstance(classes_raw, list) or not classes_raw:
        raise ConfigError("m1.classes: expected non-empty list of class names")
    classes = tuple(_as_str(c, f"m1.classes[{i}]") for i, c in enumerate(classes_raw))

    far_d = _require_mapping(m1_d["far_roi"], "m1.far_roi")
    _check_keys(far_d, {"enabled", "x", "y", "w", "h"}, "m1.far_roi")
    far_x = _as_float(far_d["x"], "m1.far_roi.x", min_value=0.0, max_value=1.0)
    far_y = _as_float(far_d["y"], "m1.far_roi.y", min_value=0.0, max_value=1.0)
    far_w = _as_float(far_d["w"], "m1.far_roi.w", gt_zero=True, max_value=1.0)
    far_h = _as_float(far_d["h"], "m1.far_roi.h", gt_zero=True, max_value=1.0)
    if far_x + far_w > 1.0 + 1e-9 or far_y + far_h > 1.0 + 1e-9:
        raise ConfigError("m1.far_roi: x + w and y + h must each be <= 1.0")
    far_roi = FarRoiConfig(
        enabled=_as_bool(far_d["enabled"], "m1.far_roi.enabled"),
        x=far_x,
        y=far_y,
        w=far_w,
        h=far_h,
    )

    trk_d = _require_mapping(m1_d["tracker"], "m1.tracker")
    _check_keys(trk_d, {"use_low_conf", "track_buffer", "match_thresh"}, "m1.tracker")
    tracker = TrackerConfig(
        use_low_conf=_as_bool(trk_d["use_low_conf"], "m1.tracker.use_low_conf"),
        track_buffer=_as_int(trk_d["track_buffer"], "m1.tracker.track_buffer", min_value=1),
        match_thresh=_as_float(
            trk_d["match_thresh"], "m1.tracker.match_thresh", gt_zero=True, max_value=1.0
        ),
    )

    sm_d = _require_mapping(m1_d["self_mask"], "m1.self_mask")
    _check_keys(sm_d, {"enabled", "min_width_frac", "max_height_frac", "bottom_y_frac"}, "m1.self_mask")
    self_mask = SelfMaskConfig(
        enabled=_as_bool(sm_d["enabled"], "m1.self_mask.enabled"),
        min_width_frac=_as_float(sm_d["min_width_frac"], "m1.self_mask.min_width_frac", gt_zero=True, max_value=1.0),
        max_height_frac=_as_float(sm_d["max_height_frac"], "m1.self_mask.max_height_frac", gt_zero=True, max_value=1.0),
        bottom_y_frac=_as_float(sm_d["bottom_y_frac"], "m1.self_mask.bottom_y_frac", gt_zero=True, max_value=1.0),
    )

    m1 = M1Config(
        model=_as_str(m1_d["model"], "m1.model"),
        imgsz=_as_int(m1_d["imgsz"], "m1.imgsz", min_value=32),
        conf=_as_float(m1_d["conf"], "m1.conf", min_value=0.0, max_value=1.0),
        iou=_as_float(m1_d["iou"], "m1.iou", min_value=0.0, max_value=1.0),
        classes=classes,
        device=_as_str(m1_d["device"], "m1.device"),
        far_roi=far_roi,
        self_mask=self_mask,
        history_len=_as_int(m1_d["history_len"], "m1.history_len", min_value=1),
        tracker=tracker,
    )

    # m2
    m2_d = _require_mapping(raw["m2"], "m2")
    _check_keys(
        m2_d,
        {
            "backend",
            "weights",
            "run_every_n",
            "hold_frames",
            "max_age_frames",
            "lane_conf_min",
            "ufld_roi",
            "road_edge",
            "hybrid",
            "geometry",
            "synthetic",
            "confidence",
            "classical",
        },
        "m2",
    )

    uroi_d = _require_mapping(m2_d["ufld_roi"], "m2.ufld_roi")
    _check_keys(uroi_d, {"enabled", "x1_frac", "x2_frac", "top_y_frac", "bottom_y_frac"}, "m2.ufld_roi")
    u_x1 = _as_float(uroi_d["x1_frac"], "m2.ufld_roi.x1_frac", min_value=0.0, max_value=1.0)
    u_x2 = _as_float(uroi_d["x2_frac"], "m2.ufld_roi.x2_frac", min_value=0.0, max_value=1.0)
    u_y1 = _as_float(uroi_d["top_y_frac"], "m2.ufld_roi.top_y_frac", min_value=0.0, max_value=1.0)
    u_y2 = _as_float(uroi_d["bottom_y_frac"], "m2.ufld_roi.bottom_y_frac", min_value=0.0, max_value=1.0)
    if u_x2 <= u_x1 or u_y2 <= u_y1:
        raise ConfigError("m2.ufld_roi: require x2_frac > x1_frac and bottom_y_frac > top_y_frac")
    m2_ufld_roi = M2UfldRoiConfig(
        enabled=_as_bool(uroi_d["enabled"], "m2.ufld_roi.enabled"),
        x1_frac=u_x1,
        x2_frac=u_x2,
        top_y_frac=u_y1,
        bottom_y_frac=u_y2,
    )

    re_d = _require_mapping(m2_d["road_edge"], "m2.road_edge")
    _check_keys(
        re_d,
        {
            "enabled",
            "proc_width",
            "roi_top_y_frac",
            "roi_bottom_y_frac",
            "seed_y1_frac",
            "seed_y2_frac",
            "seed_x1_frac",
            "seed_x2_frac",
            "seed_max_mean_sat",
            "lab_dist_thresh",
            "min_area_frac",
            "min_row_width_frac",
            "max_conf",
        },
        "m2.road_edge",
    )
    re_top = _as_float(re_d["roi_top_y_frac"], "m2.road_edge.roi_top_y_frac", min_value=0.0, max_value=1.0)
    re_bot = _as_float(re_d["roi_bottom_y_frac"], "m2.road_edge.roi_bottom_y_frac", min_value=0.0, max_value=1.0)
    if re_bot <= re_top:
        raise ConfigError("m2.road_edge: roi_bottom_y_frac must be > roi_top_y_frac")
    sy1 = _as_float(re_d["seed_y1_frac"], "m2.road_edge.seed_y1_frac", min_value=0.0, max_value=1.0)
    sy2 = _as_float(re_d["seed_y2_frac"], "m2.road_edge.seed_y2_frac", min_value=0.0, max_value=1.0)
    sx1 = _as_float(re_d["seed_x1_frac"], "m2.road_edge.seed_x1_frac", min_value=0.0, max_value=1.0)
    sx2 = _as_float(re_d["seed_x2_frac"], "m2.road_edge.seed_x2_frac", min_value=0.0, max_value=1.0)
    if sy2 <= sy1 or sx2 <= sx1:
        raise ConfigError("m2.road_edge: seed bounds must satisfy y2 > y1 and x2 > x1")
    m2_road_edge = M2RoadEdgeConfig(
        enabled=_as_bool(re_d["enabled"], "m2.road_edge.enabled"),
        proc_width=_as_int(re_d["proc_width"], "m2.road_edge.proc_width", min_value=64),
        roi_top_y_frac=re_top,
        roi_bottom_y_frac=re_bot,
        seed_y1_frac=sy1,
        seed_y2_frac=sy2,
        seed_x1_frac=sx1,
        seed_x2_frac=sx2,
        seed_max_mean_sat=_as_float(
            re_d["seed_max_mean_sat"], "m2.road_edge.seed_max_mean_sat", min_value=0.0, max_value=255.0
        ),
        lab_dist_thresh=_as_float(re_d["lab_dist_thresh"], "m2.road_edge.lab_dist_thresh", gt_zero=True),
        min_area_frac=_as_float(re_d["min_area_frac"], "m2.road_edge.min_area_frac", gt_zero=True, max_value=1.0),
        min_row_width_frac=_as_float(
            re_d["min_row_width_frac"], "m2.road_edge.min_row_width_frac", gt_zero=True, max_value=1.0
        ),
        max_conf=_as_float(re_d["max_conf"], "m2.road_edge.max_conf", min_value=0.0, max_value=1.0),
    )

    hyb_d = _require_mapping(m2_d["hybrid"], "m2.hybrid")
    _check_keys(hyb_d, {"ufld_stride", "async_max_age_s"}, "m2.hybrid")
    m2_hybrid = M2HybridConfig(
        ufld_stride=_as_int(hyb_d["ufld_stride"], "m2.hybrid.ufld_stride", min_value=1),
        async_max_age_s=_as_float(hyb_d["async_max_age_s"], "m2.hybrid.async_max_age_s", gt_zero=True),
    )

    geo_d = _require_mapping(m2_d["geometry"], "m2.geometry")
    _check_keys(
        geo_d,
        {
            "min_points",
            "min_y_span_frac",
            "resample_points",
            "ref_row_frac",
            "top_y_frac",
            "bottom_y_frac",
            "ransac_iters",
            "ransac_inlier_px",
            "ransac_min_inlier_frac",
            "max_raw_residual_px",
            "min_abs_slope",
            "max_chord_dev_frac",
            "min_ufld_loc_prob",
            "max_zigzag_flips",
            "dup_merge_px",
            "cross_check_top_frac",
            "ego_max_mean_sat",
            "ego_max_dark_frac",
            "ema_alpha",
            "scene_change_px",
            "hold_decay",
            "min_region_width_px",
        },
        "m2.geometry",
    )
    geo_top = _as_float(geo_d["top_y_frac"], "m2.geometry.top_y_frac", min_value=0.0, max_value=1.0)
    geo_bot = _as_float(geo_d["bottom_y_frac"], "m2.geometry.bottom_y_frac", min_value=0.0, max_value=1.0)
    if geo_bot <= geo_top:
        raise ConfigError("m2.geometry: bottom_y_frac must be > top_y_frac")
    m2_geo = M2GeometryConfig(
        min_points=_as_int(geo_d["min_points"], "m2.geometry.min_points", min_value=3),
        min_y_span_frac=_as_float(
            geo_d["min_y_span_frac"], "m2.geometry.min_y_span_frac", gt_zero=True, max_value=1.0
        ),
        resample_points=_as_int(geo_d["resample_points"], "m2.geometry.resample_points", min_value=3),
        ref_row_frac=_as_float(
            geo_d["ref_row_frac"], "m2.geometry.ref_row_frac", min_value=0.0, max_value=1.0
        ),
        top_y_frac=geo_top,
        bottom_y_frac=geo_bot,
        ransac_iters=_as_int(geo_d["ransac_iters"], "m2.geometry.ransac_iters", min_value=1),
        ransac_inlier_px=_as_float(geo_d["ransac_inlier_px"], "m2.geometry.ransac_inlier_px", gt_zero=True),
        ransac_min_inlier_frac=_as_float(
            geo_d["ransac_min_inlier_frac"],
            "m2.geometry.ransac_min_inlier_frac",
            gt_zero=True,
            max_value=1.0,
        ),
        max_raw_residual_px=_as_float(
            geo_d["max_raw_residual_px"], "m2.geometry.max_raw_residual_px", gt_zero=True
        ),
        min_abs_slope=_as_float(geo_d["min_abs_slope"], "m2.geometry.min_abs_slope", min_value=0.0),
        max_chord_dev_frac=_as_float(
            geo_d["max_chord_dev_frac"], "m2.geometry.max_chord_dev_frac", gt_zero=True, max_value=1.0
        ),
        min_ufld_loc_prob=_as_float(
            geo_d["min_ufld_loc_prob"], "m2.geometry.min_ufld_loc_prob", min_value=0.0, max_value=1.0
        ),
        max_zigzag_flips=_as_int(geo_d["max_zigzag_flips"], "m2.geometry.max_zigzag_flips", min_value=0),
        dup_merge_px=_as_float(geo_d["dup_merge_px"], "m2.geometry.dup_merge_px", min_value=0.0),
        cross_check_top_frac=_as_float(
            geo_d["cross_check_top_frac"], "m2.geometry.cross_check_top_frac", min_value=0.0, max_value=1.0
        ),
        ego_max_mean_sat=_as_float(
            geo_d["ego_max_mean_sat"], "m2.geometry.ego_max_mean_sat", min_value=0.0, max_value=255.0
        ),
        ego_max_dark_frac=_as_float(
            geo_d["ego_max_dark_frac"], "m2.geometry.ego_max_dark_frac", min_value=0.0, max_value=1.0
        ),
        ema_alpha=_as_float(geo_d["ema_alpha"], "m2.geometry.ema_alpha", gt_zero=True, max_value=1.0),
        scene_change_px=_as_float(geo_d["scene_change_px"], "m2.geometry.scene_change_px", gt_zero=True),
        hold_decay=_as_float(geo_d["hold_decay"], "m2.geometry.hold_decay", gt_zero=True, max_value=1.0),
        min_region_width_px=_as_float(
            geo_d["min_region_width_px"], "m2.geometry.min_region_width_px", gt_zero=True
        ),
    )

    syn_d = _require_mapping(m2_d["synthetic"], "m2.synthetic")
    _check_keys(
        syn_d,
        {
            "top_half_width_frac",
            "bottom_half_width_frac",
            "top_y_frac",
            "bottom_y_frac",
            "max_conf",
        },
        "m2.synthetic",
    )
    syn_top = _as_float(syn_d["top_y_frac"], "m2.synthetic.top_y_frac", min_value=0.0, max_value=1.0)
    syn_bot = _as_float(syn_d["bottom_y_frac"], "m2.synthetic.bottom_y_frac", min_value=0.0, max_value=1.0)
    if syn_bot <= syn_top:
        raise ConfigError("m2.synthetic: bottom_y_frac must be > top_y_frac")
    m2_syn = M2SyntheticConfig(
        top_half_width_frac=_as_float(
            syn_d["top_half_width_frac"], "m2.synthetic.top_half_width_frac", gt_zero=True, max_value=0.5
        ),
        bottom_half_width_frac=_as_float(
            syn_d["bottom_half_width_frac"], "m2.synthetic.bottom_half_width_frac", gt_zero=True, max_value=0.5
        ),
        top_y_frac=syn_top,
        bottom_y_frac=syn_bot,
        max_conf=_as_float(syn_d["max_conf"], "m2.synthetic.max_conf", min_value=0.0, max_value=1.0),
    )

    conf_d = _require_mapping(m2_d["confidence"], "m2.confidence")
    _check_keys(
        conf_d,
        {
            "w_exist",
            "w_count",
            "w_residual",
            "w_stability",
            "target_boundaries",
            "residual_scale_px",
            "stability_scale_px",
        },
        "m2.confidence",
    )
    w_exist = _as_float(conf_d["w_exist"], "m2.confidence.w_exist", min_value=0.0)
    w_count = _as_float(conf_d["w_count"], "m2.confidence.w_count", min_value=0.0)
    w_residual = _as_float(conf_d["w_residual"], "m2.confidence.w_residual", min_value=0.0)
    w_stability = _as_float(conf_d["w_stability"], "m2.confidence.w_stability", min_value=0.0)
    if (w_exist + w_count + w_residual + w_stability) <= 0.0:
        raise ConfigError("m2.confidence: sum of weights must be > 0")
    m2_conf = M2ConfidenceConfig(
        w_exist=w_exist,
        w_count=w_count,
        w_residual=w_residual,
        w_stability=w_stability,
        target_boundaries=_as_int(conf_d["target_boundaries"], "m2.confidence.target_boundaries", min_value=2),
        residual_scale_px=_as_float(conf_d["residual_scale_px"], "m2.confidence.residual_scale_px", gt_zero=True),
        stability_scale_px=_as_float(conf_d["stability_scale_px"], "m2.confidence.stability_scale_px", gt_zero=True),
    )

    cls_d = _require_mapping(m2_d["classical"], "m2.classical")
    _check_keys(
        cls_d,
        {
            "proc_width",
            "ridge_offset_frac_narrow",
            "ridge_offset_frac_wide",
            "flank_max_sat",
            "white_ridge_min",
            "white_val_min",
            "white_sat_max",
            "yellow_ridge_min",
            "yellow_hue_min",
            "yellow_hue_max",
            "yellow_sat_min",
            "yellow_val_min",
            "density_window_px",
            "density_max_frac",
            "roi_top_y_frac",
            "roi_bottom_y_frac",
            "roi_top_half_width_frac",
            "roi_bottom_half_width_frac",
            "hough_rho",
            "hough_theta_deg",
            "hough_threshold",
            "hough_min_line_length",
            "hough_max_line_gap",
            "min_abs_slope",
            "max_abs_slope",
            "cluster_x_gap_frac",
            "cluster_slope_ratio_max",
            "cluster_min_length_frac",
            "cluster_max_residual_frac",
            "max_conf",
            "sample_points",
        },
        "m2.classical",
    )
    roi_top = _as_float(cls_d["roi_top_y_frac"], "m2.classical.roi_top_y_frac", min_value=0.0, max_value=1.0)
    roi_bot = _as_float(cls_d["roi_bottom_y_frac"], "m2.classical.roi_bottom_y_frac", min_value=0.0, max_value=1.0)
    if roi_bot <= roi_top:
        raise ConfigError("m2.classical: roi_bottom_y_frac must be > roi_top_y_frac")
    min_slope = _as_float(cls_d["min_abs_slope"], "m2.classical.min_abs_slope", min_value=0.0)
    max_slope = _as_float(cls_d["max_abs_slope"], "m2.classical.max_abs_slope", gt_zero=True)
    if max_slope <= min_slope:
        raise ConfigError("m2.classical: max_abs_slope must be > min_abs_slope")
    y_hmin = _as_int(cls_d["yellow_hue_min"], "m2.classical.yellow_hue_min", min_value=0, max_value=179)
    y_hmax = _as_int(cls_d["yellow_hue_max"], "m2.classical.yellow_hue_max", min_value=0, max_value=179)
    if y_hmax < y_hmin:
        raise ConfigError("m2.classical: yellow_hue_max must be >= yellow_hue_min")
    m2_cls = M2ClassicalConfig(
        proc_width=_as_int(cls_d["proc_width"], "m2.classical.proc_width", min_value=64),
        ridge_offset_frac_narrow=_as_float(
            cls_d["ridge_offset_frac_narrow"], "m2.classical.ridge_offset_frac_narrow", gt_zero=True, max_value=0.25
        ),
        ridge_offset_frac_wide=_as_float(
            cls_d["ridge_offset_frac_wide"], "m2.classical.ridge_offset_frac_wide", gt_zero=True, max_value=0.25
        ),
        flank_max_sat=_as_float(
            cls_d["flank_max_sat"], "m2.classical.flank_max_sat", min_value=0.0, max_value=255.0
        ),
        white_ridge_min=_as_float(cls_d["white_ridge_min"], "m2.classical.white_ridge_min", min_value=0.0),
        white_val_min=_as_int(cls_d["white_val_min"], "m2.classical.white_val_min", min_value=0, max_value=255),
        white_sat_max=_as_int(cls_d["white_sat_max"], "m2.classical.white_sat_max", min_value=0, max_value=255),
        yellow_ridge_min=_as_float(cls_d["yellow_ridge_min"], "m2.classical.yellow_ridge_min", min_value=0.0),
        yellow_hue_min=y_hmin,
        yellow_hue_max=y_hmax,
        yellow_sat_min=_as_int(cls_d["yellow_sat_min"], "m2.classical.yellow_sat_min", min_value=0, max_value=255),
        yellow_val_min=_as_int(cls_d["yellow_val_min"], "m2.classical.yellow_val_min", min_value=0, max_value=255),
        density_window_px=_as_int(cls_d["density_window_px"], "m2.classical.density_window_px", min_value=3),
        density_max_frac=_as_float(
            cls_d["density_max_frac"], "m2.classical.density_max_frac", gt_zero=True, max_value=1.0
        ),
        roi_top_y_frac=roi_top,
        roi_bottom_y_frac=roi_bot,
        roi_top_half_width_frac=_as_float(
            cls_d["roi_top_half_width_frac"], "m2.classical.roi_top_half_width_frac", gt_zero=True, max_value=0.5
        ),
        roi_bottom_half_width_frac=_as_float(
            cls_d["roi_bottom_half_width_frac"], "m2.classical.roi_bottom_half_width_frac", gt_zero=True, max_value=0.5
        ),
        hough_rho=_as_float(cls_d["hough_rho"], "m2.classical.hough_rho", gt_zero=True),
        hough_theta_deg=_as_float(cls_d["hough_theta_deg"], "m2.classical.hough_theta_deg", gt_zero=True),
        hough_threshold=_as_int(cls_d["hough_threshold"], "m2.classical.hough_threshold", min_value=1),
        hough_min_line_length=_as_int(
            cls_d["hough_min_line_length"], "m2.classical.hough_min_line_length", min_value=1
        ),
        hough_max_line_gap=_as_int(
            cls_d["hough_max_line_gap"], "m2.classical.hough_max_line_gap", min_value=0
        ),
        min_abs_slope=min_slope,
        max_abs_slope=max_slope,
        cluster_x_gap_frac=_as_float(
            cls_d["cluster_x_gap_frac"], "m2.classical.cluster_x_gap_frac", gt_zero=True, max_value=1.0
        ),
        cluster_slope_ratio_max=_as_float(
            cls_d["cluster_slope_ratio_max"], "m2.classical.cluster_slope_ratio_max", min_value=1.0
        ),
        cluster_min_length_frac=_as_float(
            cls_d["cluster_min_length_frac"], "m2.classical.cluster_min_length_frac", gt_zero=True, max_value=2.0
        ),
        cluster_max_residual_frac=_as_float(
            cls_d["cluster_max_residual_frac"], "m2.classical.cluster_max_residual_frac", gt_zero=True, max_value=1.0
        ),
        max_conf=_as_float(cls_d["max_conf"], "m2.classical.max_conf", min_value=0.0, max_value=1.0),
        sample_points=_as_int(cls_d["sample_points"], "m2.classical.sample_points", min_value=2),
    )

    m2 = M2Config(
        backend=_as_str(m2_d["backend"], "m2.backend", choices={"ufld", "classical", "hybrid", "auto"}),
        weights=_as_str(m2_d["weights"], "m2.weights"),
        run_every_n=_as_int(m2_d["run_every_n"], "m2.run_every_n", min_value=1),
        hold_frames=_as_int(m2_d["hold_frames"], "m2.hold_frames", min_value=0),
        max_age_frames=_as_int(m2_d["max_age_frames"], "m2.max_age_frames", min_value=0),
        lane_conf_min=_as_float(m2_d["lane_conf_min"], "m2.lane_conf_min", min_value=0.0, max_value=1.0),
        ufld_roi=m2_ufld_roi,
        road_edge=m2_road_edge,
        hybrid=m2_hybrid,
        geometry=m2_geo,
        synthetic=m2_syn,
        confidence=m2_conf,
        classical=m2_cls,
    )

    # m3
    m3_d = _require_mapping(raw["m3"], "m3")
    _check_keys(
        m3_d,
        {
            "lane_width_m",
            "class_width_m",
            "pixel_sigma_px",
            "dist_consistency_tol",
            "size_prior_rel_sigma",
            "bbox_width_sigma_px",
            "edge_margin_px",
            "inconsistent_conf_scale",
            "lane_fallback_conf_scale",
            "off_road_half_width_lanes",
            "direction_window_frames",
            "direction_min_span_s",
            "direction_bbox_growth_eps",
            "calibration",
            "kf",
            "motion_fd_window_s",
            "occlusion_iou_thresh",
            "confidence",
            "eps_v_closing_mps",
            "min_track_hits",
            "lane_role_min_frames",
            "recent_lost_window_s",
            "ego_speed",
        },
        "m3",
    )
    cal_d = _require_mapping(m3_d["calibration"], "m3.calibration")
    _check_keys(
        cal_d,
        {
            "path",
            "nominal_hfov_deg",
            "default_camera_height_m",
            "default_lateral_offset_m",
            "overlay_distances_m",
        },
        "m3.calibration",
    )
    ov_raw = cal_d["overlay_distances_m"]
    if not isinstance(ov_raw, list) or not ov_raw:
        raise ConfigError("m3.calibration.overlay_distances_m: expected non-empty list of numbers")
    overlay_distances_m = tuple(
        _as_float(v, f"m3.calibration.overlay_distances_m[{i}]", gt_zero=True)
        for i, v in enumerate(ov_raw)
    )
    calibration = M3CalibrationConfig(
        path=_as_str(cal_d["path"], "m3.calibration.path"),
        nominal_hfov_deg=_as_float(
            cal_d["nominal_hfov_deg"],
            "m3.calibration.nominal_hfov_deg",
            min_value=10.0,
            max_value=170.0,
        ),
        default_camera_height_m=_as_float(
            cal_d["default_camera_height_m"],
            "m3.calibration.default_camera_height_m",
            gt_zero=True,
        ),
        default_lateral_offset_m=_as_float(
            cal_d["default_lateral_offset_m"],
            "m3.calibration.default_lateral_offset_m",
        ),
        overlay_distances_m=overlay_distances_m,
    )
    cw_d = _require_mapping(m3_d["class_width_m"], "m3.class_width_m")
    if not cw_d:
        raise ConfigError("m3.class_width_m: must not be empty")
    class_width_m = {
        _as_str(k, "m3.class_width_m key"): _as_float(
            v, f"m3.class_width_m.{k}", gt_zero=True
        )
        for k, v in cw_d.items()
    }

    kf_d = _require_mapping(m3_d["kf"], "m3.kf")
    _check_keys(
        kf_d,
        {
            "q_acc",
            "r_scale",
            "gate_chi2",
            "init_vel_sigma_mps",
            "reset_lost_frames",
            "reset_jump_m",
            "reset_max_rejects",
        },
        "m3.kf",
    )
    kf = KalmanConfig(
        q_acc=_as_float(kf_d["q_acc"], "m3.kf.q_acc", gt_zero=True),
        r_scale=_as_float(kf_d["r_scale"], "m3.kf.r_scale", gt_zero=True),
        gate_chi2=_as_float(kf_d["gate_chi2"], "m3.kf.gate_chi2", gt_zero=True),
        init_vel_sigma_mps=_as_float(
            kf_d["init_vel_sigma_mps"], "m3.kf.init_vel_sigma_mps", gt_zero=True
        ),
        reset_lost_frames=_as_int(kf_d["reset_lost_frames"], "m3.kf.reset_lost_frames", min_value=1),
        reset_jump_m=_as_float(kf_d["reset_jump_m"], "m3.kf.reset_jump_m", gt_zero=True),
        reset_max_rejects=_as_int(kf_d["reset_max_rejects"], "m3.kf.reset_max_rejects", min_value=1),
    )

    m3_conf_d = _require_mapping(m3_d["confidence"], "m3.confidence")
    _check_keys(
        m3_conf_d,
        {
            "min_hits_full",
            "min_age_full",
            "rel_sigma_scale",
            "role_stable_full",
            "innov_nis_scale",
            "reject_penalty",
            "truncated_conf_scale",
            "occlusion_conf_scale",
            "w_det",
            "w_track",
            "w_innov",
            "w_sigma",
            "w_role",
        },
        "m3.confidence",
    )
    w_det = _as_float(m3_conf_d["w_det"], "m3.confidence.w_det", min_value=0.0)
    w_track = _as_float(m3_conf_d["w_track"], "m3.confidence.w_track", min_value=0.0)
    w_innov = _as_float(m3_conf_d["w_innov"], "m3.confidence.w_innov", min_value=0.0)
    w_sigma = _as_float(m3_conf_d["w_sigma"], "m3.confidence.w_sigma", min_value=0.0)
    w_role = _as_float(m3_conf_d["w_role"], "m3.confidence.w_role", min_value=0.0)
    if (w_det + w_track + w_innov + w_sigma + w_role) <= 0.0:
        raise ConfigError("m3.confidence: sum of weights must be > 0")
    m3_confidence = M3ConfidenceConfig(
        min_hits_full=_as_int(m3_conf_d["min_hits_full"], "m3.confidence.min_hits_full", min_value=1),
        min_age_full=_as_int(m3_conf_d["min_age_full"], "m3.confidence.min_age_full", min_value=1),
        rel_sigma_scale=_as_float(
            m3_conf_d["rel_sigma_scale"], "m3.confidence.rel_sigma_scale", gt_zero=True
        ),
        role_stable_full=_as_int(
            m3_conf_d["role_stable_full"], "m3.confidence.role_stable_full", min_value=1
        ),
        innov_nis_scale=_as_float(
            m3_conf_d["innov_nis_scale"], "m3.confidence.innov_nis_scale", gt_zero=True
        ),
        reject_penalty=_as_float(
            m3_conf_d["reject_penalty"], "m3.confidence.reject_penalty", min_value=0.0, max_value=1.0
        ),
        truncated_conf_scale=_as_float(
            m3_conf_d["truncated_conf_scale"],
            "m3.confidence.truncated_conf_scale",
            min_value=0.0,
            max_value=1.0,
        ),
        occlusion_conf_scale=_as_float(
            m3_conf_d["occlusion_conf_scale"],
            "m3.confidence.occlusion_conf_scale",
            min_value=0.0,
            max_value=1.0,
        ),
        w_det=w_det,
        w_track=w_track,
        w_innov=w_innov,
        w_sigma=w_sigma,
        w_role=w_role,
    )

    ego_d = _require_mapping(m3_d["ego_speed"], "m3.ego_speed")
    _check_keys(
        ego_d,
        {"mode", "manual_kmh", "stale_s", "file_path", "serial_port", "serial_baud"},
        "m3.ego_speed",
    )
    ego_speed = EgoSpeedConfig(
        mode=_as_str(ego_d["mode"], "m3.ego_speed.mode", choices={"manual", "file", "gps", "none"}),
        manual_kmh=_as_float(ego_d["manual_kmh"], "m3.ego_speed.manual_kmh", min_value=0.0),
        stale_s=_as_float(ego_d["stale_s"], "m3.ego_speed.stale_s", gt_zero=True),
        file_path=_as_str(ego_d["file_path"], "m3.ego_speed.file_path", non_empty=False),
        serial_port=_as_str(ego_d["serial_port"], "m3.ego_speed.serial_port"),
        serial_baud=_as_int(ego_d["serial_baud"], "m3.ego_speed.serial_baud", min_value=1),
    )

    m3 = M3Config(
        lane_width_m=_as_float(m3_d["lane_width_m"], "m3.lane_width_m", gt_zero=True),
        class_width_m=class_width_m,
        pixel_sigma_px=_as_float(m3_d["pixel_sigma_px"], "m3.pixel_sigma_px", gt_zero=True),
        dist_consistency_tol=_as_float(
            m3_d["dist_consistency_tol"], "m3.dist_consistency_tol", gt_zero=True, max_value=2.0
        ),
        size_prior_rel_sigma=_as_float(
            m3_d["size_prior_rel_sigma"], "m3.size_prior_rel_sigma", gt_zero=True, max_value=1.0
        ),
        bbox_width_sigma_px=_as_float(
            m3_d["bbox_width_sigma_px"], "m3.bbox_width_sigma_px", min_value=0.0
        ),
        edge_margin_px=_as_float(
            m3_d["edge_margin_px"], "m3.edge_margin_px", min_value=0.0
        ),
        inconsistent_conf_scale=_as_float(
            m3_d["inconsistent_conf_scale"], "m3.inconsistent_conf_scale", min_value=0.0, max_value=1.0
        ),
        lane_fallback_conf_scale=_as_float(
            m3_d["lane_fallback_conf_scale"], "m3.lane_fallback_conf_scale", min_value=0.0, max_value=1.0
        ),
        off_road_half_width_lanes=_as_float(
            m3_d["off_road_half_width_lanes"], "m3.off_road_half_width_lanes", min_value=0.5
        ),
        direction_window_frames=_as_int(
            m3_d["direction_window_frames"], "m3.direction_window_frames", min_value=2
        ),
        direction_min_span_s=_as_float(
            m3_d["direction_min_span_s"], "m3.direction_min_span_s", gt_zero=True
        ),
        direction_bbox_growth_eps=_as_float(
            m3_d["direction_bbox_growth_eps"], "m3.direction_bbox_growth_eps", min_value=0.0
        ),
        calibration=calibration,
        kf=kf,
        motion_fd_window_s=_as_float(
            m3_d["motion_fd_window_s"], "m3.motion_fd_window_s", gt_zero=True
        ),
        occlusion_iou_thresh=_as_float(
            m3_d["occlusion_iou_thresh"],
            "m3.occlusion_iou_thresh",
            min_value=0.0,
            max_value=1.0,
        ),
        confidence=m3_confidence,
        eps_v_closing_mps=_as_float(m3_d["eps_v_closing_mps"], "m3.eps_v_closing_mps", min_value=0.0),
        min_track_hits=_as_int(m3_d["min_track_hits"], "m3.min_track_hits", min_value=1),
        lane_role_min_frames=_as_int(
            m3_d["lane_role_min_frames"], "m3.lane_role_min_frames", min_value=1
        ),
        recent_lost_window_s=_as_float(
            m3_d["recent_lost_window_s"], "m3.recent_lost_window_s", min_value=0.0
        ),
        ego_speed=ego_speed,
    )

    # m4
    m4_d = _require_mapping(raw["m4"], "m4")
    _check_keys(
        m4_d,
        {
            "delta_v_mps",
            "truck_length_m",
            "follow_gap_m",
            "car_length_m",
            "clear_gap_m",
            "lane_change_time_s",
            "d_margin_m",
            "k_ttc_safety",
            "assumed_oncoming_kmh",
            "perception_range_m",
            "min_return_gap_m",
            "conf_min",
            "stale_s",
            "fsm",
        },
        "m4",
    )
    fsm_d = _require_mapping(m4_d["fsm"], "m4.fsm")
    _check_keys(
        fsm_d,
        {
            "n_to_unsafe",
            "n_to_safe",
            "min_dwell_unsafe_s",
            "min_dwell_safe_s",
            "enter_safe_ratio",
            "stay_safe_ratio",
            "max_flicker_per_min",
        },
        "m4.fsm",
    )
    enter_safe_ratio = _as_float(fsm_d["enter_safe_ratio"], "m4.fsm.enter_safe_ratio", gt_zero=True)
    stay_safe_ratio = _as_float(fsm_d["stay_safe_ratio"], "m4.fsm.stay_safe_ratio", gt_zero=True)
    if enter_safe_ratio < stay_safe_ratio:
        raise ConfigError(
            "m4.fsm: enter_safe_ratio must be >= stay_safe_ratio for hysteresis"
        )
    fsm = FsmConfig(
        n_to_unsafe=_as_int(fsm_d["n_to_unsafe"], "m4.fsm.n_to_unsafe", min_value=1),
        n_to_safe=_as_int(fsm_d["n_to_safe"], "m4.fsm.n_to_safe", min_value=1),
        min_dwell_unsafe_s=_as_float(fsm_d["min_dwell_unsafe_s"], "m4.fsm.min_dwell_unsafe_s", min_value=0.0),
        min_dwell_safe_s=_as_float(fsm_d["min_dwell_safe_s"], "m4.fsm.min_dwell_safe_s", min_value=0.0),
        enter_safe_ratio=enter_safe_ratio,
        stay_safe_ratio=stay_safe_ratio,
        max_flicker_per_min=_as_float(
            fsm_d["max_flicker_per_min"], "m4.fsm.max_flicker_per_min", gt_zero=True
        ),
    )
    m4 = M4Config(
        delta_v_mps=_as_float(m4_d["delta_v_mps"], "m4.delta_v_mps", gt_zero=True),
        truck_length_m=_as_float(m4_d["truck_length_m"], "m4.truck_length_m", gt_zero=True),
        follow_gap_m=_as_float(m4_d["follow_gap_m"], "m4.follow_gap_m", min_value=0.0),
        car_length_m=_as_float(m4_d["car_length_m"], "m4.car_length_m", gt_zero=True),
        clear_gap_m=_as_float(m4_d["clear_gap_m"], "m4.clear_gap_m", min_value=0.0),
        lane_change_time_s=_as_float(m4_d["lane_change_time_s"], "m4.lane_change_time_s", min_value=0.0),
        d_margin_m=_as_float(m4_d["d_margin_m"], "m4.d_margin_m", min_value=0.0),
        k_ttc_safety=_as_float(m4_d["k_ttc_safety"], "m4.k_ttc_safety", gt_zero=True),
        assumed_oncoming_kmh=_as_float(
            m4_d["assumed_oncoming_kmh"], "m4.assumed_oncoming_kmh", min_value=0.0
        ),
        perception_range_m=_as_float(m4_d["perception_range_m"], "m4.perception_range_m", gt_zero=True),
        min_return_gap_m=_as_float(m4_d["min_return_gap_m"], "m4.min_return_gap_m", min_value=0.0),
        conf_min=_as_float(m4_d["conf_min"], "m4.conf_min", min_value=0.0, max_value=1.0),
        stale_s=_as_float(m4_d["stale_s"], "m4.stale_s", gt_zero=True),
        fsm=fsm,
    )

    # m5
    m5_d = _require_mapping(raw["m5"], "m5")
    _check_keys(m5_d, {"transport", "port", "baud", "heartbeat_hz", "esp32_timeout_ms"}, "m5")
    m5 = M5Config(
        transport=_as_str(m5_d["transport"], "m5.transport", choices={"serial", "loopback", "none"}),
        port=_as_str(m5_d["port"], "m5.port"),
        baud=_as_int(m5_d["baud"], "m5.baud", min_value=1),
        heartbeat_hz=_as_float(m5_d["heartbeat_hz"], "m5.heartbeat_hz", gt_zero=True),
        esp32_timeout_ms=_as_int(m5_d["esp32_timeout_ms"], "m5.esp32_timeout_ms", min_value=1),
    )

    # pipeline
    pipe_d = _require_mapping(raw["pipeline"], "pipeline")
    _check_keys(pipe_d, {"queue_size", "drop_policy", "target_fps"}, "pipeline")
    pipeline = PipelineConfig(
        queue_size=_as_int(pipe_d["queue_size"], "pipeline.queue_size", min_value=1),
        drop_policy=_as_str(pipe_d["drop_policy"], "pipeline.drop_policy", choices={"oldest", "newest"}),
        target_fps=_as_int(pipe_d["target_fps"], "pipeline.target_fps", min_value=1),
    )

    return SovaConfig(
        traffic_side=traffic_side,
        road_type=road_type,
        source=source,
        m1=m1,
        m2=m2,
        m3=m3,
        m4=m4,
        m5=m5,
        pipeline=pipeline,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def default_config_path() -> Path:
    """Return the path to configs/default.yaml relative to the repository root."""
    return Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(
    config_path: str | Path | None = None,
    override_path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
) -> SovaConfig:
    """Load, merge, validate, and return a typed SovaConfig."""
    base_path = Path(config_path) if config_path is not None else default_config_path()
    data = _read_yaml_mapping(base_path)

    # Validate base config structure first so unknown keys in base fail clearly.
    _build_config(data)

    if override_path is not None:
        ovr_data = _read_yaml_mapping(Path(override_path))
        data = _deep_merge(data, ovr_data, "override")

    if overrides:
        for expr in overrides:
            _apply_cli_override(data, expr)

    return _build_config(data)


def config_hash(cfg: SovaConfig) -> str:
    """Return a deterministic short SHA-256 hex digest of a SovaConfig."""
    payload = json.dumps(cfg.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
