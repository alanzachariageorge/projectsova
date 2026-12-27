"""Tests for configuration loading, validation, overrides, and hashing."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from sova.config import ConfigError, config_hash, default_config_path, load_config


def test_load_default_config_matches_interfaces() -> None:
    cfg = load_config()
    assert cfg.traffic_side == "left"
    assert cfg.road_type == "two_lane"
    assert cfg.source.width == 1280
    assert cfg.source.height == 720
    assert cfg.source.fps == 30
    assert cfg.m1.model == "models/yolov8n.pt"
    assert cfg.m1.imgsz == 640
    assert cfg.m1.conf == pytest.approx(0.40)
    assert cfg.m1.iou == pytest.approx(0.50)
    assert cfg.m1.classes == ("car", "motorcycle", "bus", "truck")
    assert cfg.m1.far_roi.enabled is False
    assert cfg.m1.history_len == 60
    assert cfg.m1.tracker.use_low_conf is False
    assert cfg.m1.tracker.track_buffer == 30
    assert cfg.m1.tracker.match_thresh == pytest.approx(0.8)
    assert cfg.m2.backend == "auto"
    assert cfg.m2.weights == "models/culane_res18.pth"
    assert cfg.m2.run_every_n == 1
    assert cfg.m2.hold_frames == 10
    assert cfg.m2.max_age_frames == 15
    assert cfg.m2.lane_conf_min == pytest.approx(0.5)
    assert cfg.m2.geometry.min_points == 5
    assert cfg.m2.geometry.ransac_iters == 40
    assert cfg.m2.geometry.dup_merge_px == pytest.approx(60.0)
    assert cfg.m2.geometry.ema_alpha == pytest.approx(0.35)
    assert cfg.m2.synthetic.max_conf == pytest.approx(0.20)
    assert cfg.m2.confidence.target_boundaries == 3
    assert cfg.m2.classical.proc_width == 640
    assert cfg.m2.classical.max_conf == pytest.approx(0.65)
    assert cfg.m3.lane_width_m == pytest.approx(3.0)
    assert cfg.m3.class_width_m["car"] == pytest.approx(1.8)
    assert cfg.m3.pixel_sigma_px == pytest.approx(3.0)
    assert cfg.m3.dist_consistency_tol == pytest.approx(0.35)
    assert cfg.m3.size_prior_rel_sigma == pytest.approx(0.15)
    assert cfg.m3.bbox_width_sigma_px == pytest.approx(2.0)
    assert cfg.m3.edge_margin_px == pytest.approx(2.0)
    assert cfg.m3.inconsistent_conf_scale == pytest.approx(0.5)
    assert cfg.m3.lane_fallback_conf_scale == pytest.approx(0.6)
    assert cfg.m3.off_road_half_width_lanes == pytest.approx(1.5)
    assert cfg.m3.direction_window_frames == 10
    assert cfg.m3.direction_min_span_s == pytest.approx(0.15)
    assert cfg.m3.direction_bbox_growth_eps == pytest.approx(0.05)
    assert cfg.m3.calibration.path == "configs/calibration.yaml"
    assert cfg.m3.calibration.nominal_hfov_deg == pytest.approx(65.0)
    assert cfg.m3.calibration.default_camera_height_m == pytest.approx(1.5)
    assert cfg.m3.calibration.overlay_distances_m == (10.0, 20.0, 30.0, 50.0, 80.0, 100.0)
    assert cfg.m3.kf.gate_chi2 == pytest.approx(9.0)
    assert cfg.m3.kf.init_vel_sigma_mps == pytest.approx(25.0)
    assert cfg.m3.kf.reset_lost_frames == 5
    assert cfg.m3.kf.reset_jump_m == pytest.approx(25.0)
    assert cfg.m3.kf.reset_max_rejects == 3
    assert cfg.m3.motion_fd_window_s == pytest.approx(0.5)
    assert cfg.m3.occlusion_iou_thresh == pytest.approx(0.15)
    assert cfg.m3.confidence.min_hits_full == 8
    assert cfg.m3.confidence.truncated_conf_scale == pytest.approx(0.70)
    assert cfg.m3.confidence.occlusion_conf_scale == pytest.approx(0.65)
    assert cfg.m3.eps_v_closing_mps == pytest.approx(0.5)
    assert cfg.m3.min_track_hits == 5
    assert cfg.m3.lane_role_min_frames == 3
    assert cfg.m3.recent_lost_window_s == pytest.approx(2.0)
    assert cfg.m3.ego_speed.mode == "manual"
    assert cfg.m3.ego_speed.manual_kmh == pytest.approx(30.0)
    assert cfg.m3.ego_speed.file_path == ""
    assert cfg.m3.ego_speed.serial_port == "auto"
    assert cfg.m3.ego_speed.serial_baud == 9600
    assert cfg.m4.delta_v_mps == pytest.approx(8.0)
    assert cfg.m4.truck_length_m == pytest.approx(12.0)
    assert cfg.m4.perception_range_m == pytest.approx(100.0)
    assert cfg.m4.fsm.n_to_unsafe == 2
    assert cfg.m4.fsm.n_to_safe == 8
    assert cfg.m4.fsm.enter_safe_ratio == pytest.approx(1.15)
    assert cfg.m4.fsm.stay_safe_ratio == pytest.approx(1.0)
    assert cfg.m4.fsm.max_flicker_per_min == pytest.approx(12.0)
    assert cfg.m5.transport == "serial"
    assert cfg.m5.baud == 115200
    assert cfg.m5.heartbeat_hz == pytest.approx(10.0)
    assert cfg.m5.esp32_timeout_ms == 500
    assert cfg.pipeline.queue_size == 2
    assert cfg.pipeline.drop_policy == "oldest"
    assert cfg.pipeline.target_fps == 15


def test_unknown_key_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(default_config_path().read_text(encoding="utf-8"))
    raw["bogus_root_key"] = 123
    bad_file = tmp_path / "bad_root.yaml"
    bad_file.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="bogus_root_key"):
        load_config(bad_file)

    raw2 = yaml.safe_load(default_config_path().read_text(encoding="utf-8"))
    raw2["m1"]["unknown_m1_key"] = True
    bad_nested = tmp_path / "bad_nested.yaml"
    bad_nested.write_text(yaml.safe_dump(raw2), encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown_m1_key"):
        load_config(bad_nested)


def test_bad_values_rejected() -> None:
    with pytest.raises(ConfigError, match="m1.conf"):
        load_config(overrides=["m1.conf=1.5"])
    with pytest.raises(ConfigError, match="traffic_side"):
        load_config(overrides=["traffic_side=center"])
    with pytest.raises(ConfigError, match="road_type"):
        load_config(overrides=["road_type=highway"])
    with pytest.raises(ConfigError, match="m2.backend"):
        load_config(overrides=["m2.backend=magic"])
    with pytest.raises(ConfigError, match="m4.fsm"):
        load_config(overrides=["m4.fsm.enter_safe_ratio=0.9", "m4.fsm.stay_safe_ratio=1.0"])
    with pytest.raises(ConfigError, match="expected int"):
        load_config(overrides=["source.fps=true"])
    with pytest.raises(ConfigError, match="Unknown override key"):
        load_config(overrides=["m1.does_not_exist=1"])
    with pytest.raises(ConfigError, match="dotted.key=value"):
        load_config(overrides=["no_equals_sign"])


def test_override_yaml_and_cli_overrides(tmp_path: Path) -> None:
    ovr = tmp_path / "ovr.yaml"
    ovr.write_text(
        yaml.safe_dump({"m1": {"conf": 0.35}, "m5": {"transport": "loopback"}}),
        encoding="utf-8",
    )
    cfg = load_config(
        override_path=ovr,
        overrides=["m1.conf=0.5", "m1.far_roi.enabled=true"],
    )
    assert cfg.m1.conf == pytest.approx(0.5)  # CLI wins over override YAML
    assert cfg.m1.far_roi.enabled is True
    assert cfg.m5.transport == "loopback"


def test_override_yaml_rejects_unknown_key(tmp_path: Path) -> None:
    ovr = tmp_path / "bad_ovr.yaml"
    ovr.write_text(yaml.safe_dump({"m2": {"nope": 1}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="nope"):
        load_config(override_path=ovr)


def test_config_hash_deterministic_and_sensitive() -> None:
    c1 = load_config()
    c2 = load_config()
    c3 = load_config(overrides=["m1.conf=0.55"])
    assert config_hash(c1) == config_hash(c2)
    assert config_hash(c1) != config_hash(c3)
    assert len(config_hash(c1)) == 16
