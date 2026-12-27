# SOVA interfaces (contract v1)
Any change here must update src/sova/types.py and tests in the same commit.

## 1. Conventions
- Image coordinates: pixels in the ORIGINAL frame, origin top-left, x right, y down.
- Road coordinates: metres on the road plane. Z = forward distance from the camera's ground point, X = lateral, positive to the RIGHT of the ego path.
- Time: float seconds, monotonic clock. frame_id: int, increases by 1 per captured frame.
- v_rel = (d_t - d_{t-dt}) / dt. Negative = closing. TTC = -d / v_rel, valid only if v_rel < -eps_v_closing_mps, else None.
- Traffic is on the LEFT: the OPPOSITE lane is to the right of the EGO lane.
- Confidence values are floats in [0, 1].

## 2. Enums
    Decision: SAFE | UNSAFE | UNCERTAIN
    Led: GREEN | RED | WHITE        wire codes G | R | W
    DECISION_TO_LED: SAFE->GREEN, UNSAFE->RED, UNCERTAIN->WHITE
    LaneRole: EGO_AHEAD | OPPOSITE | ADJACENT_SAME | OFF_ROAD | UNKNOWN
    Direction: ONCOMING | SAME_DIR | STATIONARY | UNKNOWN
    TrackState: tentative | confirmed | lost

## 3. Data types (frozen dataclasses, each with to_dict() for JSON logging)
    FramePacket: frame_id:int, t:float, image:ndarray(H,W,3,BGR,uint8), source_id:str
    Detection: cls_id:int, cls_name:str, conf:float, xyxy:(x1,y1,x2,y2)
    Track: track_id:int, cls_name:str, conf:float, xyxy, bottom_center:(x,y),
           history: tuple[(t,x,y)] oldest first (max m1.history_len), state:TrackState,
           age:int, hits:int, time_since_update:int, frame_id:int, t:float
    M1Output: frame_id, t, tracks:list[Track], n_detections:int, latency_ms:float, ok:bool
    LaneBoundary: idx:int (0 = leftmost), points:ndarray(N,2), poly:tuple (x = f(y) coefficients),
           conf:float, synthetic:bool
    LaneRegion: region_id:int, polygon:ndarray(K,2), left_boundary:int|None, right_boundary:int|None,
           role:str (EGO | OPPOSITE | ADJACENT_SAME | UNKNOWN)
    M2Output: frame_id, t, boundaries:list[LaneBoundary], regions:list[LaneRegion],
           ego_region_id:int|None, lane_conf:float, ego_ref_x_bottom:float, synthetic:bool,
           backend:str, age_frames:int, latency_ms:float, ok:bool
    VehicleState: track_id:int, cls_name:str, lane_role:LaneRole, lateral_m:float|None,
           dist_m:float|None, dist_sigma_m:float|None, dist_filtered_m:float|None,
           v_rel_mps:float|None, ttc_s:float|None, ttc_valid:bool, direction:Direction,
           est_conf:float, flags:tuple[str,...]
    SceneSummary: nearest_oncoming:VehicleState|None, lead_ahead:VehicleState|None,
           recent_oncoming_lost:bool, n_oncoming:int
    EgoSpeed: mps:float|None, t:float, source:str (manual | file | gps | none), valid:bool
    M3Output: frame_id, t, vehicles:list[VehicleState], scene:SceneSummary, ego_speed:EgoSpeed,
           calib_ok:bool, image_quality:float, latency_ms:float, ok:bool
    M4Output: frame_id, t, raw:Decision, final:Decision, risk:float, confidence:float,
           d_required_m:float|None, d_available_m:float|None, reasons:tuple[str,...],
           fsm_state:str, ok:bool

Every module returns an output with ok=False (never raises) when it fails. M4 turns ok=False
or stale input into UNCERTAIN.

## 4. UART protocol (PC <-> ESP32, 115200 baud, 8N1, ASCII lines)
PC to ESP32:  $SOVA,<seq>,<code>*<CS>\n
ESP32 to PC:  $ACK,<seq>,<code>*<CS>\n   (sent only for valid frames)
    seq  = decimal 0..65535, wraps to 0
    code = G | R | W
    CS   = two uppercase hex digits: XOR of every byte between '$' and '*' (exclusive)
Golden vectors (computed):
    $SOVA,12,R*5A
    $SOVA,0,G*7C
    $SOVA,65535,W*6C
    $ACK,12,R*18
Rules:
- PC sends the current state every 100 ms (10 Hz) even when unchanged (heartbeat).
- ESP32 shows WHITE at power-up (an optional bench self-test, off in field builds, may flash R, G, W first) and whenever no VALID frame arrived
  within 500 ms.
- Invalid frames (bad checksum, unknown code, bad length, missing terminator, garbage) are ignored
  and do NOT refresh the timeout timer.
- Maximum line length 32 bytes. Receiver resynchronises on the next '$'.

## 5. Default config (configs/default.yaml). Starting values only; tune on Days 16-17.
    traffic_side: left
    road_type: two_lane       # two_lane | multi_lane (4-lane/divided: right lane is same-dir passing lane)
    source: {width: 1280, height: 720, fps: 30}
    m1:
      model: models/yolov8n.pt
      imgsz: 640
      conf: 0.40              # report: about 0.40, to be determined experimentally
      iou: 0.50
      classes: [car, motorcycle, bus, truck]   # resolved through model.names
      device: auto
      far_roi: {enabled: false, x: 0.30, y: 0.35, w: 0.40, h: 0.25}
      self_mask: {enabled: true, min_width_frac: 0.75, max_height_frac: 0.48, bottom_y_frac: 0.90}
      history_len: 60
      tracker: {use_low_conf: false, track_buffer: 30, match_thresh: 0.8}
    m2:
      backend: auto           # ufld | classical | hybrid | auto
      weights: models/culane_res18.pth
      run_every_n: 1
      hold_frames: 10
      max_age_frames: 15
      lane_conf_min: 0.5
      ufld_roi:
        enabled: true
        x1_frac: 0.0
        x2_frac: 1.0
        top_y_frac: 0.32
        bottom_y_frac: 0.68
      road_edge:
        enabled: true
        proc_width: 320
        roi_top_y_frac: 0.35
        roi_bottom_y_frac: 0.78
        seed_y1_frac: 0.70
        seed_y2_frac: 0.90
        seed_x1_frac: 0.40
        seed_x2_frac: 0.60
        seed_max_mean_sat: 55.0
        lab_dist_thresh: 1.8
        min_area_frac: 0.08
        min_row_width_frac: 0.14
        max_conf: 0.45
      hybrid:
        ufld_stride: 3
        async_max_age_s: 1.5
      geometry:
        min_points: 5
        min_y_span_frac: 0.10
        resample_points: 20
        ref_row_frac: 0.67
        top_y_frac: 0.32
        bottom_y_frac: 1.0
        ransac_iters: 40
        ransac_inlier_px: 12.0
        ransac_min_inlier_frac: 0.65
        max_raw_residual_px: 24.0
        min_abs_slope: 0.22
        max_chord_dev_frac: 0.08
        min_ufld_loc_prob: 0.08
        max_zigzag_flips: 2
        dup_merge_px: 60.0
        cross_check_top_frac: 0.50
        ego_max_mean_sat: 115.0
        ego_max_dark_frac: 0.45
        ema_alpha: 0.35
        scene_change_px: 120.0
        hold_decay: 0.85
        min_region_width_px: 60.0
      synthetic:
        top_half_width_frac: 0.08
        bottom_half_width_frac: 0.25
        top_y_frac: 0.55
        bottom_y_frac: 1.0
        max_conf: 0.20
      confidence:
        w_exist: 0.35
        w_count: 0.25
        w_residual: 0.25
        w_stability: 0.15
        target_boundaries: 3
        residual_scale_px: 20.0
        stability_scale_px: 60.0
      classical:
        proc_width: 640
        ridge_offset_frac_narrow: 0.015
        ridge_offset_frac_wide: 0.032
        flank_max_sat: 65.0
        white_ridge_min: 20.0
        white_val_min: 140
        white_sat_max: 45
        yellow_ridge_min: 14.0
        yellow_hue_min: 15
        yellow_hue_max: 38
        yellow_sat_min: 70
        yellow_val_min: 110
        density_window_px: 25
        density_max_frac: 0.35
        roi_top_y_frac: 0.42
        roi_bottom_y_frac: 0.96
        roi_top_half_width_frac: 0.42
        roi_bottom_half_width_frac: 0.50
        hough_rho: 1.0
        hough_theta_deg: 1.0
        hough_threshold: 16
        hough_min_line_length: 12
        hough_max_line_gap: 55
        min_abs_slope: 0.25
        max_abs_slope: 4.0
        cluster_x_gap_frac: 0.06
        cluster_slope_ratio_max: 1.6
        cluster_min_length_frac: 0.14
        cluster_max_residual_frac: 0.015
        max_conf: 0.65
        sample_points: 16
    m3:
      lane_width_m: 3.0
      class_width_m: {car: 1.8, motorcycle: 0.8, bus: 2.5, truck: 2.5}
      pixel_sigma_px: 3.0
      dist_consistency_tol: 0.35
      size_prior_rel_sigma: 0.15
      bbox_width_sigma_px: 2.0
      edge_margin_px: 2.0
      inconsistent_conf_scale: 0.5
      lane_fallback_conf_scale: 0.6
      off_road_half_width_lanes: 1.5
      direction_window_frames: 10
      direction_min_span_s: 0.15
      direction_bbox_growth_eps: 0.05
      calibration:
        path: configs/calibration.yaml
        nominal_hfov_deg: 65.0
        default_camera_height_m: 1.5
        default_lateral_offset_m: 0.0
        overlay_distances_m: [10, 20, 30, 50, 80, 100]
      kf:
        q_acc: 2.0
        r_scale: 1.0
        gate_chi2: 9.0
        init_vel_sigma_mps: 25.0
        reset_lost_frames: 5
        reset_jump_m: 25.0
        reset_max_rejects: 3
      motion_fd_window_s: 0.5
      occlusion_iou_thresh: 0.15
      confidence:
        min_hits_full: 8
        min_age_full: 10
        rel_sigma_scale: 0.35
        role_stable_full: 5
        innov_nis_scale: 4.0
        reject_penalty: 0.15
        truncated_conf_scale: 0.70
        occlusion_conf_scale: 0.65
        w_det: 0.20
        w_track: 0.15
        w_innov: 0.20
        w_sigma: 0.25
        w_role: 0.20
      eps_v_closing_mps: 0.5
      min_track_hits: 5
      lane_role_min_frames: 3
      recent_lost_window_s: 2.0
      ego_speed:
        mode: manual
        manual_kmh: 30.0
        stale_s: 2.0
        file_path: ""
        serial_port: auto
        serial_baud: 9600
    m4:
      delta_v_mps: 8.0              # assumed speed advantage of the following car over the truck
      truck_length_m: 12.0          # measure your vehicle
      follow_gap_m: 8.0
      car_length_m: 4.5
      clear_gap_m: 8.0
      lane_change_time_s: 2.0
      d_margin_m: 20.0
      k_ttc_safety: 1.5
      assumed_oncoming_kmh: 60.0    # used only when no oncoming vehicle is visible
      perception_range_m: 100.0     # placeholder: MUST be measured on Day 17
      min_return_gap_m: 25.0        # lead vehicle ahead of the truck in the ego lane
      conf_min: 0.5                 # aligned with m2.lane_conf_min (no [0.5,0.6) dead zone)
      stale_s: 0.3
      fsm: {n_to_unsafe: 2, n_to_safe: 8, min_dwell_unsafe_s: 1.0, min_dwell_safe_s: 0.5,
            enter_safe_ratio: 1.15, stay_safe_ratio: 1.0, max_flicker_per_min: 12.0}
    m5:
      transport: serial           # serial | loopback | none
      port: auto
      baud: 115200
      heartbeat_hz: 10
      esp32_timeout_ms: 500
    pipeline: {queue_size: 2, drop_policy: oldest, target_fps: 15}

## 6. Change log
- 2026-12-19 (Day 2, tag `day02`): No changes to v1 enums, data types, UART protocol, or default config keys. Added `FrameSource` (`FileSource`, `CameraSource`, `StreamSource`), `Recorder` (`<name>.mp4` + `<name>.frames.jsonl`), `replay`, timing helpers, and HUD helpers; CLI `record` and `replay` are active.
- 2026-12-19 (Day 3, tag `day03`): No changes to v1 enums, data types, UART protocol, or default config keys. Verified all 4 golden vectors in `tests/golden/protocol_vectors.json` alongside 30 invalid vectors for Day 14 reuse. Implemented M5 software path (`protocol.py`, `transport.py`, `esp32_sim.py`, `virtual_led.py`, `module.py` with `DriverOutput` stale-decision auto-WHITE at `m4.stale_s` and 10 Hz heartbeat); CLI `output-test` is active.
- 2026-12-20 (Day 4, tag `day04`): No changes to v1 enums, data types, UART protocol, or default config keys. Implemented M1 detection (`src/sova/m1_perception/detector.py`: `VehicleDetector`, `model.names` class resolution, xyxy clipping, optional far-ROI upscale + class-aware NMS merge, `draw_detections` overlay, `m1_demo_command`); CLI `m1-demo` is active; added `tools/benchmark_m1.py` and `tools/export_onnx.py`.
- 2026-12-20 (Day 5, tag `day05`): No changes to v1 enums, data types, UART protocol, or default config keys. Implemented M1 tracking (`configs/bytetrack.yaml`, `src/sova/m1_perception/tracker.py`: `VehicleTracker` wrapping Ultralytics `BYTETracker`, `src/sova/m1_perception/module.py`: `VehiclePerception.process() -> M1Output`, `draw_tracks`, `m1_run_command`); CLI `m1-run` is active; added `tools/m1_stats.py` and `docs/ARCHITECTURE.md`.
- 2026-12-21 (Day 6, tag `day06`): No changes to v1 enums, data types, UART protocol, or default config keys. Vendored inference-only UFLD-v2 (`third_party/ufld_v2/`, MIT, commit `c903880678454dfd9b55a63022368db05c00bc6d`); implemented `src/sova/m2_lane/ufld_backend.py` (`UFLDv2Config`, internal `RawLanes`, `to_original_coords`, `to_network_coords`, `pred2coords_raw`, `UFLDv2Backend`, `draw_raw_lanes`, `m2_demo_command`); CLI `m2-demo --backend ufld` is active (classical/auto deferred to Day 7). Added `docs/M2_UFLD_ASSESSMENT.md` and `docs/figures/m2_ufld/`.
- 2026-12-21 (Day 7, tag `day07`): No changes to v1 enums, data types, or UART protocol. Added `m2.{ufld_roi,road_edge,hybrid,geometry,synthetic,confidence,classical}` keys (incl. `async_max_age_s`, `ego_max_mean_sat`, `ego_max_dark_frac`) to `configs/default.yaml`, `src/sova/config.py`, and section 5 above. Finished M2 with non-blocking `AsyncUFLDWorker` in interactive `m2-demo`, anti-flicker hybrid holding, and HSV road-surface validation rejecting coloured/dark occlusions.
- 2026-12-22 (Day 8, tag `day08`): No changes to v1 enums, data types, or UART protocol. Added `m3.pixel_sigma_px` (`3.0`) and `m3.calibration.{path,nominal_hfov_deg,default_camera_height_m,default_lateral_offset_m,overlay_distances_m}` to `configs/default.yaml`, `src/sova/config.py`, and section 5 above. Implemented `CameraModel` + YAML persistence (`src/sova/m3_spatial/calibration.py`), `pixel_to_ground`/`ground_to_pixel`/`distance_uncertainty`/`calibrated_ego_ref_x_bottom` (`src/sova/m3_spatial/ground_plane.py`), `calibrate {intrinsics,extrinsics,validate,overlay}` CLI (`src/sova/m3_spatial/calib_cli.py`), and `ego_ref_provider` wiring from `cli.py` into `LaneUnderstanding` (camera-centre fallback when uncalibrated). Added `docs/CALIBRATION.md`.
- 2026-12-22 (Day 9, tag `day09`): No changes to v1 enums, data types, or UART protocol. Added `m3.{dist_consistency_tol,size_prior_rel_sigma,bbox_width_sigma_px,edge_margin_px,inconsistent_conf_scale,lane_fallback_conf_scale,off_road_half_width_lanes,direction_window_frames,direction_min_span_s,direction_bbox_growth_eps}` to `configs/default.yaml`, `src/sova/config.py`, and section 5 above. Implemented `src/sova/m3_spatial/{association,distance,direction,overlay}.py` and `tools/m3_preview.py`; `dist_filtered_m`, `v_rel_mps`, and `ttc_s` stay `None` (`ttc_valid=False`) until Day 10.
- 2026-12-22 (Day 10, tag `day10`): No changes to v1 enums, data types, or UART protocol. Added `m3.kf.{init_vel_sigma_mps,reset_lost_frames,reset_jump_m,reset_max_rejects}`, `m3.{motion_fd_window_s,occlusion_iou_thresh}`, `m3.confidence.*`, and `m3.ego_speed.{file_path,serial_port,serial_baud}` to `configs/default.yaml`, `src/sova/config.py`, and section 5 above. Implemented `src/sova/m3_spatial/{kalman,motion,ego_speed,module}.py` (`SpatialEstimation.process() -> M3Output`); CLI `m3-demo` is active. `M3Output.image_quality` stays `1.0` until Day 18.
- 2026-12-22 (Day 11, tag `day11`): No changes to v1 enums, data types, UART protocol, or default config keys. Implemented pure M4 rule engine (`src/sova/m4_decision/{reasons,confidence,risk,rules}.py`), 40-case scenario table (`tests/scenarios/m4_cases.yaml`), and `tests/test_m4_rules.py` (incl. 10,000-sample randomized safety property test). No FSM/hysteresis yet (Day 12).
- 2026-12-22 (Day 12, tag `day12`): No changes to v1 enums, data types, or UART protocol. Added `m4.fsm.max_flicker_per_min: 12.0` to `configs/default.yaml`, `src/sova/config.py`, and section 5 above. Finished M4 with `OvertakingFSM`, `Watchdog`, `safe_stage` (`src/sova/m4_decision/{fsm,watchdog,module}.py`, `OvertakingDecision.process() -> M4Output`), synthetic 15 FPS scenario simulator (`src/sova/sim/scenario_gen.py`), 9 YAML scenarios in `tests/scenarios/`, and CLI `sim-run`.
- 2026-12-24 (Day 13, tag `day13`): No changes to v1 enums, data types, or UART protocol. Added `m2.max_age_frames: 15` to `configs/default.yaml`, `src/sova/config.py`, and section 5 above. Implemented full parallel pipeline orchestrator (`src/sova/pipeline/orchestrator.py`: capture thread, parallel M1/M2 workers, join by `frame_id`, bounded queues, `safe_stage`, M2 reuse/staleness guard, session JSONL + optional annotated video, `--profile` summary); CLI `run` is active. Updated `docs/ARCHITECTURE.md` with the ASCII threading diagram.
- 2026-12-27 (post-Day 13 fix): No changes to v1 enums, data types, or UART protocol. Added `road_type: two_lane` (`two_lane | multi_lane`) to `configs/default.yaml`, `src/sova/config.py`, and section 5 above. Propagated `road_type` through M2 (`geometry.py`/`module.py`) and M3 (`association.py`/`module.py`/`overlay.py`) so 4-lane/divided roads label the adjacent passing lane `ADJACENT_SAME` instead of `OPPOSITE`. Upgraded M4 (`reasons.py`/`rules.py`) with `PASSING_LANE_BLOCKED` for `multi_lane` `ADJACENT_SAME` vehicles and a speed-aware dynamic return-gap check (`min_return_gap_m + max(0, -v_rel) * T_total`) for `EGO_AHEAD` lead vehicles. Improved `orchestrator.py` diagnostics (`d_req`/`d_avail`, `road_type`, calibration resolution mismatch warning, `d_required > perception_range_m` startup warning, `reason_counts` in profile table) and CPU PyTorch thread capping for live parallel `auto`/`hybrid`/`ufld`.
- 2026-12-27 (false-GREEN & HUD fix): Fixed critical `video1 f=656` bug in `src/sova/m4_decision/rules.py` where an active `LaneRole.UNKNOWN` vehicle with `dist_m=None` (e.g. giant truck above a miscalibrated `pitch=0` horizon) was ignored and allowed `CLEAR`/`SAFE`; it now sets `UNRESOLVED_OBSTACLE -> UNCERTAIN`. Aligned `m4.conf_min: 0.5` with `m2.lane_conf_min: 0.5` (removing the `[0.50, 0.60)` silent dead zone). Made HUD panel compact on `<1000 px` frames and added `raw=` alongside `final=`.
- 2026-12-27 (accuracy fixes): Added `m1.self_mask: {enabled: true, min_width_frac: 0.75, max_height_frac: 0.48, bottom_y_frac: 0.90}` to `configs/default.yaml`, `src/sova/config.py`, and section 5 above (`detector.py` filters wide flat ego-hood/handlebar false detections). Added M3 vertical lane extrapolation (`association.py`, flag `'lane_extrapolated'`) when `bottom_center` falls vertically outside M2's ROI band. Fixed M4 `multi_lane` passing-lane checks to inspect only the overtaking side (`traffic_side`), added `two_lane` `OPPOSITE`+`SAME_DIR` corridor checking (`PASSING_LANE_BLOCKED`), and passed speed-aware `d_lead_req` into `compute_risk()` (`risk.py`). Day 14 hardware work paused by user (software draft files present, not flashed/verified).
