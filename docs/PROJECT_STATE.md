# SOVA project state
Last updated: 2026-12-27
Current day: 13

## Day log
| Day | Scope | Status | Tag | Notes |
| --- | --- | --- | --- | --- |
| 1 | Bootstrap, env, config, contracts | done | | Repaired `.venv` deps on 2026-12-19; Python 3.13.3 (WARN) |
| 2 | Video I/O, recorder, replay, HUD | done | day02 | Sources, recorder, replay, timing, HUD, benchmark, 48 tests pass |
| 3 | M5 software: protocol, virtual LED, ESP32 sim | done | day03 | Protocol, 34 golden/invalid vectors, transports, ESP32Sim, VirtualLed, DriverOutput, 74 tests pass |
| 4 | M1 detection | done | day04 | YOLOv8n `VehicleDetector`, far-ROI NMS, overlay, `m1-demo`, `benchmark_m1.py`, `export_onnx.py`, 81 tests pass |
| 5 | M1 tracking | done | day05 | `configs/bytetrack.yaml`, `VehicleTracker` (`BYTETracker`), `VehiclePerception`, `m1-run`, `tools/m1_stats.py`, `docs/ARCHITECTURE.md`, 89 tests pass |
| 6 | M2 UFLD-v2 backend | done | day06 | Vendored UFLD-v2 (`third_party/ufld_v2/`), `models/culane_res18.pth` downloaded, `UFLDv2Backend`, `m2-demo`, `docs/M2_UFLD_ASSESSMENT.md`, 99 tests pass |
| 7 | M2 lane structure + fallback | done | day07 | Async `hybrid` (Direct-ROI UFLD + HSV ridge + Lab road-edge), road-surface occlusion check, anti-flicker hold, 1x `m2-demo` (`34 FPS, p95=42ms`), 128 tests pass |
| 8 | Calibration + ground plane | done (pending real data) | day08 | `calibration.py`, `ground_plane.py`, `calib_cli.py`, M2 `ego_ref_provider` wiring, `docs/CALIBRATION.md`, nominal overlay check; 146 tests pass |
| 9 | M3 association + fused distance | done | day09 | `association.py`, `distance.py`, `direction.py`, `overlay.py`, `tools/m3_preview.py`; 153 tests pass |
| 10 | M3 Kalman, v_rel, TTC, ego speed | done | day10 | `kalman.py`, `motion.py`, `ego_speed.py`, `module.py`, `m3-demo` CLI; 160 tests pass |
| 11 | M4 rule engine | done | day11 | `reasons.py`, `confidence.py`, `risk.py`, `rules.py`, 40 YAML cases, 10k-sample randomized safety test; 206 tests pass |
| 12 | M4 FSM, watchdog, simulator | done | day12 | `fsm.py`, `watchdog.py`, `module.py`, `sim/scenario_gen.py`, 9 scenarios, `sim-run` CLI + timeline plot; 224 tests pass |
| 13 | Full pipeline integration | done | day13 | `orchestrator.py`, parallel M1/M2 threads, `safe_stage`, `run` CLI, session JSONL + annotated video, `--profile`, 234 tests pass |
| 14 | ESP32 firmware + wiring | paused (software drafted) | | Firmware/docs/`hw-test`/DTR-RTS non-reset open drafted; hardware & flashing paused by user (`arduino-cli` not installed) |
| 15 | Hardware-in-the-loop, latency | todo | | |
| 16 | Eval framework + annotation | todo | | |
| 17 | Tuning experiments | todo | | |
| 18 | Fault injection, robustness, speed | todo | | |
| 19 | Field protocol, demo, packaging | todo | | |
| 20 | Final results, docs, viva | todo | | |

## Decisions (date - decision - reason)
- 2026-12-19 - Installed missing `requirements.txt` packages (`opencv-python`, `pyyaml`, `rich`, `pyserial`, `scipy`, `matplotlib`, `tqdm`, `ultralytics`), `pytest`, and editable `sova` (`--no-deps`) into `.venv`, keeping existing `torch 2.16.0+cpu` and `torchvision 0.29.2+cpu` - required for `sova doctor`, `pytest`, and Day 2 I/O.
- 2026-12-19 - Ran `git init` inside `project_sova/` - previously `git` resolved to `C:\Users\GOD\.git`.
- 2026-12-19 - Used `uint8`-safe synthetic pixel values (`(i * 25) % 256`) in recorder tests for NumPy 2.x compatibility.
- 2026-12-19 - Updated `AGENTS.md` session-end rule to review/update `AGENTS.md`, `docs/PROJECT_STATE.md`, and `docs/INTERFACES.md` on every daily prompt; added Day 2 entry to `docs/INTERFACES.md` change log.
- 2026-12-19 - Verified all 4 golden UART checksums programmatically and fixed 6 semantic invalid vectors in `tests/golden/protocol_vectors.json` to carry valid XOR checksums so they test code/seq/field validation rather than short-circuiting on checksum mismatch.
- 2026-12-19 - Kept `configs/default.yaml` unchanged for Day 3; `DriverOutput` reuses `m5.*` and `m4.stale_s`. `output-test` stops heartbeat without sending a final `W` so timeout-to-WHITE is exercised genuinely.
- 2026-12-20 - Omitted `half=False` on CPU inference in `VehicleDetector` and `export_onnx.py` because Ultralytics `8.4.249` emits a deprecation warning for `half` (use `half=True` only when CUDA is active). Kept `configs/default.yaml` unchanged for Day 4.
- 2026-12-20 - `tools/export_onnx.py` checks `importlib.util.find_spec("onnx")` and skips cleanly instead of letting Ultralytics auto-install packages silently.
- 2026-12-20 - Fed SOVA-filtered `Detection` objects into Ultralytics `BYTETracker` (`ultralytics 8.4.249`) via a lightweight NumPy adapter instead of calling `model.track()`, keeping `config.m1.conf` and optional `far_roi` under SOVA's control (`docs/ARCHITECTURE.md`).
- 2026-12-20 - Kept `configs/default.yaml` unchanged for Day 5; `configs/bytetrack.yaml` carries Ultralytics `8.4.249` defaults and runtime overrides inject `config.m1.conf`, `track_buffer`, and `match_thresh`. Retained recently lost activated tracks in `VehicleTracker` metadata for `config.m3.recent_lost_window_s` even if `BYTETracker` evicts them earlier (`track_buffer`).
- 2026-12-21 - Vendored minimal inference-only UFLD-v2 files into `third_party/ufld_v2/` (commit `c903880678454dfd9b55a63022368db05c00bc6d`, MIT), skipping DALI, `my_interp/build.sh`, and training deps; isolated loader avoids `model` namespace collisions and uses `weights=None` + `device` instead of hardcoded `pretrained=True` / `.cuda()`. Installed `gdown 7.0.0` into `.venv` to download `models/culane_res18.pth`.
- 2026-12-21 - Kept `configs/default.yaml` and `src/sova/types.py` unchanged for Day 6; `RawLanes` is internal to `sova.m2_lane`. Fixed `m2_demo_command` to call `create_source(..., mode=...)` and `src.properties().frame_count` matching `sources.py`.
- 2026-12-21 - Added `m2.{geometry,synthetic,confidence,classical}` config sub-sections to `configs/default.yaml`, `src/sova/config.py`, and `docs/INTERFACES.md` section 5 so all Day 7 M2 parameters live in config with no magic numbers. Kept `src/sova/types.py` unchanged.
- 2026-12-21 - Reshaped `cv2.HoughLinesP` output with `np.asarray(lines, dtype=np.float64).reshape(-1, 4)` in `ClassicalLaneBackend` after OpenCV 5.1.0 returned shape `(N, 4)` instead of `(N, 1, 4)`. Routed `m2-demo` CLI to `sova.m2_lane.module.m2_demo_command` (default `--backend auto`), leaving `ufld_backend.py` intact for Day 6 tests.
- 2026-12-21 - Upgraded `ClassicalLaneBackend` from Canny-on-all-edges to multi-scale HSV bilateral pavement-flank ridge (`proc_width=640`, `density_max_frac=0.35`, slope-consistent clustering, straight-line residual check) because Canny fired on dark helmet/mirror edges and HLS saturation blew up on bright white paint (`S=80` on `L=219` in `video3.mp4 f=8994`).
- 2026-12-21 - Tightened `geometry.py` (`ransac_inlier_px=8.0`, `ransac_min_inlier_frac=0.70`, `max_raw_residual_px=18.0`, `min_abs_slope=0.22`, `max_chord_dev_frac=0.08`, `dup_merge_px=60.0`, crossing suppression on both shared and near-field bands, `min_region_width_px=60.0`) to suppress duplicate overlapping lanes, near-horizontal grass lines, wild curves, and crossing false positives.
- 2026-12-21 - Added `FileSource.skip_to_frame()` and manual wall-clock pacing + `--speed` (default `1.0`) in non-deterministic `m2-demo` so 60 FPS clips play at ~1x real-time speed even on CPU (`--deterministic` still processes every frame sequentially).
- 2026-12-21 - Benchmarked all 5 M2 methods from `amalh918/SOVA.git` (`docs/M2_REF_BENCHMARK.md`): integrated `DirectROITransform` (`m2.ufld_roi`, default `[0.0..1.0, 0.35..0.71]`), CIE-Lab drivable road-edge fallback (`src/sova/m2_lane/road_edge.py`) with HSV saturation seed guard (`seed_max_mean_sat=55.0`, capped at `max_conf=0.45`), `min_ufld_loc_prob` + sustained-zigzag filtering (`geometry.py`), and `hybrid` strided mode (`m2.hybrid.ufld_stride=3`, `auto` -> `hybrid`, permanent fallback to `classical` on failure). Updated `ref_row_frac` to `0.70` to match the Direct-ROI road band.
- 2026-12-21 - Added `AsyncUFLDWorker` (single-slot daemon thread) in non-deterministic `m2-demo`, anti-flicker UFLD hold on intermediate stride frames, `cap.grab()` skip threshold raised to `60` frames, and HSV road-surface validation (`is_ego_region_road_like`, `ego_max_mean_sat=65.0`, `ego_max_dark_frac=0.45`) after measuring asphalt `S=39.9–42.4` vs blue-shirt occlusion `S=132.0` (`video2 f=3572`).
- 2026-12-22 - Side-by-side diff vs `amalh918/SOVA` `m2_lane/processor.py` on `road1.mp4` (`1920x1080`) proved raw UFLD tensors matched (`±0.01`) but our hardcoded `ransac_inlier_px=8.0` and random 3-pt RANSAC dropped clean 1080p lanes (`road1 f=528` `slot 1 res=8.2 px`, `slot 3 res=7.2 px`), and `ego_max_mean_sat=65.0` dropped `f=528` (`S=66.6`). Fixed by scaling pixel tolerances with `img_width / 1280.0`, adding a direct quadratic fit fast-path before RANSAC, setting `ufld_roi` to `0.32..0.68` (matching `ref_sova` above the hood) and `ref_row_frac=0.67`, and raising `ego_max_mean_sat` to `115.0` (passes wet sky-tinted asphalt `S=100.7` in `road2.mp4`, still rejects `video2 f=3572` blue shirt `S=132.0`). Also restricted crossing suppression in `geometry.py` to the observed overlapping vertical band `[ov_lo, ov_hi]` so converging lanes are never falsely rejected above the vanishing point.
- 2026-12-22 - Added `m3.pixel_sigma_px` (`3.0`) and `m3.calibration.*` config keys to `configs/default.yaml`, `src/sova/config.py`, and `docs/INTERFACES.md` section 5 for Day 8; kept `src/sova/types.py` unchanged. Used pitch > 0 = tilted downward (`horizon_y = cy - fy * tan(pitch_rad)`), roll assumed 0, point-wise `cv2.undistortPoints` / `cv2.projectPoints`, and NumPy per-image RMS error after OpenCV `5.1.0` rejected `cv2.norm(CV_32FC1, CV_32FC2)`. Wired calibrated `ego_ref_x_bottom` into M2 via `ego_ref_provider` from `cli.py` so M2 does not import M3 directly. Did NOT create a fake `configs/calibration.yaml`.
- 2026-12-22 - Added Day 9 `m3.{dist_consistency_tol,size_prior_rel_sigma,bbox_width_sigma_px,edge_margin_px,inconsistent_conf_scale,lane_fallback_conf_scale,off_road_half_width_lanes,direction_window_frames,direction_min_span_s,direction_bbox_growth_eps}` config keys to `configs/default.yaml`, `src/sova/config.py`, and `docs/INTERFACES.md` section 5; kept `src/sova/types.py` unchanged. Kept `dist_filtered_m`, `v_rel_mps`, `ttc_s` as `None` (`ttc_valid=False`) until Day 10. Placed Day 9 preview wiring in `Day9SpatialEstimator` (`src/sova/m3_spatial/overlay.py`) and `tools/m3_preview.py` rather than creating a stub `m3_spatial/module.py` ahead of Day 10. Enforced safety contract: missing calibration, size mismatch, or above-horizon bottom center always returns `dist_m=None` with a flag (never substitutes size prior).
- 2026-12-22 - Added Day 10 `m3.kf.{init_vel_sigma_mps,reset_lost_frames,reset_jump_m,reset_max_rejects}`, `m3.{motion_fd_window_s,occlusion_iou_thresh}`, `m3.confidence.*`, and `m3.ego_speed.{file_path,serial_port,serial_baud}` to `configs/default.yaml`, `src/sova/config.py`, and `docs/INTERFACES.md` section 5; kept `src/sova/types.py` unchanged. Used Joseph-form 2-state `[d, v]` CV Kalman update with single-outlier NIS gating and reset on lost > `reset_lost_frames`, `reset_max_rejects` consecutive rejections, or 2 consecutive rejections >= `reset_jump_m`. Tracked confirmed `ONCOMING`/`OPPOSITE` losses across both `TrackState.lost` and disappeared tracks so `recent_oncoming_lost` stays `True` for `recent_lost_window_s`. Kept `image_quality=1.0` placeholder until Day 18.
- 2026-12-22 - Fixed choppy/stalled 1x playback in `m3-demo` on 55.75 FPS `video1.mp4` by switching non-deterministic file playback to `FileSource.skip_to_frame()` wall-clock pacing (matching Day 7 `m2-demo`), enabling async UFLD in non-deterministic mode, adjusting `start_wall` on pause/resume, and adding `--speed` (default `1.0`). `--deterministic` still processes every frame sequentially.
- 2026-12-22 - Kept `src/sova/types.py`, `configs/default.yaml`, and `docs/INTERFACES.md` section 5 unchanged for Day 11 (zero new config keys; parameter-free squashed max-ratio `risk` `r / (1 + r)` and weakest-link `min` `confidence`). Passed M1/M2 context (`now_t`, `lane_conf`, `lane_synthetic`, `m1_ok`, `m2_ok`, `confirmed_track_ids`) as optional keyword args on `evaluate_rules()`; missing `lane_conf` fails safe to `UNCERTAIN`. Treated active `OPPOSITE` `{ONCOMING, STATIONARY, UNKNOWN}` vehicles as opposing-lane obstacles.
- 2026-12-22 - Randomized 10,000-sample safety test in `tests/test_m4_rules.py` caught an edge case where an active `EGO_AHEAD` vehicle with `dist_m=None` could be masked by a second farther `EGO_AHEAD` vehicle with a known distance. Fixed `assess_situation()` / `evaluate_rules()` to inspect all active `EGO_AHEAD` vehicles and include them in `relevant_vehicles`.
- 2026-12-22 - Added `m4.fsm.max_flicker_per_min` (`12.0`) to `configs/default.yaml`, `src/sova/config.py`, and `docs/INTERFACES.md` section 5 for Day 12 steady-scenario flicker checks; kept `src/sova/types.py` unchanged. Placed `Watchdog` and `safe_stage` in `src/sova/m4_decision/watchdog.py` (re-exported from `sova.m4_decision`) so `src/sova/pipeline/` stays untouched until Day 13.
- 2026-12-22 - Designed `OvertakingFSM` to leave `SAFE` immediately on frame 1 of raw `UNSAFE` (dropping to `UNCERTAIN`, or `UNSAFE` when `n_to_unsafe==1`) rather than holding GREEN through a hazard frame; `UNSAFE` requires `n_to_unsafe` consecutive raw `UNSAFE` frames and holds for `min_dwell_unsafe_s` (overridden only by watchdog `force_uncertain()`).
- 2026-12-22 - Day 12 scenarios apply `config_overrides: ["m4.perception_range_m=220.0"]` to exercise `SAFE -> UNSAFE` transitions at staged 5 m/s ego speed (default `perception_range_m=100.0` intentionally keeps clear-road output `UNCERTAIN` until measured on Day 17). Set `steady: false` on `track_flicker.yaml` (deliberate repeated dropout stress test: 35/min transitions, 0 false-GREEN) and added `steady_unsafe.yaml` at 45 m (`d_req=58.3 m`, fixed from initial 70 m which was clear) to verify steady `UNSAFE` flicker (4.00/min).
- 2026-12-24 - Added `m2.max_age_frames: 15` to `configs/default.yaml`, `src/sova/config.py`, and `docs/INTERFACES.md` section 5 for Day 13 parallel join staleness; kept `src/sova/types.py` unchanged. Used `_flight_cond` bounded blocking in `--deterministic` mode after integration testing caught `_in_flight` eviction on fast synthetic clips (`max_keep=max(4, 2*queue_size)` bounds memory for long clips with zero drops).
- 2026-12-24 - In `PipelineOrchestrator`, passed `now_t=m3_out.t` in `--deterministic` mode (file timestamps start at `0.0`) and `now_t=m3_out.t + (monotonic - t_capture)` in live mode so `m4.stale_s` tracks real processing age; `DriverOutput` still uses `time.monotonic()` independently for stall fail-safe to `WHITE`. Deferred PyTorch CPU thread contention tuning to Day 18 (per Day 13 scope).
- 2026-12-27 - Diagnosed why `video1.mp4` showed `UNCERTAIN` on all frames (`CALIB_INVALID` against `1920x1080` default calib; `RANGE_INSUFFICIENT` with `d_req=179.56m > perception_range_m=100.0m` at default `30+60 km/h`). Added `road_type: two_lane` (`two_lane | multi_lane`) in config/M2/M3/M4 so divided roads label the adjacent passing lane `ADJACENT_SAME` and M4 checks it (`PASSING_LANE_BLOCKED`), made `EGO_AHEAD` return gap speed-aware (`min_return_gap_m + max(0, -v_rel) * T_total`), added explicit startup/HUD diagnostics (`CALIB MISMATCH`, `d_req/d_avail`, `Top reasons`), and capped PyTorch CPU intra-op threads to `max(1, cpu_count // 2)` in live parallel `auto`/`hybrid`/`ufld`. Safety Rule 1 (`RANGE_INSUFFICIENT -> UNCERTAIN`) was intentionally preserved.
- 2026-12-27 - Completed read-only Part D audit (`docs/AUDIT_2026-12-27.md`). Started Day 14 software (`docs/HARDWARE.md`, `firmware/sova_esp32/sova_esp32.ino`, `README.md`, `SerialTransport` DTR/RTS non-reset open, `hw-test` CLI), then paused hardware work per user request to prioritize perception & decision accuracy.
- 2026-12-27 - Applied 4 real accuracy fixes measured on `road1.mp4`: `m1.self_mask` removes ego-hood/handlebar false detections (`w>=0.75, h<=0.48, y2>=0.90`); M3 `association.py` extrapolates vertically out-of-band vehicles via `lateral_m` (`'lane_extrapolated'`); M4 `rules.py` checks `multi_lane` `ADJACENT_SAME` only on the overtaking side and checks `two_lane` `OPPOSITE+SAME_DIR` inside the overtaking corridor; M4 passes speed-aware `d_lead_req` into `compute_risk()`.

## Parameters changed from configs/default.yaml (value - evidence)

## Measured facts (only from real runs: machine, FPS, latency, ranges, errors)
- Machine: Windows-11-10.0.22000-SP0, 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz (4 logical cores), 7.8 GB RAM, Intel(R) UHD Graphics (PyTorch CUDA unavailable), Python 3.13.3, OpenCV 5.1.0, NumPy 2.5.5.
- Day 2 I/O (`docs/BENCHMARK.md`, deterministic mode):
  - `FileSource (video1.mp4)` 848x478 (300 frames, container fps=55.75): 847.3 FPS, mean=1.17 ms, p50=0.99 ms, p95=2.59 ms, drops=0.
  - `FileSource (synthetic 720p)` 1280x720 (150 frames, container fps=30.00): 422.7 FPS, mean=2.34 ms, p50=2.04 ms, p95=4.03 ms, drops=0.
  - Camera index 0: not detected / failed to open (skipped).
- Replay CLI smoke check (`video1.mp4`, deterministic, 30 frames): avg FPS=831.8, read mean=1.36 ms, p50=0.94 ms, p95=2.97 ms.
- Tests: `.venv\Scripts\python.exe -m pytest -q` -> `246 passed in 27.88s` (incl. `test_self_mask_filters_ego_hood_keeps_real_truck`, `test_m2_vertical_miss_extrapolates_using_lateral_m`, overtaking-side `multi_lane` & `two_lane` `OPPOSITE+SAME_DIR` tests, speed-aware `risk.py` test, and Day 14 software tests).
- 2026-12-27 `road1.mp4` accuracy benchmark (`80` frames `f=0..948 step 12`, `hybrid`, `multi_lane`, CPU, `configs/calibration.yaml` nominal):
  - **BEFORE:** `UNKNOWN=167` (`48%`), `EGO_AHEAD=90`, `ADJACENT_SAME=34`, `dist_inconsistent=119`, `box_truncated=56`, `track_lost=144`, `kf_outlier_rejected=14`, `raw={'UNCERTAIN': 65, 'UNSAFE': 15}`.
  - **AFTER:** **`UNKNOWN=0` (`0%`)**, **`EGO_AHEAD=130`**, **`ADJACENT_SAME=81`**, **`dist_inconsistent=64`** (`-46%`), **`box_truncated=35`** (`-38%`), **`track_lost=108`** (`-25%`), **`kf_outlier_rejected=10`** (`-29%`), `raw={'UNCERTAIN': 62, 'UNSAFE': 18}`, `lane_extrapolated=94`.
  - Compare `hybrid` vs `classical` on same 80 frames (pre-fix): `hybrid` `synth=0/80, lane_conf=0.812, >=0.5: 78/80` vs `classical` `synth=18/80, lane_conf=0.446, >=0.5: 40/80`.
- 2026-12-27 `video1.mp4` (`60` deterministic frames, `calib_video1_nominal.yaml`, `ego=14`, `assumed_oncoming=16`, post-`f86c000`): `avg_fps=15.19`, `e2e p95=304.67ms`, `SAFE=15 UNCERTAIN=45 UNSAFE=0` (`CLEAR=50`).
- 2026-12-27 pipeline verification (CPU i3-1115G4):
  - `video1.mp4` (`848x478 @ 55.75 fps`, `calib_video1_nominal.yaml`, `--backend classical`, `--ego-speed-kmh 18`, `--set m4.assumed_oncoming_kmh=20`, deterministic 40f): `avg_fps=9.71`, `e2e p95=499.99ms`, raw reasons `CLEAR=26, LOW_CONFIDENCE=14, LANE_UNRELIABLE=9` (FSM stayed `UNCERTAIN` because `100/92=1.087 < enter_safe_ratio=1.15`).
  - `video1.mp4` (`--ego-speed-kmh 14`, `--set m4.assumed_oncoming_kmh=16`, deterministic 40f): `avg_fps=10.32`, `e2e p95=427.37ms`, raw reasons `CLEAR=26, LOW_CONFIDENCE=14, LANE_UNRELIABLE=9` (FSM held `UNCERTAIN` because `lane_conf` dipped at `f=32` inside `min_dwell_safe_s=0.5s`).
  - `road1.mp4` (`1920x1080`, `--set road_type=multi_lane`, `--backend classical`, live/parallel 60f): `processed=17`, `avg_fps=6.20`, `e2e p95=258.35ms` (`PASS`), `UNSAFE=10, UNCERTAIN=7`, `Top reasons: LEAD_TOO_CLOSE=16, LOW_CONFIDENCE=7, UNCONFIRMED_HAZARD=6, LANE_UNRELIABLE=5, RANGE_INSUFFICIENT=5`.
  - `road1.mp4` (`--backend auto`, live/parallel 60f, PyTorch threads capped to `2`): worst M1 age dropped from `0.909s` to `0.531s`, still `> m4.stale_s (0.300s)` so `processed=0`, fail-safe `WHITE` (`M5 sent=31, acks=31, rtt_p95=0.20ms`).
- Day 13 `python -m sova run --source data/raw/road1.mp4 --output virtual --profile` (`1920x1080`, CPU-only i3-1115G4, `configs/calibration.yaml` lower-accuracy `nominal_hfov`, `config_hash=ef4f84a24ad5ac75`, targets `>=10 FPS` and `<300 ms p95`):
  - **Live/parallel `--backend auto` (`hybrid`, 60 frames captured)**: PyTorch CPU thread contention pushed M1 age to `0.310–0.909 s > m4.stale_s (0.300 s)`. Fail-safe dropped all 60 stale frames (`processed=0`, `m1_late_events=7`, `m2_q_dropped=48`), M5 heartbeat stayed `WHITE` (`sent=31, acks=31, rtt_p95=0.16 ms`). Targets: **NOT MET**.
  - **Deterministic `--backend auto` (`hybrid`, 30 frames)**: `avg_fps=4.47`, `elapsed=6.71 s`, `SAFE=0 UNSAFE=25 UNCERTAIN=5`, `m1 mean=213.63ms p50=252.52ms p95=348.13ms`, `m2 mean=183.55ms p50=7.72ms p95=599.33ms`, `m3 mean=2.52ms p95=7.30ms`, `m4 mean=0.13ms p95=0.16ms`, `m5_send mean=0.01ms p95=0.01ms`, `e2e mean=832.83ms p50=838.76ms p95=1084.28ms max=1256.29ms`, `M5 sent=81 acks=81 rtt_p95=0.19 ms`. Targets: **NOT MET**.
  - **Live/parallel `--backend classical` (60 frames captured)**: `processed=24`, `avg_fps=8.93`, `m1_dropped=36`, `m1_late_events=25`, `m2_reused=1`, `m2_stale_fail=1`, `SAFE=0 UNSAFE=10 UNCERTAIN=14`, `m1 mean=100.86ms p95=143.03ms`, `m2 mean=20.80ms p95=29.30ms`, `m3 mean=1.00ms p95=1.34ms`, `m4 mean=0.09ms p95=0.14ms`, `e2e mean=170.30ms p50=165.75ms p95=205.84ms max=236.93ms`, `M5 sent=28 acks=28 rtt_p95=0.15 ms`. FPS: **NOT MET** (`8.93 / >= 10.0`), p95: **PASS** (`205.84 / < 300.0 ms`).
  - Optimization options for Day 18: reduce `m1.imgsz` (e.g. `480`), increase `m2.run_every_n` / `m2.hybrid.ufld_stride`, export YOLOv8n/UFLD-v2 to ONNX Runtime / OpenVINO, and tune PyTorch CPU intra-op thread counts to avoid YOLOv8n+UFLD contention.
- Day 12 `sim-run` (all 9 scripted scenarios at 15 FPS, `m4.perception_range_m=220.0` override; all have `false_green_total=0`, `false_green_after_0.5s=0`, `invalid_safe=0`):
  - `clear_road.yaml` (225f, 15.0 s, steady): `SAFE=217 UNSAFE=0 UNCERTAIN=8`, `changes=1 (4.00/min)`.
  - `steady_unsafe.yaml` (225f, 15.0 s, steady, 45 m): `SAFE=0 UNSAFE=224 UNCERTAIN=1`, `changes=1 (4.00/min)`, `hazard_to_red_s=0.067`.
  - `oncoming_approach.yaml` (210f, 14.0 s, plot saved to `docs/figures/sim/oncoming_approach.png`): `SAFE=64 UNSAFE=134 UNCERTAIN=12`, `changes=3 (12.86/min)`, `hazard_to_red_s=0.133`.
  - `oncoming_curve_appear.yaml` (150f, 10.0 s): `SAFE=37 UNSAFE=104 UNCERTAIN=9`, `changes=3 (18.00/min)`, `hazard_to_red_s=0.067`.
  - `oncoming_pass_gone.yaml` (180f, 12.0 s): `SAFE=82 UNSAFE=56 UNCERTAIN=42`, `changes=3 (15.00/min)`, `hazard_to_red_s=0.067`.
  - `lead_too_close.yaml` (180f, 12.0 s): `SAFE=101 UNSAFE=62 UNCERTAIN=17`, `changes=5 (25.00/min)`, `hazard_to_red_s=0.067`.
  - `lane_lost.yaml` (180f, 12.0 s): `SAFE=104 UNSAFE=0 UNCERTAIN=76`, `changes=3 (15.00/min)`.
  - `track_flicker.yaml` (180f, 12.0 s): `SAFE=7 UNSAFE=132 UNCERTAIN=41`, `changes=7 (35.00/min)`, `hazard_to_red_s=0.0`.
  - `ego_speed_lost.yaml` (180f, 12.0 s): `SAFE=111 UNSAFE=0 UNCERTAIN=69`, `changes=3 (15.00/min)`.
- Day 10 `m3-demo` headless check (`road1.mp4`, `1920x1080`, `--backend hybrid --deterministic --max-frames 30`, using existing lower-accuracy `source=nominal_hfov` `configs/calibration.yaml`, CPU):
  - `frames=30, vehicle_obs=94, with_ttc=35, oncoming_frames=0, recent_lost_frames=0, avg_fps=5.20`
  - `m3: mean=0.74ms p50=0.71ms p95=1.08ms`
  - Visually inspected `logs/m3_day10_road1_demo.png`: `#2 EGO_AHEAD 23.5m v=-0.7m/s TTC=36.0s SAME`; stationary hood false detection `#3 UNKNOWN 1.5m v=-0.0m/s TTC=- STAT [INC]`.
- Day 10 `m3-demo` 1x wall-clock pacing check (`video1.mp4`, `848x478 @ 55.75 fps`, `--backend auto --speed 1.0 --max-frames 40`, CPU): `avg_fps=7.59, playback=0.92x, m3: mean=0.23ms p50=0.14ms p95=0.54ms`.
- Day 9 `tools/m3_preview.py` headless check (`road1.mp4`, `1920x1080`, `--backend hybrid --deterministic --max-frames 30`, using existing lower-accuracy `source=nominal_hfov` `configs/calibration.yaml`, CPU):
  - `frames=30, vehicle_obs=94, with_dist=94, inconsistent=26, lane_fallback=0, oncoming_obs=0, avg_fps=5.11`
  - `m3_day9: mean=0.48ms p50=0.50ms p95=0.59ms`
  - Visually inspected `logs/m3_day9_road1_preview.png`: `#2 EGO_AHEAD 23.5+-0.7m SAME` cleanly tracks the car ahead; ego hood false detection flagged `[INC]` and `UNKNOWN`; truncated edge box flagged `UNKNOWN`.
- Day 8 calibration CLI checks:
  - `calibrate intrinsics --images "data/calib/chessboard/*.jpg" --board 9x6 --square-mm 25` -> exited `2` cleanly with instructions (no chessboard images present).
  - `calibrate overlay --source data/raw/road1.mp4 --allow-nominal --frame-index 300 --out docs/figures/calib` -> saved `docs/figures/calib/road1_calib_overlay.png` (explicitly labelled `LOWER-ACCURACY nominal-HFOV fallback`; visually confirms `pitch=0` places the horizon below the true vanishing point on `road1.mp4`).
- Day 7 `road1.mp4` (`1920x1080`) verification after resolution-scaling + direct-quad-fit + ROI `0.32..0.68` + `ego_max_mean_sat=85.0` (`logs/road1_final_check/`):
  - `f=300`: `synth=False b=2 regs=1 ego=0 conf=0.811`
  - `f=528`: `synth=False b=3 regs=2 ego=0 conf=0.856` (`EGO` green + `OPPOSITE` red)
  - `f=600`: `synth=False b=3 regs=2 ego=1 conf=0.861` (`ADJACENT_SAME` blue + `EGO` green)
  - `f=750`: `synth=False b=3 regs=2 ego=1 conf=0.871` (`ADJACENT_SAME` blue + `EGO` green)
  - `f=900`: `synth=False b=2 regs=1 ego=0 conf=0.712`
  - `f=100, 480`: honest `synth=True conf=0.200` (rejected zigzag/single-lane frames).
  - `video2 f=3572` (blue shirt): still rejected (`synth=True conf=0.075`).
- Day 7 `m2-demo` async `road1.mp4` (`--backend auto --max-frames 60 --speed 1.0`): `avg_fps=24.02`, `m2_total mean=41.62ms p50=37.00ms p95=65.91ms`, `playback=0.87x`.
- Day 7 async `m2-demo` + surface-validation checks (CPU, OpenCV 5.1.0, `torch 2.16.0+cpu`):
  - `video5.mp4` (`--backend auto --max-frames 60 --speed 1.0`): `backend=hybrid async=True fallback=False avg_fps=34.16 playback=0.91x real_lanes=18.3% mean_conf=0.161`, `m2_total mean=29.27ms p50=23.68ms p95=41.78ms` (down from `p95=526.26ms` synchronous!).
  - `GOOD video5 f=846`: `synth=False bounds=2 ego=0 conf=0.801`.
  - `GOOD video1 f=1685`: `synth=False bounds=2 ego=0 conf=0.776`.
  - `GOOD video3 f=8994`: `synth=False bounds=2 ego=0 conf=0.771`.
  - `BAD  video2 f=3572`: `synth=True  bounds=2 ego=0 conf=0.075` (blue-shirt false positive rejected by `is_ego_region_road_like`).
- Day 6 weights: `models/culane_res18.pth` (`825,264,756` bytes, downloaded via `gdown 7.0.0` from official README Google Drive link; gitignored).
- Day 6 UFLD-v2 reality check (`docs/M2_UFLD_ASSESSMENT.md`, CPU, `torch 2.16.0+cpu`, 15 evenly spaced frames/clip, `14` on `video2.mp4`, `init+warmup=11.99s`):
  - `video1.mp4` (848x478): lanes/f=`1.60`, `>=1=73.3%`, `>=2=60.0%`, mean_conf=`0.790`, total=`505.3ms` (p50 `499.1`, p95 `595.4`), avg_fps=`1.98`
  - `video1_rec.mp4` (848x478): lanes/f=`0.87`, `>=1=53.3%`, `>=2=33.3%`, mean_conf=`0.808`, total=`426.3ms` (p50 `428.0`, p95 `472.0`), avg_fps=`2.35`
  - `video2.mp4` (848x478): lanes/f=`0.93`, `>=1=42.9%`, `>=2=28.6%`, mean_conf=`0.829`, total=`450.7ms` (p50 `444.2`, p95 `501.2`), avg_fps=`2.22`
  - `video3.mp4` (1280x720): lanes/f=`1.53`, `>=1=60.0%`, `>=2=60.0%`, mean_conf=`0.823`, total=`442.8ms` (p50 `442.3`, p95 `500.4`), avg_fps=`2.26`
  - `video4.mp4` (720x1280, rotated 90°): lanes/f=`0.07`, `>=1=6.7%`, `>=2=0.0%`, mean_conf=`0.594`, total=`465.0ms` (p50 `459.4`, p95 `531.6`), avg_fps=`2.15`
  - `video5.mp4` (1280x720): lanes/f=`1.93`, `>=1=80.0%`, `>=2=66.7%`, mean_conf=`0.813`, total=`742.8ms` (p50 `539.9`, p95 `1167.0`), avg_fps=`1.35`
- Day 6 `m2-demo` headless smoke check (`video5.mp4`, `--backend ufld --deterministic --max-frames 5`): `avg_fps=2.51`, `lanes/frame=0.00`, `ufld_total mean=398.66ms p50=402.29ms p95=429.07ms` (pre=`19.67ms`, infer=`378.45ms`, post=`0.50ms`).
- Day 4 weights: `models/yolov8n.pt` downloaded once via Ultralytics (`6,549,796` bytes, 80 COCO class names; gitignored).
- Day 4 M1 benchmark (`docs/BENCHMARK.md`, `video3.mp4` 1280x720, 30 frames, CPU, `conf=0.40`, `iou=0.50`, `ultralytics 8.4.249`, `torch 2.16.0+cpu`):
  - `imgsz=480 far_roi=off`: 15.51 FPS, mean=64.47 ms, p50=66.15 ms, p95=74.02 ms, dets/frame=2.13
  - `imgsz=480 far_roi=on`:  9.90 FPS, mean=101.00 ms, p50=100.56 ms, p95=117.44 ms, dets/frame=2.20
  - `imgsz=640 far_roi=off`: 12.59 FPS, mean=79.41 ms, p50=76.64 ms, p95=91.03 ms, dets/frame=2.20
  - `imgsz=640 far_roi=on`:  5.48 FPS, mean=182.38 ms, p50=169.11 ms, p95=265.12 ms, dets/frame=2.23
  - `imgsz=960 far_roi=off`: 5.58 FPS, mean=179.13 ms, p50=176.82 ms, p95=201.81 ms, dets/frame=1.53
  - `imgsz=960 far_roi=on`:  3.41 FPS, mean=293.00 ms, p50=291.50 ms, p95=343.48 ms, dets/frame=1.57
- Day 4 `m1-demo` headless smoke check (`video3.mp4`, `--deterministic --max-frames 20`): `avg_fps=12.39, dets_total=44, dets_per_frame=2.20, m1_detect mean=80.29 ms p50=77.50 ms p95=89.84 ms`.
- Day 4 `tools/export_onnx.py`: skipped cleanly (`onnx` and `onnxruntime` not installed in `.venv`).
- Day 5 `m1-run` headless checks (`--deterministic --max-frames 60`, `conf=0.40`, `use_low_conf=False`, CPU):
  - `data/raw/video3.mp4` (1280x720, 60 frames, `0.98 s`): `unique_tracks=11`, `avg_fps=13.21`, `dets_per_frame=1.77`, `m1_total mean=84.25 ms p50=73.63 ms p95=105.13 ms`; `m1_stats.py`: `tracks/min=670.34`, `active_span mean=14.00 max=48`, `hits mean=9.64`, `very_short(<=5)=6/11 (54.5%)`.
  - `data/raw/video1.mp4` (848x478, 60 frames, `1.06 s`): `unique_tracks=2`, `avg_fps=15.89`, `dets_per_frame=0.08`, `m1_total mean=62.30 ms p50=60.15 ms p95=72.78 ms`; `m1_stats.py`: `tracks/min=113.39`, `active_span mean=2.50 max=3`, `hits mean=2.50`, `very_short(<=5)=2/2 (100.0%)`.
- Day 3 `output-test` (loopback, headless, `pyserial 3.5`):
  - `--sequence G,R,W --hold 1 --headless`: `sent=31 acks=31 invalid_replies=0 send_failures=0 errors=0 rtt_ms(min/mean/p95)=0.07/0.14/0.27`, `sim_led=WHITE timed_out=True` (already WHITE before timeout).
  - `--sequence R,G --hold 0.3 --headless`: `sent=7 acks=7 invalid_replies=0 send_failures=0 errors=0 rtt_ms(min/mean/p95)=0.11/0.20/0.36`, `sim_led=WHITE timed_out=True reverted_at_ms=443.90`.

## Known issues
- `.venv` uses Python 3.13.3; spec requests Python 3.10–3.12 (`sova doctor` reports `WARN`).
- Live camera capture (`--source 0`) and interactive OpenCV GUI (`--show` / virtual LED window) were not visually verified in this environment (no camera detected; ran `--headless`).
- Real ESP32 serial hardware (`--transport serial`) was not verified (Day 14 firmware/hardware pending).
- `data/raw/` contains `video1.mp4`..`video5.mp4` and a large zip; verify clip metadata/height notes before Day 16.
- `onnx`, `onnxruntime`, and `onnxslim` are not installed in `.venv`, so `tools/export_onnx.py` skips export and CPU comparison.
- `m1-demo --show` and `m1-run --show` interactive OpenCV GUIs were not visually verified in this session (ran headless `--deterministic`).
- Track-ID stability on real clips by eye (`m1-run --show`) and real ID-switch rates (need Day 16 ground truth) were not measured.
- `m2-demo --show` interactive OpenCV GUI was not visually verified in this session (ran headless `--deterministic`; 18 annotated screenshots inspected in `docs/figures/m2_ufld/`).
- UFLD-v2 alone runs at `1.35–2.35 FPS` (`426–743 ms/frame`) on this CPU-only laptop, far below the proposed 10 FPS / 300 ms p95 target; night/dusk/rain/glare clips are not present in `data/raw/` (not tested).
- All current `data/raw/` clips have heavy motorcycle mirror/helmet/arm occlusion, and `video4.mp4` (`720x1280`) is rotated 90° sideways; UFLD-v2 produces overconfident false positives (`~0.80` exist prob) on rider/vehicle edges.
- `onnxruntime` is not installed in `.venv`, so the optional UFLD-v2 ONNX Runtime path was not runtime-tested.
- Day 7 HSV bilateral ridge eliminated dark helmet/foliage/shadow false positives and ~2.5× accelerated classical (`~50 FPS`, `0.96x` real-time on 60 FPS video); however, current `data/raw/video1..5.mp4` clips are single-lane rural roads with heavy motorcycle mirror/helmet/arm occlusion covering 25–45% of the frame, so most frames lack 2 real painted road boundaries (and short mirror reflections can still occasionally trigger a line). Unobstructed windshield/dash clips are needed for real-road lane evaluation.
- `ufld_v2` CPU inference still takes ~`380–520 ms/frame` (~`2 FPS`); with 1x frame-skipping it stays at real-time playback speed but updates visually ~2 times/sec (use `--backend classical` for smooth ~50 FPS display on this laptop).
- Day 7 `m2-demo --backend auto --show` interactive OpenCV GUI was not visually verified in this session (ran headless `--deterministic`; checked saved screenshots in `logs/`).
- Day 8 interactive GUI windows (`calibrate extrinsics`, `calibrate validate`) were not visually verified because no chessboard photos or marker clips exist yet; non-interactive/synthetic unit tests passed.
- Day 9 `tools/m3_preview.py --show` interactive OpenCV GUI was not visually verified in this session (ran headless `--deterministic` and inspected saved PNG `logs/m3_day9_road1_preview.png`).
- Day 9 preview ran against the user's `source=nominal_hfov` `configs/calibration.yaml` (lower accuracy, not chessboard-calibrated); distance accuracy against real ground markers is still unmeasured. Also on `road1.mp4`, YOLOv8n detects the ego vehicle's hood as a vehicle (`#3`), and the divided-highway right lane is labeled `OPPOSITE` under the undivided two-way `traffic_side: left` assumption.
- Day 10 `m3-demo --show` interactive OpenCV GUI was not visually verified in this session (ran headless `--deterministic` and inspected saved PNG `logs/m3_day10_road1_demo.png`). Real GPS serial hardware (`NMEAEgoSpeed`) was not verified (unit-tested with synthetic NMEA sentences and absent-port guard). Real-road TTC accuracy against ground truth is unmeasured (only synthetic pinhole 150 m @ -15 m/s scenario tested).
- Day 13 `sova run --output virtual --show` interactive OpenCV GUI windows (HUD + virtual LED) were not visually verified in this session (ran headless `--profile`). Proposed speed targets (`>= 10 FPS`, `< 300 ms p95`) are **NOT MET** with default `auto` (`hybrid`) on this CPU-only i3-1115G4 due to YOLOv8n + UFLD-v2 PyTorch CPU thread contention (live `auto` dropped all frames > `m4.stale_s=0.300 s`, keeping fail-safe `WHITE`; deterministic `auto` ran `4.47 FPS / p95=1084 ms`; live `classical` hit `8.93 FPS / p95=206 ms`). Defer tuning/ONNX/thread pinning to Day 18.

## BLOCKERS (needs a human)
- Day 8 real calibration data missing: `data/calib/` contains no 9×6 chessboard photos, camera height/lateral offset measurements, or 10–50 m ground-marker video clip. Real RMS reprojection error and real marker validation errors are **not measured yet** (`configs/calibration.yaml` intentionally not fabricated).

## Next-day first steps
- Day 8 (human): capture 20+ chessboard photos (9×6 inner corners) into `data/calib/chessboard/`, measure `h_cam_m` and `lateral_offset_m`, record a flat straight road clip with markers at 10–50 m, then run `calibrate intrinsics`, `calibrate extrinsics`, `calibrate validate`, and `calibrate overlay` to replace the nominal-HFOV `configs/calibration.yaml` with a real chessboard calibration.
- Day 13 (recommended next): run the Part D **Audit prompt** in a fresh conversation (ideally a different model) against `src/sova` and `firmware/`.
- Day 14: ESP32 firmware (`firmware/sova_esp32/sova_esp32.ino`), `docs/HARDWARE.md` wiring guide, `SerialTransport` DTR/RTS non-reset open, and `python -m sova hw-test --port auto`. Confirm real `m4.truck_length_m` measurement in `configs/default.yaml`.

## Command cheat sheet
python -m sova doctor
python -m sova record --source 0 --out data/raw/test_cam
python -m sova replay data/raw/test_cam.mp4 --show
python -m sova output-test --transport loopback --sequence G,R,W --hold 1
python -m sova m1-demo --source data/raw/video3.mp4 --show
python -m sova m1-run data/raw/video3.mp4 --out logs/m1_video3.jsonl --show
python -m sova m2-demo --source data/raw/video5.mp4 --backend auto --show
python -m sova m2-demo --source data/raw/video5.mp4 --backend classical --show
python -m sova calibrate intrinsics --images "data/calib/chessboard/*.jpg" --board 9x6 --square-mm 25
python -m sova calibrate extrinsics --video data/raw/road1.mp4 --mode horizon
python -m sova calibrate validate --video data/raw/<markers>.mp4 --markers 10,20,30,40,50
python -m sova calibrate overlay --source data/raw/road1.mp4 --allow-nominal --out docs/figures/calib
python tools/m3_preview.py --source data/raw/road1.mp4 --show
python -m sova m3-demo --source data/raw/road1.mp4 --show
python -m sova sim-run tests/scenarios/oncoming_approach.yaml --plot
python -m sova run --source data/raw/road1.mp4 --output virtual --show --profile
python -m sova run --source data/raw/road1.mp4 --backend classical --output virtual --profile
python -m pytest tests/test_m4_rules.py -q
python tools/m1_stats.py logs/m1_video3.jsonl
python tools/benchmark_io.py
python tools/benchmark_m1.py --video data/raw/video3.mp4 --max-frames 30
python tools/export_onnx.py
python -m pytest -q
