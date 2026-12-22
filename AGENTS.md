# SOVA: Safe Overtake Vision Assistant (agent rules)

## What this is
B.Tech final-year driver-assistance prototype (College of Engineering Adoor). A forward-facing camera on a heavy vehicle (truck or bus) watches the road ahead. Software decides whether overtaking looks SAFE, UNSAFE or UNCERTAIN for the FOLLOWING driver. An ESP32 shows GREEN, RED or WHITE on a rear LED. The system never controls any vehicle.
Traffic drives on the LEFT (India), so the opposing lane is to the RIGHT of the ego lane. Config key: traffic_side: left.

## Safety rules (never break these)
1. Never output GREEN on missing, stale, invalid or low-confidence evidence. Default and fallback = UNCERTAIN (WHITE).
2. Any exception, timeout, lost link, or startup state = UNCERTAIN / WHITE.
3. SAFE is a recommendation, never a guarantee. UI text must not claim it is safe to overtake.
4. Never invent results, metrics, benchmarks, URLs or API names. If you cannot verify something, say so. Quote numbers only from runs you executed.

## Architecture
Camera -> FramePacket -> M1 Vehicle Perception and Tracking (YOLOv8n + ByteTrack) AND, in parallel, M2 Lane and Road Understanding (UFLD-v2 CULane ResNet-18, classical fallback) -> M3 Spatial and Motion Estimation (calibration, ground-plane distance, Kalman filter, relative speed, TTC) -> M4 Overtaking Decision (rules + FSM + hysteresis) -> M5 Driver Output (UART -> ESP32 -> LED).
M1 and M2 never depend on each other.

## Conventions
- Python 3.10 to 3.12, type hints everywhere. Firmware: Arduino C++ for ESP32.
- Data types come only from src/sova/types.py and are specified in docs/INTERFACES.md. Changing a contract means updating INTERFACES.md, types.py and tests in the same commit.
- Units: metres, seconds, m/s, pixels. Image origin top-left. Time = float seconds on a monotonic clock.
- Sign convention: v_rel = (d_t - d_{t-dt}) / dt. NEGATIVE means closing. TTC = -d / v_rel only when v_rel < -eps.
- Every tunable number lives in configs/*.yaml; a new key is added to configs/default.yaml and docs/INTERFACES.md section 5 together. No magic numbers in code.
- Cross-platform: pathlib, no bash-only scripts. Everything runs as: python -m sova <command>.
- Each module is a package with module.py as its public entry. Modules import each other only through types.py.
- M5 UART frames (`$SOVA,<seq>,<code>*<CS>\n` / `$ACK,<seq>,<code>*<CS>\n`) are verified strictly against `tests/golden/protocol_vectors.json`; Day 14 ESP32 firmware must reuse the same vectors.
- M1 feeds filtered detections directly into Ultralytics `BYTETracker` (not `model.track()`); `configs/bytetrack.yaml` defaults are overridden by `config.m1.conf` and `config.m1.tracker`.
- M2 UFLD-v2 inference-only code is vendored in `third_party/ufld_v2/` (see `SOURCE.md`); all crop/resize and Direct-ROI coordinate mapping goes through `to_original_coords()` in `src/sova/m2_lane/ufld_backend.py`. Public entry is `LaneUnderstanding` (`src/sova/m2_lane/module.py`) with `ufld | classical | hybrid | auto` selection (`auto` -> `hybrid` using strided UFLD-v2 Direct ROI + HSV bilateral pavement-flank ridge classical markings + integrated Lab road-edge fallback in `road_edge.py` with saturation seed guard, falling back permanently to `classical` on failure). Geometry (`geometry.py`) applies `loc_prob` gating, zigzag/RANSAC/slope/curvature/duplicate/crossing filters, `traffic_side`-aware roles, hold-and-decay, and synthetic corridor fallback (`synthetic=True`, capped at `m2.synthetic.max_conf`). Non-deterministic `m2-demo` uses `FileSource.skip_to_frame()` for 1x wall-clock speed (`--speed`). Raw UFLD-v2 existence probabilities (~0.8) can fire on occlusions (helmet/shirt/mirror/vehicles), so `lane_conf` blends count, fit residual, and temporal stability, and unobstructed camera clips are required for reliable road evaluation.
- M3 calibration (`src/sova/m3_spatial/calibration.py`, `ground_plane.py`, `calib_cli.py`) stores `CameraModel` in `configs/calibration.yaml` (pitch > 0 = tilted down, roll assumed 0, `horizon_y = cy - fy * tan(pitch_rad)`, resolution-locked). `pixel_to_ground()` undistorts individual points via `cv2.undistortPoints` (never whole frames); `ground_to_pixel()` uses `cv2.projectPoints`. M2 stays decoupled from M3 via `ego_ref_provider` wired from `cli.py` (falling back to camera centre when calibration is missing or mismatched). `source != "chessboard"` (e.g. `--nominal-hfov`) is always flagged lower-accuracy.
- M3 Day 9 (`src/sova/m3_spatial/association.py`, `distance.py`, `direction.py`, `overlay.py`, `tools/m3_preview.py`) associates tracks via `cv2.pointPolygonTest` on valid M2 regions with `traffic_side`-aware lateral-band fallback (`'lane_fallback'`) and `lane_role_min_frames` hysteresis. Distance fuses only two camera cues (ground plane + class-width size **prior**, disabled when box touches frame edge); disagreement beyond `m3.dist_consistency_tol` flags `'dist_inconsistent'`, lowers `est_conf`, and reports the smaller distance for safety; missing calibration / resolution mismatch / above horizon always yields `dist_m=None`. Direction requires `min_track_hits` and separates `EGO_AHEAD`/`ADJACENT_SAME` (closing -> `SAME_DIR`, never `ONCOMING`) from `OPPOSITE` (closing -> `ONCOMING`).
- M3 Day 10 (`src/sova/m3_spatial/kalman.py`, `motion.py`, `ego_speed.py`, `module.py`) finishes M3 with public entry `SpatialEstimation.process(packet, m1, m2) -> M3Output` and CLI `python -m sova m3-demo`. Uses a NumPy-only 2-state `[d, v]` constant-velocity Kalman filter (`m3.kf.*` incl. NIS outlier gating, Joseph update, lost/jump reset), `v_rel_mps` (negative = closing) + finite-difference cross-check, TTC (`-d / v_rel` only when `v_rel < -eps_v_closing_mps`, never negative/Inf, first-order sigma), monotonic `est_conf` (`m3.confidence.*`, occlusion flag), `SceneSummary` (`recent_oncoming_lost` tracks confirmed `ONCOMING`/`OPPOSITE` losses for `recent_lost_window_s`), and `EgoSpeed` providers (`ManualEgoSpeed`, `FileEgoSpeed`, guarded `NMEAEgoSpeed`, `NullEgoSpeed`). `image_quality` stays `1.0` until Day 18.
- M4 Day 11 (`src/sova/m4_decision/reasons.py`, `confidence.py`, `risk.py`, `rules.py`) implements pure overtaking-gap math (`T_total`, `d_required`, `delta_v_mps` ASSUMED, `v_close_eff = max(measured_closing, ego_speed)`), parameter-free squashed max-ratio `risk` in `[0, 1]`, weakest-link `min` `confidence`, and safety-first rule tiers (1: module/stale/calib/ego -> `UNCERTAIN`; 2: confirmed hazard -> `UNSAFE` even at low confidence; 3: `recent_oncoming_lost`/lane unreliable/unconfirmed or unresolved obstacle/low conf/range insufficient -> `UNCERTAIN`; 4: `CLEAR` -> `SAFE` recommendation). Missing `lane_conf` fails safe to `UNCERTAIN`. Checks ALL active `EGO_AHEAD` vehicles and `OPPOSITE` `{ONCOMING, STATIONARY, UNKNOWN}`. No FSM/hysteresis yet (Day 12).

## Working agreement
- Session start: read docs/PROJECT_STATE.md and docs/INTERFACES.md. Work only on the scope of the day's prompt.
- Before using a library, verify its real API (read installed source, pip show, --help). Do not guess.
- Write pytest tests with the code. No network in tests. Skip, do not fail, when a model file is missing.
- Do not refactor other modules. If an earlier defect blocks you, fix it minimally and log it under Decisions in PROJECT_STATE.md.
- Do not install system-wide, delete user files, or commit data, models or secrets.
- If blocked (download fails, hardware needed, unclear requirement): STOP, write it under BLOCKERS in PROJECT_STATE.md and ask me. Do not work around it silently.
- Session end: run pytest, review and update AGENTS.md, docs/PROJECT_STATE.md and docs/INTERFACES.md, git commit and tag, then a summary of at most 10 lines that includes anything that failed or was not verified.
