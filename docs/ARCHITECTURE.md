# SOVA Architecture Notes

This document records key implementation decisions made across SOVA modules.

## M1: Vehicle Perception and Tracking (YOLOv8n + ByteTrack)

### ByteTrack Integration Choice (Day 5)

SOVA uses **Ultralytics `BYTETracker`** (`ultralytics 8.4.249`,
`ultralytics.trackers.byte_tracker.BYTETracker`) fed directly with our filtered
`list[Detection]` objects via a lightweight NumPy-backed adapter
(`xywh`, `conf`, `cls`, `__len__`, `__getitem__`), rather than calling
`model.track()`.

**Reasons for this choice:**
- Keeps confidence filtering (`config.m1.conf`, default `0.40`) under SOVA's control.
- Preserves the optional far-ROI upscale + class-aware NMS pass from
  `VehicleDetector.detect()` before association.
- Keeps detection (`detector.py`) and tracking (`tracker.py`) cleanly separated
  and independently unit-testable with synthetic boxes and no model weights.
- Avoids coupling SOVA to Ultralytics' predictor/mode wrapper state.

**Installed Ultralytics `bytetrack.yaml` defaults (`8.4.249`):**
- `tracker_type: bytetrack`
- `track_high_thresh: 0.25`
- `track_low_thresh: 0.1`
- `new_track_thresh: 0.25`
- `track_buffer: 30`
- `match_thresh: 0.8`
- `fuse_score: True`

These defaults are copied into `configs/bytetrack.yaml` and overridden at runtime:
- `track_buffer` <- `config.m1.tracker.track_buffer`
- `match_thresh` <- `config.m1.tracker.match_thresh`
- `track_high_thresh`, `new_track_thresh` <- `config.m1.conf`

### Low-Confidence Second-Stage Association

- Default (`config.m1.tracker.use_low_conf: false`): detections below
  `config.m1.conf` (default `0.40`) are discarded **before** entering
  `BYTETracker.update()`. This matches the Phase 1 report design.
- Experimental (`config.m1.tracker.use_low_conf: true`, Day 17):
  `VehiclePerception` lowers the detector threshold to
  `min(track_low_thresh, config.m1.conf)` so ByteTrack's second association
  stage can recover tracks using low-confidence boxes in
  `(track_low_thresh, config.m1.conf)`.

### Track States, History, and Lost-Track Window

- `bottom_center = ((x1 + x2) / 2, y2)` in original-frame pixels.
- `history` is a bounded `deque(maxlen=config.m1.history_len)` storing real
  observed `(t, x, y)` points oldest-first (lost frames do not append
  predicted points).
- `state` is `tentative` while `hits < config.m3.min_track_hits`, `confirmed`
  once `hits >= config.m3.min_track_hits`, and `lost` when unmatched.
- Activated tracks that become unmatched remain in the output with
  `state=lost` only while `(packet.t - last_seen_t) <= config.m3.recent_lost_window_s`,
  allowing M3 to detect a vanished oncoming vehicle instead of treating the
  lane as clear.
- Any exception inside `VehiclePerception.process()` returns an `M1Output` with
  `ok=False` and empty `tracks`, never raising.

## M2: Lane and Road Understanding (UFLD-v2 + Classical Fallback)

### Backends and Runtime Fallback (Day 7)

`LaneUnderstanding` (`src/sova/m2_lane/module.py`) is the public M2 entry point
and supports `config.m2.backend` values:
- `ufld`: runs `UFLDv2Backend` only (with Direct ROI when `m2.ufld_roi.enabled`);
  init or runtime failures yield `ok=False`.
- `classical`: runs `ClassicalLaneBackend` (HSV bilateral ridge) plus integrated
  CIE-Lab road-edge detection (`src/sova/m2_lane/road_edge.py`) when fewer than
  2 painted markings are found.
- `hybrid`: runs strided `UFLDv2Backend` Direct ROI every
  `config.m2.hybrid.ufld_stride` frames (default `3`), holding smooth UFLD
  geometry on intermediate frames (eliminating flicker) and falling back to
  classical markings + road edges when UFLD has no fresh valid 2-lane result.
  Interactive (non-deterministic) `m2-demo` runs UFLD-v2 inside a single-slot
  daemon background thread (`AsyncUFLDWorker`) so display playback stays smooth
  at ~`34 FPS` (`p95 = 41.78 ms`) with zero 500 ms stalls.
- `auto`: selects `hybrid` if UFLD-v2 weights load, else falls back to
  `classical`. If `UFLDv2Backend.detect()` raises at runtime in `auto`/`hybrid`
  mode, M2 logs a warning, switches permanently to `classical` for the rest of
  the session, and processes the current frame with classical + road edges.

### Road-Surface Validation (`is_ego_region_road_like` in `geometry.py`)

Before accepting any candidate `EGO` polygon (from UFLD, classical markings, or
road edges), M2 samples HSV saturation and brightness inside the polygon:
- rejects if `mean(S) > m2.geometry.ego_max_mean_sat` (`65.0`; catches coloured
  shirts/grass — e.g. `video2 f=3572` blue shirt has `S=132.0` vs asphalt `~40–42`),
- rejects if `frac(V < 50) > m2.geometry.ego_max_dark_frac` (`0.45`; catches dark
  helmet/dashboard occlusion).
Rejected candidates fall back cleanly to the synthetic corridor (`synthetic=True`,
`lane_conf <= m2.synthetic.max_conf`).

`detect_road_edges()` (`src/sova/m2_lane/road_edge.py`, adapted from
`amalh918/SOVA.git`) segments the drivable asphalt component from a lower-center
CIE-Lab seed patch with an added **HSV saturation seed guard**
(`seed_max_mean_sat=55.0`) so strongly coloured foreground occlusions (e.g. a
rider's blue shirt) are rejected. Road-edge-only confidence is capped at
`m2.road_edge.max_conf=0.45` (`< m2.lane_conf_min=0.50`).

`DirectROITransform` in `to_original_coords(..., roi=...)` maps points from a
road-band ROI resized directly to `(1600, 320)` back to original camera pixels,
avoiding sky/mirror/hood waste and greatly improving accuracy over full-frame
inference (`docs/M2_REF_BENCHMARK.md`).

`ClassicalLaneBackend` (`src/sova/m2_lane/classical_backend.py`) resizes
frames to `config.m2.classical.proc_width` (640 px default), computes a
multi-scale **HSV bilateral pavement-flank ridge** (`min(V - V_left, V - V_right)`
only where both flanks have low HSV saturation `<= flank_max_sat`), builds
white/yellow marking masks, suppresses dense textured clutter
(`density_max_frac`), masks with a trapezoidal ROI, runs `cv2.HoughLinesP`,
filters by slope, clusters by same sign + `x_ref` + slope ratio, checks
straight-line residual, and scales coordinates back to original pixels. This
eliminates dark step edges (helmets, mirror rims, shadows) and avoids the HLS
high-lightness saturation blow-up on bright white paint. `lines` is reshaped
with `np.asarray(lines).reshape(-1, 4)` for OpenCV 4.x/5.x compatibility.

### Geometry, Regions, Roles, and Fallback (`src/sova/m2_lane/geometry.py`)

- Each raw polyline is filtered (`min_points`, `min_y_span_frac`), fit with a
  normalized quadratic `x = a*y^2 + b*y + c` using deterministic RANSAC
  (`ransac_iters`, `ransac_inlier_px=8.0`, `ransac_min_inlier_frac=0.70`),
  checked for inlier residual (`max_raw_residual_px`), near-horizontal chord
  rejection (`min_abs_slope`), and excessive curvature (`max_chord_dev_frac`),
  refit on inliers, and resampled to `resample_points`.
- Overlapping duplicate lanes (`mean_sep < dup_merge_px`) and boundaries that
  cross in `[cross_check_top_frac * (H - 1), H - 1]` are suppressed by quality
  score (`conf * y_span / (1 + residual_px)`), then sorted left-to-right at
  `ref_row_frac * (H - 1)`.
- Adjacent boundaries form clipped polygons (`min_region_width_px`). The region
  containing `ego_ref_x_bottom` (camera centre `(W - 1) / 2` until Day 8
  supplies calibrated forward-path x) is `EGO`.
  - With `traffic_side: left`: right of `EGO` is `OPPOSITE`, left is
    `ADJACENT_SAME`.
  - With `traffic_side: right`: left of `EGO` is `OPPOSITE`, right is
    `ADJACENT_SAME`.
  - All other regions (or all regions if `ego_ref_x_bottom` lies outside every
    detected strip) are `UNKNOWN`.
- Temporal smoothing applies exponential moving average (`ema_alpha`) to the
  polynomial coefficients when boundary count matches and mean shift at
  `ref_row_frac` is within `scene_change_px`; larger shifts or count changes
  reset the smoother immediately.
- When fewer than 2 usable boundaries are detected, the last good lanes are
  held for up to `config.m2.hold_frames` frames with confidence decayed by
  `hold_decay ** age_frames`. Once hold expires (or no history exists), M2
  synthesizes a virtual ego trapezoid (`synthetic=True`) around
  `ego_ref_x_bottom` with `lane_conf <= config.m2.synthetic.max_conf`.

### `lane_conf` Formula

All components are normalized to `[0, 1]` and combined by weighted average
(`config.m2.confidence`):

```text
c_exist     = clip(mean_exist_conf, 0, 1)
c_count     = clip(n_boundaries / target_boundaries, 0, 1)
c_residual  = exp(-max(0, mean_residual_px) / residual_scale_px)
c_stability = 0.5                                           if no prior frame
              exp(-max(0, mean_shift_px) / stability_scale_px)  otherwise

base_conf   = (w_exist*c_exist + w_count*c_count
               + w_residual*c_residual + w_stability*c_stability) / w_sum
lane_conf   = base_conf * (hold_decay ** max(0, hold_age))
```

If `synthetic=True` or `n_boundaries < 2`, `lane_conf` is additionally capped
at `config.m2.synthetic.max_conf` (default `0.20`). The formula is monotonic:
lower existence confidence, fewer boundaries, larger fit residual, larger
temporal shift, or older hold age never increases `lane_conf`.

### `run_every_n` and Exception Safety

- When `config.m2.run_every_n > 1`, intermediate frames reuse the last valid
  `M2Output` with `age_frames` incremented by 1 and `latency_ms=0.0`.
- Any uncaught exception in `LaneUnderstanding.process()` is logged and returns
  `M2Output` with `ok=False`, `synthetic=True`, `lane_conf=0.0`, empty
  boundaries/regions, never raising.

### Observed Limitation (Day 7)

On the current motorcycle-mounted `data/raw/video3.mp4` and `video5.mp4` clips,
the right half of the frame is occluded by a helmet/visor and the bottom-left
contains a mirror. `ClassicalLaneBackend` locks onto those high-contrast edges,
so unobstructed recordings are needed before relying on `lane_conf` on real
roads.

## M3: Spatial and Motion Estimation

### Association, Dual-Cue Distance Fusion, and Direction (Day 9)

- **Lane association (`src/sova/m3_spatial/association.py`)**: tests each track's
  `bottom_center` against M2 `LaneRegion` polygons via `cv2.pointPolygonTest`
  when M2 is valid (`ok=True`, `not synthetic`, `lane_conf >= m2.lane_conf_min`).
  When M2 is unavailable, synthetic, or low-confidence, it falls back to
  ground-plane lateral bands around `X = 0` using `m3.lane_width_m`,
  `m3.off_road_half_width_lanes`, and `traffic_side` (flag `'lane_fallback'`).
  With `traffic_side: left`, `X > lane_width_m / 2` maps to `OPPOSITE`; with
  `traffic_side: right`, `X < -lane_width_m / 2` maps to `OPPOSITE`. Role
  transitions per `track_id` require `m3.lane_role_min_frames` consecutive
  consistent frames (hysteresis).
- **Dual-cue distance estimation (`src/sova/m3_spatial/distance.py`)**:
  - **(a) Ground-plane cue**: projects `bottom_center` via Day 8
    `pixel_to_ground()` and computes first-order `sigma_Z` via
    `distance_uncertainty(..., m3.pixel_sigma_px)`.
  - **(b) Size-prior cue**: computes `Z = fx * W_class / w_px` using
    `m3.class_width_m`. **These class widths are PRIORS, not measured ground
    truths.** The estimator is disabled whenever the bounding box touches any
    frame edge within `m3.edge_margin_px` (flag `'box_truncated'`). Uncertainty
    combines `m3.size_prior_rel_sigma` (default 15%) and pixel-width jitter
    `m3.bbox_width_sigma_px / w_px` in quadrature.
- **What "fusion" means here**: this system fuses **two monocular camera
  cues combined (ground-plane geometry + class-width size prior) and nothing
  more** — there is no radar, LiDAR, or stereo depth sensor.
  - Missing calibration, image-size mismatch, or `bottom_center` at/above the
    horizon strictly returns `dist_m = None` with flag `'no_calibration'`,
    `'calib_size_mismatch'`, or `'above_horizon'`.
  - When only the ground-plane cue is valid, it is returned directly.
  - When both cues are valid and agree within `m3.dist_consistency_tol`
    (symmetric relative difference `|Z_gp - Z_sz| / ((Z_gp + Z_sz) / 2)`), M3
    computes their inverse-variance weighted average and combined sigma
    (`source="fused"`).
  - When they disagree beyond `m3.dist_consistency_tol`, M3 adds flag
    `'dist_inconsistent'`, scales confidence by `m3.inconsistent_conf_scale`,
    and reports the **SMALLER** distance for safety (`source="fused_conservative"`).
- **Direction classification (`src/sova/m3_spatial/direction.py`)**: uses a
  rolling window (`m3.direction_window_frames`) of `(t, dist_m, bbox_scale)` to
  compute the linear distance trend `dd/dt` (negative = closing) and fractional
  bbox scale growth rate. Requires at least `m3.min_track_hits` observations
  spanning `m3.direction_min_span_s`, else returns `UNKNOWN`. Lane role separates
  traffic: a closing vehicle in `EGO_AHEAD` or `ADJACENT_SAME` (a slower vehicle
  the truck is catching up to) is classified as `SAME_DIR`, **never**
  `ONCOMING`. Only a closing, non-shrinking vehicle in `OPPOSITE` is classified
  as `ONCOMING`. Strongly contradictory distance vs bbox-size trends return
  `UNKNOWN` (`'dir_cue_conflict'`).
- **Day 9 boundary**: `dist_filtered_m`, `v_rel_mps`, and `ttc_s` were left
  `None` (`ttc_valid=False`) until Day 10 added Kalman filtering and TTC.

### Temporal Filtering, Relative Speed, TTC, `est_conf`, Scene Summary, and Ego Speed (Day 10)

- **Kalman filter (`src/sova/m3_spatial/kalman.py`)**: NumPy-only 2-state
  constant-velocity filter per `track_id`, `x = [d, v]^T` (`d` in m, `v` in
  m/s, negative = closing), with variable `dt` from monotonic timestamps.
  Process noise uses acceleration std dev `m3.kf.q_acc`; measurement noise
  uses `(sigma_m * m3.kf.r_scale)^2`. Innovation gating compares NIS
  `y^2 / S` against `m3.kf.gate_chi2` and counts rejections. Updates use the
  Joseph covariance form. A filter resets when lost longer than
  `m3.kf.reset_lost_frames` frames, or after `m3.kf.reset_max_rejects`
  consecutive rejections (or 2 consecutive rejections with
  `|y| >= m3.kf.reset_jump_m`). Lost tracks coast via `predict()` without
  assimilating stale boxes.
- **Motion and TTC (`src/sova/m3_spatial/motion.py`)**: `v_rel_mps` comes from
  the Kalman filter state (once at least 2 updates exist), cross-checked with
  a rolling finite-difference estimate `(d_t - d_{t-dt}) / dt` over
  `m3.motion_fd_window_s`. Following the project sign convention,
  `TTC = -d / v_rel` is computed **only** when `d > 0`, `v_rel` is finite, and
  `v_rel < -m3.eps_v_closing_mps`; otherwise `ttc_s = None` and
  `ttc_valid = False` (never negative or infinite). Uncertainty is propagated
  to first order from the filter covariance `P`:

```text
var_TTC = var_d / v^2 + d^2 * var_v / v^4 - 2 * d * cov_dv / v^3
```

- **Per-vehicle `est_conf` Formula (`compute_est_conf` in `module.py`)**:
  returns `0.0` if `not calib_ok` or `dist_m is None`. Otherwise, all terms
  live in `[0, 1]` and are configured under `m3.confidence`:

```text
c_det   = clip(track.conf, 0, 1)
c_track = 0.5 * (clip(hits / min_hits_full, 0, 1) + clip(age / min_age_full, 0, 1))
c_innov = 0.5                                                     if no NIS yet
          exp(-max(0, last_nis) / innov_nis_scale)                otherwise
        * max(0, 1 - reject_penalty * consecutive_rejects)
c_sigma = exp(-max(0, sigma_m / max(dist_m, 1e-3)) / rel_sigma_scale)
c_role  = clip(role_stable_count / role_stable_full, 0, 1)

base    = (w_det*c_det + w_track*c_track + w_innov*c_innov
           + w_sigma*c_sigma + w_role*c_role) / w_sum

est_conf = base
         * (inconsistent_conf_scale if 'dist_inconsistent' in flags else 1)
         * (lane_fallback_conf_scale if 'lane_fallback' in flags else 1)
         * (truncated_conf_scale if 'box_truncated' in flags else 1)
         * (occlusion_conf_scale if 'occluded' in flags else 1)
```

  Occlusion is flagged (`'occluded'`) when a non-lost box is overlapped by a
  strictly larger non-lost box by at least `m3.occlusion_iou_thresh` of its
  own area. Every term is monotonic: degrading any single input never
  increases `est_conf`.
- **Scene summary (`SpatialEstimation.process` in `module.py`)**: computes
  `nearest_oncoming` (active `OPPOSITE` + `ONCOMING`), `lead_ahead` (active
  `EGO_AHEAD`), `n_oncoming`, and `recent_oncoming_lost`. The latter remains
  `True` for `m3.recent_lost_window_s` whenever a previously confirmed
  `ONCOMING` or `OPPOSITE` track becomes `lost` or disappears, preventing a
  vanished hazard from reading as clear.
- **Ego speed (`src/sova/m3_spatial/ego_speed.py`)**: provides
  `ManualEgoSpeed`, `FileEgoSpeed` (CSV), optional `NMEAEgoSpeed` (`$GPRMC` /
  `$GPVTG` with XOR checksum verification, guarded against absent serial/GPS),
  and `NullEgoSpeed`. Any reading older than `m3.ego_speed.stale_s` marks
  `valid = False`.
- **Fault safety (`SpatialEstimation.process`)**: missing/mismatched
  calibration or `m1.ok=False` / `m2.ok=False` returns `ok=True` with
  conservative outputs (`calib_ok=False` when uncalibrated/mismatched,
  `lane_fallback` when M2 is invalid, empty vehicles when M1 fails while still
  preserving `recent_oncoming_lost`). Unexpected exceptions are logged and
  return `ok=False`, never raising. `image_quality` stays `1.0` until Day 18.

## M4: Overtaking Decision — Rule Engine (Day 11)

No finite state machine or hysteresis is included yet (Day 12). All functions in
`src/sova/m4_decision/{reasons,confidence,risk,rules}.py` are pure and
side-effect free.

### M4 math (truck's frame of reference)

Work in the truck's frame of reference moving forward at speed `v_ego`. A
following passenger car of length `L_car` begins behind the truck at following
gap `g_follow`, changes out into the opposing lane, passes the truck of length
`L_truck` plus clearance `g_clear`, and merges back ahead of the truck.

- **Relative longitudinal distance to clear** (in the truck's frame):

```text
L_overtake = L_truck + g_follow + L_car + g_clear
```

- **Overtaking duration** (`compute_t_total`):

```text
T_total = (truck_length_m + follow_gap_m + car_length_m + clear_gap_m)
          / delta_v_mps + lane_change_time_s
```

  **Important assumption:** `delta_v_mps` is an **ASSUMED** speed advantage of
  the following car over the heavy vehicle (`v_car - v_truck`), **not** a
  measured quantity. `lane_change_time_s` accounts for lateral transition time.

- **Required clear opposing distance** (`compute_d_required`):

  While the following car occupies the opposing lane for duration `T_total`, an
  oncoming vehicle closes on the truck at `v_close` (m/s), travelling
  `v_close * T_total` toward the truck. Adding final clearance `g_clear` and
  safety buffer `d_margin_m`:

```text
d_required(v_close) = v_close * T_total + clear_gap_m + d_margin_m
```

- **Closing speed (`v_close`)**:
  - Per oncoming-lane obstacle (`effective_closing_speed`):
    `v_close_eff = max(max(0, -v_rel_mps), v_ego)` (recall SOVA sign
    convention: `v_rel_mps < 0` means closing). If a measured closing speed is
    smaller than our own ego speed, the measurement is treated as erroneous and
    floored conservatively at `v_ego`.
  - When no oncoming-lane obstacle is visible (`assumed_closing_speed`):
    `v_close_assumed = v_ego + assumed_oncoming_kmh / 3.6`, evaluated against
    `d_available = config.m4.perception_range_m`.

- **Default example** (`configs/default.yaml`, placeholder
  `perception_range_m = 100 m`, `truck_length_m = 12 m`, `delta_v_mps = 8 m/s`):
  `T_total = (12 + 8 + 4.5 + 8) / 8 + 2 = 6.0625 s`. At `v_ego = 30 km/h`
  (`8.33 m/s`) and `assumed_oncoming_kmh = 60 km/h` (`16.67 m/s`),
  `v_close_assumed = 25.0 m/s` and `d_required = 179.56 m > 100 m`, so clear
  roads honestly return `UNCERTAIN` (`RANGE_INSUFFICIENT`) until perception
  range is measured on Day 17 and/or low-speed staged tests are run.

### Continuous Risk Score (`src/sova/m4_decision/risk.py`)

For display and logging only (the decision uses the rule tiers below):

```text
r_dist = d_required / d_available
r_ttc  = T_total / ttc_s
r_lead = min_return_gap_m / lead_dist_m
r_max  = max(r_dist, r_ttc, r_lead)
risk   = r_max / (1.0 + r_max)          # [0, 1], r=1 -> 0.5, +inf -> 1.0
```

### Overall Confidence (`src/sova/m4_decision/confidence.py`)

Weakest-link (`min`) over normalized `[0, 1]` factors so any single failing or
degraded input directly lowers overall confidence (zero extra magic weights):

```text
c_modules = 1.0 if (m1_ok and m2_ok and m3.ok) else 0.0
c_calib   = 1.0 if m3.calib_ok else 0.0
c_ego     = 1.0 if ego_speed valid, finite, non-negative, and not stale else 0.0
c_fresh   = 1.0 if now_t is None or 0 <= (now_t - m3.t) <= stale_s else 0.0
c_image   = clip(m3.image_quality, 0, 1)
c_lane    = clip(lane_conf, 0, 1) if (m2_ok and not lane_synthetic and lane_conf is not None) else 0.0
c_est     = min(est_conf of relevant vehicles), or 1.0 if none present

confidence = min(c_modules, c_calib, c_ego, c_fresh, c_image, c_lane, c_est)
```

### Safety-First Rule Priority Order (`evaluate_rules` in `rules.py`)

1. **Tier 1 (`UNCERTAIN`)**: any module `ok=False` (`MODULE_FAILED`), input
   older than `m4.stale_s` (`STALE_INPUT`), `not m3.calib_ok` (`CALIB_INVALID`),
   or invalid/stale ego speed (`EGO_SPEED_INVALID`). Confirmed hazard reasons
   are still appended for explainability.
2. **Tier 2 (`UNSAFE`)**: any hazard supported by a confirmed track
   (`hits >= m3.min_track_hits`): oncoming distance `< d_required`
   (`ONCOMING_TOO_CLOSE`), valid `TTC < k_ttc_safety * T_total`
   (`TTC_TOO_SHORT`), or any active `EGO_AHEAD` vehicle closer than
   `min_return_gap_m` (`LEAD_TOO_CLOSE`). Fires even at low lane/overall
   confidence (a false RED is acceptable; a false GREEN is not).
3. **Tier 3 (`UNCERTAIN`)**: `recent_oncoming_lost` or lost oncoming track
   (`OPPOSITE_LOST_RECENTLY`), missing/synthetic/`< lane_conf_min` lane
   (`LANE_UNRELIABLE`), unconfirmed hazard (`UNCONFIRMED_HAZARD`), missing
   distance or unresolved direction on any oncoming or `EGO_AHEAD` vehicle
   (`UNRESOLVED_OBSTACLE`), `confidence < conf_min` (`LOW_CONFIDENCE`), or
   `d_required > perception_range_m` (`RANGE_INSUFFICIENT`).
4. **Tier 4 (`SAFE`)**: `CLEAR` — recommendation only, never a guarantee.

Active `OPPOSITE` vehicles with `direction` in `{ONCOMING, STATIONARY, UNKNOWN}`
are evaluated as opposing-lane obstacles (`SAME_DIR` receding traffic is
excluded). Every active `EGO_AHEAD` vehicle is checked so an unresolved vehicle
(`dist_m=None`) cannot hide behind a farther vehicle with a known distance.

## Full Pipeline Orchestration and Threading (Day 13)

`src/sova/pipeline/orchestrator.py` (`PipelineOrchestrator`, CLI
`python -m sova run`) connects M1 through M5 using bounded queues, parallel
M1/M2 worker threads, `safe_stage` exception guards, and an independent M5
heartbeat thread:

```text
                       +----------------------+
                       | FrameSource          |
                       | (cam / stream / file)|
                       +----------+-----------+
                                  |
                                  v
                       [ Thread: sova-capture ]
                        reads (FramePacket, t_cap)
                        registers bounded _in_flight
                         /                    \
      _BoundedQueue     /                      \     _BoundedQueue
      (queue_size,     /                        \    (queue_size,
       drop-oldest or v                          v    drop-oldest or
       blocking det) +--------------------+    +--------------------+
                     | Thread: sova-m1    |    | Thread: sova-m2    |
                     | safe_stage("m1")   |    | safe_stage("m2")   |
                     | YOLOv8n + ByteTrack|    | UFLD-v2 / hybrid / |
                     |                    |    | classical          |
                     +---------+----------+    +---------+----------+
                               |                         |
                     _m1_results (bounded)     _m2_results / _m2_latest
                               \                         /
                                +-----------+-----------+
                                            |
                                            v
                             [ Thread: main / coordinator ]
                              - joins M1 & M2 by frame_id
                              - deterministic: waits for both (no drops)
                              - live: drops M1 frames > m4.stale_s;
                                reuses last M2 with age_frames incremented;
                                if age_frames > m2.max_age_frames -> ok=False
                              - safe_stage("m3"): SpatialEstimation
                              - safe_stage("m4"): OvertakingDecision (FSM)
                              - m5.send_decision(m4.final)
                              - EventLogger -> logs/sessions/<ts>/session.jsonl
                              - optional annotated.mp4 (--record-session)
                              - optional OpenCV HUD + VirtualLedDisplay
                                            |
                                            v
                             [ Thread: sova-m5-heartbeat ]
                              (independent @ m5.heartbeat_hz = 10 Hz)
                              - if decision age > m4.stale_s -> sends W (WHITE)
                              - writes $SOVA,<seq>,<code>*<CS>\n
                              - polls $ACK,<seq>,<code>*<CS>\n
                                            |
                                            v
                               UART / Loopback -> ESP32 / ESP32Sim
                               (500 ms timeout -> WHITE)
```

**Fail-safe invariants:**
- M1 and M2 execute concurrently on the same read-only `FramePacket` and never
  depend on each other.
- All queues and `_in_flight` maps are strictly bounded (in deterministic mode,
  `_flight_cond` blocks capture at `max(4, 2 * queue_size)` frames so memory
  stays bounded even on long clips with zero drops).
- Every stage (`m1`, `m2`, `m3`, `m4`) is wrapped in `safe_stage`
  (`src/sova/m4_decision/watchdog.py`), turning any unexpected exception into a
  logged `ok=False` fallback that M4 converts into `UNCERTAIN` (`WHITE`).
- Stalled sources, hung M1, or hung M2 (missing or aged past
  `config.m2.max_age_frames`) cannot produce `GREEN`: M4 outputs `UNCERTAIN`
  and the independent `sova-m5-heartbeat` thread reverts to `WHITE` within
  `config.m4.stale_s`.
- Shutdown (`q`, `Ctrl+C`, or EOF) sets `_stop_event`, closes bounded queues,
  joins worker threads with bounded `1.5 s` timeouts (daemon threads never block
  exit if hung), closes M5 (sending final `WHITE`), M3, M2, video writer, and
  JSONL logger.
