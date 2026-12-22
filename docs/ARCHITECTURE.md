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
- **Day 9 boundary**: `dist_filtered_m`, `v_rel_mps`, and `ttc_s` are left
  `None` (`ttc_valid=False`) until Day 10 adds Kalman filtering and TTC.
  Preliminary `est_conf` scales `track.conf` by `dist_est.conf_scale` and
  `m3.lane_fallback_conf_scale` (and is `0.0` when `dist_m is None`).
