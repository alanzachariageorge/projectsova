# SOVA Camera Calibration

Last updated: 2026-12-22 (Day 8)

## Status
- Calibration software and CLI (`python -m sova calibrate ...`) are implemented and unit-tested on synthetic pinhole + chessboard data.
- **No real chessboard images or road-marker validation clips are currently present in `data/calib/`.** Real RMS reprojection error, measured `h_cam_m`, `pitch_rad`, and marker distance errors are **not measured yet**.

## Coordinate Conventions & Math
- Image coordinates: original-frame pixels `(u, v)`, origin top-left, `x` right, `y` down.
- Road coordinates: metres on a flat road plane; `Z` forward from the camera's ground projection point, `X` lateral, positive to the **right** of the vehicle centre line.
- Camera height `h_cam_m > 0` above the road; `lateral_offset_m` positive when the camera is mounted to the right of the vehicle centre line.
- Camera pitch `pitch_rad` positive when tilted **downward** toward the road:
  - `horizon_y = cy - fy * tan(pitch_rad)`
  - `pitch_rad = atan2(cy - horizon_y, fy)`
- Roll is assumed **0.0 rad**.
- Zero-pitch closed form: `Z = fy * h_cam_m / (v - cy)`, `X = Z * (u - cx) / fx + lateral_offset_m`.
- General pitch projection undistorts individual points via `cv2.undistortPoints` (whole frames are never undistorted) and projects road points back via `cv2.projectPoints`.
- First-order forward-distance uncertainty (`m3.pixel_sigma_px`, default `3.0` px):
  - Zero pitch: `sigma_Z = Z^2 * sigma_px / (fy * h_cam_m)`
  - Non-zero pitch: numerical central finite difference `|dZ/dv| * sigma_px`.
  - Notice error grows **quadratically** with distance `Z`.

## Limitations
1. **Flat-road assumption**: hills, dips, speed breakers, and banked curves violate the planar road model and bias `Z`.
2. **Pitch changes**: braking, acceleration, suspension bounce, and load shifts alter `pitch_rad` and move `horizon_y` dynamically. At long range even a 0.5° pitch shift produces large distance error.
3. **Roll assumed zero**: camera mounting roll or road camber shifts lateral `X` and ground-row alignment.
4. **Vibration**: rigid mounting is required; vibration blurs frames and adds pixel jitter directly into `sigma_Z`.
5. **Resolution-specific calibration**: `K`, `dist`, and `horizon_y` are valid **only** at the exact image resolution (`width x height`) calibrated. Mismatched resolution disables calibrated ego-ref and M3 distance estimation rather than guessing.
6. **Nominal HFOV fallback**: `CameraModel.from_nominal_hfov` assumes zero distortion, square pixels, and centred principal point (`source=nominal_hfov`). It is labelled lower accuracy and must be replaced with chessboard + road-marker calibration before trusting metric distances.

## How to Calibrate (once data is captured)
1. Capture 20+ photos of a 9×6 inner-corner chessboard at the target resolution under `data/calib/chessboard/`.
   ```powershell
   python -m sova calibrate intrinsics --images "data/calib/chessboard/*.jpg" --board 9x6 --square-mm <MM> --height-m <H> --lateral-offset-m <LAT>
   ```
   (Fallback without chessboard, lower accuracy only: `python -m sova calibrate intrinsics --nominal-hfov 65.0 --size 1280x720 --height-m <H>`.)
2. Estimate pitch and horizon from a straight flat road clip:
   ```powershell
   python -m sova calibrate extrinsics --video <CLIP.mp4> --mode horizon --height-m <H> --lateral-offset-m <LAT>
   ```
   (Or `--mode lines` to click 2 points on each of two parallel lane lines and derive the horizon from their vanishing point.)
3. Validate against physical ground markers at 10, 20, 30, 40, 50 m:
   ```powershell
   python -m sova calibrate validate --video <MARKERS.mp4> --markers 10,20,30,40,50
   ```
   This prints the error table, writes `logs/calibration_validation.json`, and updates the section below.
4. Save a visual sanity-check overlay:
   ```powershell
   python -m sova calibrate overlay --source <CLIP.mp4> --out docs/figures/calib
   ```

## Real Marker Validation Results
- Date: not measured yet
- Reason: `data/calib/` contains no chessboard photos or marker clip yet.
- Expected outputs once run: RMS reprojection error (px), worst images, and the 10–50 m marker error table (`True Z`, `Est X`, `Est Z`, `Abs Err`, `Pct Err`, `Sigma Z`).
