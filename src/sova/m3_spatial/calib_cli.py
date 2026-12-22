"""CLI handlers for `python -m sova calibrate {intrinsics,extrinsics,validate,overlay}`."""

from __future__ import annotations

import csv
import glob
import json
import math
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from sova.config import SovaConfig
from sova.m3_spatial.calibration import (
    CalibrationError,
    CameraModel,
    pitch_from_horizon_y,
)
from sova.m3_spatial.ground_plane import (
    calibrated_ego_ref_x_bottom,
    distance_uncertainty,
    ground_to_pixel,
    pixel_to_ground,
    vanishing_point_from_two_lines,
)

_FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class ChessboardCalibResult:
    camera_model: CameraModel
    rms_px: float
    used_images: list[str]
    skipped_images: list[str]
    per_image_errors: list[tuple[str, float]]


@dataclass(frozen=True)
class MarkerValidationRow:
    true_z_m: float
    u_px: float
    v_px: float
    est_x_m: float | None
    est_z_m: float | None
    abs_err_m: float | None
    pct_err: float | None
    sigma_z_m: float | None


def parse_board_size(spec: str) -> tuple[int, int]:
    """Parse ``'9x6'`` into ``(cols=9, rows=6)`` inner corners."""
    cleaned = spec.strip().lower().replace(",", "x")
    parts = cleaned.split("x")
    if len(parts) != 2:
        raise CalibrationError(f"Invalid --board {spec!r}; expected e.g. 9x6")
    cols, rows = int(parts[0]), int(parts[1])
    if cols < 2 or rows < 2:
        raise CalibrationError(f"Board inner corners must be >= 2x2, got {cols}x{rows}")
    return (cols, rows)


def parse_points_arg(spec: str) -> list[tuple[float, float]]:
    """Parse ``'u1,v1;u2,v2;...'`` into a list of pixel pairs."""
    pts: list[tuple[float, float]] = []
    for chunk in spec.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        pair = chunk.split(",")
        if len(pair) != 2:
            raise CalibrationError(f"Invalid point {chunk!r}; expected u,v")
        pts.append((float(pair[0]), float(pair[1])))
    return pts


def parse_markers_arg(spec: str) -> list[float]:
    vals: list[float] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        v = float(chunk)
        if v <= 0.0:
            raise CalibrationError(f"Marker distance must be > 0, got {v}")
        vals.append(v)
    if not vals:
        raise CalibrationError("No marker distances provided")
    return vals


def calibrate_intrinsics_from_images(
    image_paths: Sequence[str | Path],
    board_size: tuple[int, int],
    square_mm: float,
    *,
    h_cam_m: float,
    lateral_offset_m: float = 0.0,
) -> ChessboardCalibResult:
    """Run ``cv2.calibrateCamera`` on chessboard images and compute per-image errors."""
    if square_mm <= 0.0:
        raise CalibrationError(f"square_mm must be > 0, got {square_mm}")

    cols, rows = board_size
    square_m = float(square_mm) / 1000.0
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m

    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    used: list[str] = []
    skipped: list[str] = []
    img_size: tuple[int, int] | None = None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for raw_path in image_paths:
        p = str(raw_path)
        img = cv2.imread(p)
        if img is None:
            skipped.append(p)
            continue
        h, w = img.shape[:2]
        if img_size is None:
            img_size = (w, h)
        elif (w, h) != img_size:
            raise CalibrationError(
                f"Image resolution mismatch: {p} is {w}x{h}, expected {img_size[0]}x{img_size[1]}"
            )
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
        if not found:
            skipped.append(p)
            continue
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        objpoints.append(objp.copy())
        imgpoints.append(refined)
        used.append(p)

    if len(used) < 3 or img_size is None:
        raise CalibrationError(
            f"Need at least 3 valid chessboard detections; found {len(used)} "
            f"(skipped {len(skipped)})."
        )

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, img_size, None, None
    )

    per_image: list[tuple[str, float]] = []
    for path, obp, imp, rvec, tvec in zip(used, objpoints, imgpoints, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obp, rvec, tvec, K, dist)
        diff = np.asarray(imp, dtype=np.float64).reshape(-1, 2) - np.asarray(
            proj, dtype=np.float64
        ).reshape(-1, 2)
        err = float(math.sqrt(float(np.mean(np.sum(diff * diff, axis=1)))))
        per_image.append((path, err))
    per_image.sort(key=lambda item: item[1], reverse=True)

    cam = CameraModel(
        K=K,
        dist=dist,
        image_size=img_size,
        h_cam_m=h_cam_m,
        pitch_rad=0.0,
        lateral_offset_m=lateral_offset_m,
        source="chessboard",
        rms_reproj_err_px=float(rms),
        calibrated_on=date.today().isoformat(),
        extrinsics_set=False,
        notes=f"Chessboard {cols}x{rows}, square={square_mm:.2f} mm, {len(used)} images.",
    )
    return ChessboardCalibResult(
        camera_model=cam,
        rms_px=float(rms),
        used_images=used,
        skipped_images=skipped,
        per_image_errors=per_image,
    )


def _read_first_frame(source_path: str | Path, frame_index: int = 0) -> np.ndarray:
    p = Path(source_path)
    if not p.is_file():
        raise CalibrationError(f"Source file not found: {p}")
    ext = p.suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        img = cv2.imread(str(p))
        if img is None:
            raise CalibrationError(f"Failed to read image: {p}")
        return img
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise CalibrationError(f"Failed to open video: {p}")
    try:
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise CalibrationError(f"Failed to read frame {frame_index} from {p}")
        return frame
    finally:
        cap.release()


def _collect_clicks(
    frame: np.ndarray,
    *,
    window_title: str,
    prompt_lines: Sequence[str],
    max_points: int,
) -> list[tuple[float, float]]:
    clicks: list[tuple[float, float]] = []

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < max_points:
            clicks.append((float(x), float(y)))

    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_title, _on_mouse)
    try:
        while True:
            vis = frame.copy()
            for idx, line in enumerate(prompt_lines):
                y_txt = 28 + idx * 24
                cv2.putText(vis, line, (16, y_txt), _FONT, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(vis, line, (16, y_txt), _FONT, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
            for idx, (cx, cy) in enumerate(clicks):
                pt = (int(round(cx)), int(round(cy)))
                cv2.circle(vis, pt, 6, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.putText(vis, f"{idx + 1}", (pt[0] + 8, pt[1] - 6), _FONT, 0.55, (0, 255, 255), 2)
            if len(clicks) >= 2:
                cv2.line(
                    vis,
                    (int(round(clicks[0][0])), int(round(clicks[0][1]))),
                    (int(round(clicks[1][0])), int(round(clicks[1][1]))),
                    (0, 220, 255),
                    1,
                    cv2.LINE_AA,
                )
            if len(clicks) >= 4:
                cv2.line(
                    vis,
                    (int(round(clicks[2][0])), int(round(clicks[2][1]))),
                    (int(round(clicks[3][0])), int(round(clicks[3][1]))),
                    (0, 220, 255),
                    1,
                    cv2.LINE_AA,
                )
            cv2.imshow(window_title, vis)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                return []
            if key == ord("r"):
                clicks.clear()
            if key in (13, 10) and len(clicks) >= max_points:
                return clicks
            if len(clicks) >= max_points:
                # Pause briefly so user sees final point, then accept.
                cv2.waitKey(250)
                return clicks
    finally:
        cv2.destroyWindow(window_title)


def evaluate_markers(
    cam: CameraModel,
    markers_m: Sequence[float],
    pixel_points: Sequence[tuple[float, float]],
    *,
    sigma_px: float,
) -> list[MarkerValidationRow]:
    if len(markers_m) != len(pixel_points):
        raise CalibrationError(
            f"Marker count ({len(markers_m)}) does not match clicked points ({len(pixel_points)})"
        )
    rows: list[MarkerValidationRow] = []
    for true_z, (u, v) in zip(markers_m, pixel_points):
        g = pixel_to_ground(u, v, cam)
        if g is None:
            rows.append(
                MarkerValidationRow(
                    true_z_m=float(true_z),
                    u_px=float(u),
                    v_px=float(v),
                    est_x_m=None,
                    est_z_m=None,
                    abs_err_m=None,
                    pct_err=None,
                    sigma_z_m=None,
                )
            )
            continue
        est_x, est_z = g
        abs_err = abs(est_z - float(true_z))
        pct_err = 100.0 * abs_err / float(true_z)
        sig_z = distance_uncertainty(float(true_z), sigma_px, cam)
        rows.append(
            MarkerValidationRow(
                true_z_m=float(true_z),
                u_px=float(u),
                v_px=float(v),
                est_x_m=est_x,
                est_z_m=est_z,
                abs_err_m=abs_err,
                pct_err=pct_err,
                sigma_z_m=sig_z,
            )
        )
    return rows


def render_distance_overlay(
    frame: np.ndarray,
    cam: CameraModel,
    distances_m: Sequence[float],
    *,
    lane_half_width_m: float = 3.5,
) -> np.ndarray:
    """Draw calibrated horizon, vehicle centre line, and road-distance ticks on a frame."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Horizon line (undistorted approximation drawn straight across image).
    hy = int(round(cam.horizon_y if cam.horizon_y is not None else cam.cy))
    if 0 <= hy < h:
        cv2.line(vis, (0, hy), (w - 1, hy), (255, 180, 0), 1, cv2.LINE_AA)
        h_label = f"horizon y={hy}px pitch={math.degrees(cam.pitch_rad):.2f}deg"
        cv2.putText(vis, h_label, (12, max(20, hy - 8)), _FONT, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, h_label, (12, max(20, hy - 8)), _FONT, 0.52, (255, 180, 0), 1, cv2.LINE_AA)

    # Distance horizontal bars spanning [-lane_half_width_m, +lane_half_width_m].
    for idx, z in enumerate(sorted(float(d) for d in distances_m if d > 0.0)):
        p_left = ground_to_pixel(-lane_half_width_m, z, cam)
        p_right = ground_to_pixel(+lane_half_width_m, z, cam)
        p_mid = ground_to_pixel(0.0, z, cam)
        if p_left is None or p_right is None or p_mid is None:
            continue
        if not (0 <= p_mid[1] < h):
            continue
        pt1 = (int(np.clip(round(p_left[0]), 0, w - 1)), int(np.clip(round(p_left[1]), 0, h - 1)))
        pt2 = (int(np.clip(round(p_right[0]), 0, w - 1)), int(np.clip(round(p_right[1]), 0, h - 1)))
        cv2.line(vis, pt1, pt2, (0, 255, 120), 2, cv2.LINE_AA)
        label = f"{z:.0f} m"
        if idx % 2 == 0:
            lx = int(np.clip(pt2[0] + 8, 6, max(6, w - 70)))
        else:
            lx = int(np.clip(pt1[0] - 58, 6, max(6, w - 70)))
        ly = int(np.clip(round(p_mid[1]) + 4, 18, h - 10))
        cv2.putText(vis, label, (lx, ly), _FONT, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, label, (lx, ly), _FONT, 0.52, (0, 255, 120), 1, cv2.LINE_AA)

    # Calibrated vehicle centre line (X = 0).
    centre_pts: list[tuple[int, int]] = []
    for z in np.linspace(3.0, max(10.0, max(distances_m)), 40):
        px = ground_to_pixel(0.0, float(z), cam)
        if px is not None and 0.0 <= px[0] < w and 0.0 <= px[1] < h:
            centre_pts.append((int(round(px[0])), int(round(px[1]))))
    if len(centre_pts) >= 2:
        cv2.polylines(
            vis,
            [np.array(centre_pts, dtype=np.int32)],
            isClosed=False,
            color=(255, 255, 255),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    ego_x = calibrated_ego_ref_x_bottom(cam, img_width=w, img_height=h)
    if ego_x is not None:
        ex = int(round(ego_x))
        cv2.circle(vis, (ex, h - 12), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(
            vis,
            f"ego_ref_x={ego_x:.1f}",
            (int(np.clip(ex + 10, 8, max(8, w - 160))), h - 10),
            _FONT,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    src_tag = (
        f"SOURCE: {cam.source.upper()} (LOW ACCURACY FALLBACK)"
        if cam.is_low_accuracy_fallback
        else f"SOURCE: {cam.source} (RMS={cam.rms_reproj_err_px:.3f}px)"
    )
    info = f"{w}x{h} | h={cam.h_cam_m:.2f}m | lat={cam.lateral_offset_m:.2f}m | {src_tag}"
    cv2.rectangle(vis, (0, 0), (w, 34), (0, 0, 0), -1)
    cv2.putText(vis, info, (10, 23), _FONT, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def _format_validation_markdown(
    cam: CameraModel,
    rows: Sequence[MarkerValidationRow],
    *,
    video_name: str,
    sigma_px: float,
) -> str:
    lines = [
        "## Real Marker Validation Results",
        f"- Date: {date.today().isoformat()}",
        f"- Clip: `{video_name}`",
        f"- Calibration source: `{cam.source}`"
        + (" (**lower-accuracy fallback**)" if cam.is_low_accuracy_fallback else ""),
        f"- Resolution: `{cam.width}x{cam.height}`",
        f"- Camera height `h_cam_m`: `{cam.h_cam_m:.3f}` m",
        f"- Lateral offset `lateral_offset_m`: `{cam.lateral_offset_m:.3f}` m",
        f"- Pitch `pitch_rad`: `{cam.pitch_rad:.5f}` rad (`{math.degrees(cam.pitch_rad):.2f}` deg)",
        f"- Horizon row `horizon_y`: `{cam.horizon_y:.2f}` px",
        f"- Assumed pixel uncertainty `m3.pixel_sigma_px`: `{sigma_px:.2f}` px",
        "",
        "| True Z (m) | Pixel (u, v) | Est X (m) | Est Z (m) | Abs Err (m) | Pct Err (%) | Sigma Z (m) |",
        "| ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        if r.est_z_m is None:
            lines.append(
                f"| {r.true_z_m:.1f} | ({r.u_px:.1f}, {r.v_px:.1f}) | N/A | N/A (above horizon) | N/A | N/A | N/A |"
            )
        else:
            lines.append(
                f"| {r.true_z_m:.1f} | ({r.u_px:.1f}, {r.v_px:.1f}) | {r.est_x_m:.2f} | "
                f"{r.est_z_m:.2f} | {r.abs_err_m:.2f} | {r.pct_err:.1f}% | {r.sigma_z_m:.2f} |"
            )
    return "\n".join(lines) + "\n"


def _write_validation_doc(doc_path: Path, section_md: str) -> None:
    marker = "## Real Marker Validation Results"
    if doc_path.is_file():
        text = doc_path.read_text(encoding="utf-8")
        if marker in text:
            head = text.split(marker, 1)[0].rstrip()
            tail_parts = text.split(marker, 1)[1].split("\n## ", 1)
            if len(tail_parts) == 2:
                updated = f"{head}\n\n{section_md}\n## {tail_parts[1]}"
            else:
                updated = f"{head}\n\n{section_md}"
            doc_path.write_text(updated, encoding="utf-8")
            return
        doc_path.write_text(text.rstrip() + "\n\n" + section_md, encoding="utf-8")
    else:
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text("# SOVA Camera Calibration\n\n" + section_md, encoding="utf-8")


# ---------------------------------------------------------------------------
# Subcommand dispatch
# ---------------------------------------------------------------------------


def calibrate_intrinsics_command(
    cfg: SovaConfig,
    *,
    images_glob: str | None,
    board: str,
    square_mm: float,
    out_path: str | None,
    nominal_hfov: float | None,
    image_size: tuple[int, int] | None,
    height_m: float | None,
    lateral_offset_m: float | None,
) -> int:
    dest = Path(out_path or cfg.m3.calibration.path)
    h_cam = cfg.m3.calibration.default_camera_height_m if height_m is None else float(height_m)
    lat = (
        cfg.m3.calibration.default_lateral_offset_m
        if lateral_offset_m is None
        else float(lateral_offset_m)
    )

    if nominal_hfov is not None:
        sz = image_size or (cfg.source.width, cfg.source.height)
        cam = CameraModel.from_nominal_hfov(
            sz,
            nominal_hfov,
            h_cam_m=h_cam,
            lateral_offset_m=lat,
        )
        cam.save_yaml(dest)
        print(
            f"Saved LOWER-ACCURACY nominal-HFOV calibration (hfov={nominal_hfov:.1f} deg, "
            f"size={sz[0]}x{sz[1]}, fx={cam.fx:.1f}, fy={cam.fy:.1f}) -> {dest}"
        )
        return 0

    pattern = images_glob or "data/calib/chessboard/*.jpg"
    matched = sorted(glob.glob(pattern))
    if not matched:
        print(
            f"No chessboard images matched {pattern!r}.\n"
            "Capture 20+ photos of a 9x6 inner-corner chessboard at your target resolution "
            "and place them under data/calib/chessboard/, OR pass --nominal-hfov "
            f"{cfg.m3.calibration.nominal_hfov_deg:.1f} for a lower-accuracy fallback.",
            file=sys.stderr,
        )
        return 2

    try:
        board_size = parse_board_size(board)
        res = calibrate_intrinsics_from_images(
            matched,
            board_size,
            square_mm,
            h_cam_m=h_cam,
            lateral_offset_m=lat,
        )
    except CalibrationError as exc:
        print(f"Calibration failed: {exc}", file=sys.stderr)
        return 2

    res.camera_model.save_yaml(dest)
    print(
        f"Intrinsics saved -> {dest}\n"
        f"  Images used: {len(res.used_images)}  skipped: {len(res.skipped_images)}\n"
        f"  Resolution:  {res.camera_model.width}x{res.camera_model.height}\n"
        f"  RMS error:   {res.rms_px:.4f} px\n"
        f"  K: fx={res.camera_model.fx:.2f} fy={res.camera_model.fy:.2f} "
        f"cx={res.camera_model.cx:.2f} cy={res.camera_model.cy:.2f}"
    )
    print("  Worst images:")
    for path, err in res.per_image_errors[:5]:
        print(f"    {err:.4f} px  {path}")
    return 0


def calibrate_extrinsics_command(
    cfg: SovaConfig,
    *,
    video_path: str,
    calib_path: str | None,
    mode: str,
    height_m: float | None,
    lateral_offset_m: float | None,
    horizon_y: float | None,
    points_spec: str | None,
    frame_index: int,
) -> int:
    dest = Path(calib_path or cfg.m3.calibration.path)
    try:
        frame = _read_first_frame(video_path, frame_index=frame_index)
    except CalibrationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    h, w = frame.shape[:2]
    if dest.is_file():
        cam = CameraModel.load_yaml(dest)
        if not cam.matches_size(w, h):
            print(
                f"Warning: {dest} was calibrated at {cam.width}x{cam.height}, "
                f"but video is {w}x{h}. Re-calibrate intrinsics at {w}x{h}.",
                file=sys.stderr,
            )
    else:
        print(
            f"No existing {dest}; creating LOWER-ACCURACY nominal-HFOV intrinsics "
            f"({cfg.m3.calibration.nominal_hfov_deg:.1f} deg) for {w}x{h}.",
            file=sys.stderr,
        )
        cam = CameraModel.from_nominal_hfov(
            (w, h),
            cfg.m3.calibration.nominal_hfov_deg,
            h_cam_m=cfg.m3.calibration.default_camera_height_m,
            lateral_offset_m=cfg.m3.calibration.default_lateral_offset_m,
        )

    if horizon_y is not None:
        hy = float(horizon_y)
    elif points_spec is not None:
        pts = parse_points_arg(points_spec)
        if mode == "lines":
            if len(pts) != 4:
                print("Error: --mode lines requires 4 points (2 per lane line).", file=sys.stderr)
                return 2
            vp = vanishing_point_from_two_lines((pts[0], pts[1]), (pts[2], pts[3]))
            if vp is None:
                print("Error: lane lines are parallel; could not compute vanishing point.", file=sys.stderr)
                return 2
            hy = vp[1]
        else:
            if len(pts) != 2:
                print("Error: --mode horizon requires 2 points on the horizon.", file=sys.stderr)
                return 2
            hy = 0.5 * (pts[0][1] + pts[1][1])
    else:
        if mode == "lines":
            clicks = _collect_clicks(
                frame,
                window_title="SOVA Extrinsics (2 Lane Lines)",
                prompt_lines=[
                    "Click 2 points on LEFT lane line, then 2 points on RIGHT lane line.",
                    "Keys: r=reset, q/Esc=cancel",
                ],
                max_points=4,
            )
            if len(clicks) != 4:
                print("Extrinsics calibration cancelled.", file=sys.stderr)
                return 2
            vp = vanishing_point_from_two_lines((clicks[0], clicks[1]), (clicks[2], clicks[3]))
            if vp is None:
                print("Error: lane lines are parallel; could not compute vanishing point.", file=sys.stderr)
                return 2
            hy = vp[1]
        else:
            clicks = _collect_clicks(
                frame,
                window_title="SOVA Extrinsics (Horizon)",
                prompt_lines=[
                    "Click 2 points along the road horizon.",
                    "Keys: r=reset, q/Esc=cancel",
                ],
                max_points=2,
            )
            if len(clicks) != 2:
                print("Extrinsics calibration cancelled.", file=sys.stderr)
                return 2
            hy = 0.5 * (clicks[0][1] + clicks[1][1])

    if height_m is None:
        raw_h = input(f"Camera height above road in metres [{cam.h_cam_m:.2f}]: ").strip()
        h_cam = cam.h_cam_m if not raw_h else float(raw_h)
    else:
        h_cam = float(height_m)

    if lateral_offset_m is None:
        raw_lat = input(
            f"Camera lateral offset in metres (+right of truck centre) [{cam.lateral_offset_m:.2f}]: "
        ).strip()
        lat = cam.lateral_offset_m if not raw_lat else float(raw_lat)
    else:
        lat = float(lateral_offset_m)

    pitch_rad = pitch_from_horizon_y(cam.cy, cam.fy, hy)
    updated = cam.with_extrinsics(h_cam_m=h_cam, pitch_rad=pitch_rad, lateral_offset_m=lat)
    updated.save_yaml(dest)
    print(
        f"Extrinsics saved -> {dest}\n"
        f"  horizon_y: {updated.horizon_y:.2f} px\n"
        f"  pitch:     {math.degrees(updated.pitch_rad):.3f} deg ({updated.pitch_rad:.5f} rad)\n"
        f"  h_cam_m:   {updated.h_cam_m:.3f} m\n"
        f"  lateral:   {updated.lateral_offset_m:.3f} m"
    )
    return 0


def calibrate_validate_command(
    cfg: SovaConfig,
    *,
    video_path: str,
    markers_spec: str,
    calib_path: str | None,
    points_spec: str | None,
    frame_index: int,
    out_csv: str | None,
    write_doc: bool,
) -> int:
    src_calib = Path(calib_path or cfg.m3.calibration.path)
    try:
        cam = CameraModel.load_yaml(src_calib)
        markers = parse_markers_arg(markers_spec)
        frame = _read_first_frame(video_path, frame_index=frame_index)
    except CalibrationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    h, w = frame.shape[:2]
    if not cam.matches_size(w, h):
        print(
            f"Error: calibration resolution ({cam.width}x{cam.height}) does not match "
            f"video ({w}x{h}).",
            file=sys.stderr,
        )
        return 2

    if points_spec is not None:
        pts = parse_points_arg(points_spec)
    else:
        pts = _collect_clicks(
            frame,
            window_title="SOVA Calibration Validation",
            prompt_lines=[
                f"Click the road base of each marker in order: {markers} m",
                "Keys: r=reset, q/Esc=cancel",
            ],
            max_points=len(markers),
        )
        if len(pts) != len(markers):
            print("Validation cancelled.", file=sys.stderr)
            return 2

    sigma_px = float(cfg.m3.pixel_sigma_px)
    rows = evaluate_markers(cam, markers, pts, sigma_px=sigma_px)

    print(
        f"Validation ({video_path}, {w}x{h}, source={cam.source}, h={cam.h_cam_m:.2f}m, "
        f"pitch={math.degrees(cam.pitch_rad):.2f}deg, sigma_px={sigma_px:.1f}):"
    )
    print(f"{'True Z':>8} {'Est X':>8} {'Est Z':>8} {'Abs Err':>8} {'Pct Err':>8} {'Sigma Z':>8}")
    for r in rows:
        if r.est_z_m is None:
            print(f"{r.true_z_m:8.1f} {'N/A':>8} {'HORIZON':>8} {'N/A':>8} {'N/A':>8} {'N/A':>8}")
        else:
            print(
                f"{r.true_z_m:8.1f} {r.est_x_m:8.2f} {r.est_z_m:8.2f} "
                f"{r.abs_err_m:8.2f} {r.pct_err:7.1f}% {r.sigma_z_m:8.2f}"
            )

    if out_csv:
        csv_path = Path(out_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["true_z_m", "u_px", "v_px", "est_x_m", "est_z_m", "abs_err_m", "pct_err", "sigma_z_m"]
            )
            for r in rows:
                writer.writerow(
                    [r.true_z_m, r.u_px, r.v_px, r.est_x_m, r.est_z_m, r.abs_err_m, r.pct_err, r.sigma_z_m]
                )
        print(f"Saved CSV -> {csv_path}")

    json_out = Path("logs/calibration_validation.json")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(
        json.dumps(
            {
                "date": date.today().isoformat(),
                "video": str(video_path),
                "calibration": cam.to_dict(),
                "pixel_sigma_px": sigma_px,
                "rows": [r.__dict__ for r in rows],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if write_doc:
        md_section = _format_validation_markdown(
            cam, rows, video_name=Path(video_path).name, sigma_px=sigma_px
        )
        _write_validation_doc(Path("docs/CALIBRATION.md"), md_section)
        print("Updated docs/CALIBRATION.md")
    return 0


def calibrate_overlay_command(
    cfg: SovaConfig,
    *,
    source_path: str,
    calib_path: str | None,
    out_dir: str,
    frame_index: int,
    allow_nominal: bool,
) -> int:
    try:
        frame = _read_first_frame(source_path, frame_index=frame_index)
    except CalibrationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    h, w = frame.shape[:2]
    src_calib = Path(calib_path or cfg.m3.calibration.path)
    if src_calib.is_file():
        cam = CameraModel.load_yaml(src_calib)
        if not cam.matches_size(w, h):
            print(
                f"Error: calibration resolution ({cam.width}x{cam.height}) does not match "
                f"frame ({w}x{h}).",
                file=sys.stderr,
            )
            return 2
    elif allow_nominal:
        cam = CameraModel.from_nominal_hfov(
            (w, h),
            cfg.m3.calibration.nominal_hfov_deg,
            h_cam_m=cfg.m3.calibration.default_camera_height_m,
            lateral_offset_m=cfg.m3.calibration.default_lateral_offset_m,
        )
        print(
            f"Warning: {src_calib} missing; rendering LOWER-ACCURACY nominal-HFOV overlay.",
            file=sys.stderr,
        )
    else:
        print(
            f"Error: {src_calib} not found. Run `sova calibrate intrinsics` first "
            "or pass --allow-nominal for an uncalibrated visual check.",
            file=sys.stderr,
        )
        return 2

    vis = render_distance_overlay(
        frame,
        cam,
        cfg.m3.calibration.overlay_distances_m,
        lane_half_width_m=max(1.5, cfg.m3.lane_width_m),
    )
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(source_path).stem
    out_file = dest_dir / f"{stem}_calib_overlay.png"
    cv2.imwrite(str(out_file), vis)
    print(f"Saved distance overlay -> {out_file}")
    return 0
