"""Day 9 preview tool: M1 + M2 + lane roles, fused distance, and direction.

Usage:
    python tools/m3_preview.py --source data/raw/<clip>.mp4 --show
    python tools/m3_preview.py --source data/raw/<clip>.mp4 --deterministic --max-frames 30
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2

from sova.config import load_config
from sova.io.sources import create_source
from sova.m1_perception.module import VehiclePerception
from sova.m2_lane.module import LaneUnderstanding, draw_m2_output
from sova.m3_spatial.calibration import try_load_camera_model
from sova.m3_spatial.ground_plane import calibrated_ego_ref_x_bottom
from sova.m3_spatial.overlay import Day9SpatialEstimator, draw_vehicles
from sova.pipeline.hud import (
    ACTION_PAUSE,
    ACTION_QUIT,
    ACTION_STEP,
    COLOR_WHITE,
    draw_fps_latency,
    draw_state_banner,
    handle_hud_key,
)
from sova.timing import FpsMeter, StageTimers

logger = logging.getLogger("sova.tools.m3_preview")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SOVA Day 9 M3 preview (M1 + M2 + roles, distance, direction; no Kalman/TTC)."
    )
    parser.add_argument("--source", required=True, help="Video path, camera index, or stream URL.")
    parser.add_argument("--config", default=None, help="Optional override YAML path.")
    parser.add_argument("--calib", default=None, help="Optional calibration YAML path override.")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=("auto", "ufld", "classical", "hybrid"),
        help="M2 lane backend (default: auto).",
    )
    parser.add_argument("--show", action="store_true", help="Display interactive OpenCV window.")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Process every frame sequentially without async UFLD or skipping.",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames.")
    parser.add_argument(
        "--save-screenshot",
        default=None,
        help="Optional path to save the last rendered frame as PNG.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)

    cfg = load_config(override_path=args.config)
    calib_path = args.calib or cfg.m3.calibration.path
    cam = try_load_camera_model(calib_path)
    if cam is None:
        logger.warning("Calibration not loaded from %s; distances will report no_calibration.", calib_path)
    elif cam.is_low_accuracy_fallback:
        logger.warning(
            "Calibration %s uses lower-accuracy source=%s (%dx%d).",
            calib_path,
            cam.source,
            cam.width,
            cam.height,
        )
    else:
        logger.info(
            "Loaded chessboard calibration %s (%dx%d, h=%.2fm, pitch=%.2f deg).",
            calib_path,
            cam.width,
            cam.height,
            cam.h_cam_m,
            cam.pitch_rad * 57.2957795,
        )

    ego_provider = (
        (lambda w, h: calibrated_ego_ref_x_bottom(cam, img_width=w, img_height=h))
        if cam is not None
        else None
    )

    timers = StageTimers(window_size=120)
    fps_meter = FpsMeter(window_size=60)
    m1 = VehiclePerception(cfg, timers=timers, warmup=True)
    m2 = LaneUnderstanding(cfg, backend_override=args.backend, ego_ref_provider=ego_provider)
    if args.show and not args.deterministic:
        m2.enable_async_ufld()
    spatial = Day9SpatialEstimator(cfg)

    mode = "deterministic" if args.deterministic else "realtime"
    src = create_source(args.source, cfg, mode=mode)
    window_name = "SOVA M3 Day 9 Preview (Roles & Fused Distance)"
    paused = False
    frames = 0
    total_vehicles = 0
    with_dist = 0
    n_inconsistent = 0
    n_fallback = 0
    n_oncoming = 0
    last_canvas = None

    try:
        with src:
            while True:
                if not paused or last_canvas is None:
                    if args.max_frames is not None and frames >= args.max_frames:
                        break
                    with timers.time("read"):
                        packet = src.read()
                    if packet is None:
                        break

                    m1_out = m1.process(packet)
                    m2_out = m2.process(packet)
                    h, w = packet.image.shape[:2]
                    with timers.time("m3_day9"):
                        vehicles = spatial.process_tracks(m1_out, m2_out, cam, (w, h))

                    frames += 1
                    total_vehicles += len(vehicles)
                    for vs in vehicles:
                        if vs.dist_m is not None:
                            with_dist += 1
                        if "dist_inconsistent" in vs.flags:
                            n_inconsistent += 1
                        if "lane_fallback" in vs.flags:
                            n_fallback += 1
                        if vs.direction.value == "ONCOMING":
                            n_oncoming += 1
                    fps_meter.tick()

                    if args.show or args.save_screenshot:
                        canvas = packet.image.copy()
                        draw_m2_output(canvas, m2_out)
                        draw_vehicles(canvas, m1_out.tracks, vehicles)
                        if cam is None:
                            cal_txt = "Calib: NONE"
                        elif not cam.matches_size(w, h):
                            cal_txt = f"Calib: MISMATCH ({cam.width}x{cam.height} vs {w}x{h})"
                        else:
                            cal_txt = f"Calib: {cam.source} h={cam.h_cam_m:.2f}m"
                            if cam.horizon_y is not None:
                                hy = int(round(cam.horizon_y))
                                if 0 <= hy < h:
                                    cv2.line(canvas, (0, hy), (w - 1, hy), (255, 255, 0), 1, cv2.LINE_AA)
                        draw_fps_latency(
                            canvas,
                            fps_meter.fps,
                            stage_stats=timers.summary(),
                            extra_lines=[
                                f"Frame: {packet.frame_id}  Vehicles: {len(vehicles)}  {cal_txt}",
                                f"M2: {m2_out.backend} conf={m2_out.lane_conf:.2f} synth={m2_out.synthetic}",
                                "Keys: q=quit  space=pause  .=step  s=snapshot",
                            ],
                        )
                        draw_state_banner(
                            canvas,
                            label="UNCERTAIN",
                            color=COLOR_WHITE,
                            subtitle="M3 DAY 9 PREVIEW ONLY - NO KALMAN / TTC / DECISION",
                        )
                        last_canvas = canvas

                if args.show and last_canvas is not None:
                    cv2.imshow(window_name, last_canvas)
                    action, saved = handle_hud_key(
                        cv2.waitKey(30 if paused else 1),
                        frame=last_canvas,
                        prefix="m3_preview",
                    )
                    if saved is not None:
                        logger.info("Saved snapshot: %s", saved)
                    if action == ACTION_QUIT:
                        break
                    if action == ACTION_PAUSE:
                        paused = not paused
                    elif action == ACTION_STEP:
                        paused = True
                        last_canvas = None
    except KeyboardInterrupt:
        logger.info("Preview interrupted by user.")
    finally:
        m2.close()
        if args.show:
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass

    if args.save_screenshot and last_canvas is not None:
        out_p = Path(args.save_screenshot)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), last_canvas)
        logger.info("Saved preview screenshot: %s", out_p)

    st = timers.summary()
    m3_st = st.get("m3_day9")
    m3_str = (
        f"mean={m3_st.mean_ms:.2f}ms p50={m3_st.p50_ms:.2f}ms p95={m3_st.p95_ms:.2f}ms"
        if m3_st and m3_st.count > 0
        else "n/a"
    )
    print(
        f"M3 preview complete: frames={frames}, vehicle_obs={total_vehicles}, "
        f"with_dist={with_dist}, inconsistent={n_inconsistent}, "
        f"lane_fallback={n_fallback}, oncoming_obs={n_oncoming}, "
        f"avg_fps={fps_meter.fps:.2f}"
    )
    print(f"  m3_day9: {m3_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
