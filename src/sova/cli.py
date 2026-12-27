"""Command-line entry point for `python -m sova <command>`."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

STUB_COMMANDS: dict[str, int] = {
    "eval": 16,
    "faults": 18,
    "demo": 19,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sova",
        description="SOVA: Safe Overtake Vision Assistant CLI",
    )
    parser.add_argument("--config", default=None, help="Path to base YAML config")
    parser.add_argument("--override", default=None, help="Path to override YAML config")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override config key (dotted path), e.g. --set m1.conf=0.5",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("doctor", help="Check OS, Python, packages, hardware, and config")

    rec = subparsers.add_parser("record", help="Record frames and timestamps to mp4 + frames.jsonl")
    rec.add_argument("--source", required=True, help="Camera index, video path, or stream URL")
    rec.add_argument("--out", required=True, help="Output prefix, e.g. data/raw/test_cam")
    rec.add_argument("--no-show", action="store_true", help="Disable live preview window")
    rec.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    rec.add_argument("--max-seconds", type=float, default=None, help="Stop after S seconds")
    rec.add_argument(
        "--min-free-mb",
        type=float,
        default=50.0,
        help="Minimum free disk space safety threshold in MiB (default: 50)",
    )

    rep = subparsers.add_parser("replay", help="Replay a video using the unified FrameSource path")
    rep.add_argument("video", help="Path to video file")
    rep.add_argument("--show", action="store_true", help="Show OpenCV HUD window")
    rep.add_argument(
        "--deterministic",
        action="store_true",
        help="Read every frame as fast as possible (no realtime pacing)",
    )
    rep.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (default: 1.0)")
    rep.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")

    out = subparsers.add_parser("output-test", help="Cycle M5 LED sequence via virtual/serial output")
    out.add_argument(
        "--transport",
        choices=("loopback", "serial", "none"),
        default="loopback",
        help="Transport backend (default: loopback)",
    )
    out.add_argument(
        "--sequence",
        default="G,R,W,G",
        help="Comma-separated state sequence of G, R, W (default: G,R,W,G)",
    )
    out.add_argument(
        "--hold",
        type=float,
        default=2.0,
        help="Seconds to hold each state (default: 2.0)",
    )
    out.add_argument("--port", default=None, help="Serial port override (default: config m5.port)")
    out.add_argument("--headless", action="store_true", help="Skip OpenCV virtual LED window")

    m1d = subparsers.add_parser("m1-demo", help="Run M1 YOLOv8n vehicle detection demo")
    m1d.add_argument("--source", required=True, help="Camera index, video path, or stream URL")
    m1d.add_argument("--show", action="store_true", help="Show OpenCV detection HUD window")
    m1d.add_argument(
        "--deterministic",
        action="store_true",
        help="Read every frame as fast as possible (no realtime pacing)",
    )
    m1d.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")

    m1r = subparsers.add_parser("m1-run", help="Run M1 YOLOv8n + ByteTrack on a video and write JSONL")
    m1r.add_argument("video", help="Path to video file (or camera index / stream URL)")
    m1r.add_argument(
        "--out",
        required=True,
        help="Output JSONL path, e.g. logs/m1_clip.jsonl",
    )
    m1r.add_argument("--show", action="store_true", help="Show OpenCV tracking HUD window")
    m1r.add_argument(
        "--deterministic",
        action="store_true",
        help="Read every frame as fast as possible (no realtime pacing)",
    )
    m1r.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")

    m2d = subparsers.add_parser(
        "m2-demo", help="Run M2 lane understanding demo (boundaries, regions, roles)"
    )
    m2d.add_argument("--source", required=True, help="Camera index, video path, or stream URL")
    m2d.add_argument(
        "--backend",
        choices=("ufld", "classical", "hybrid", "auto"),
        default="auto",
        help="Lane backend: ufld, classical, hybrid, or auto (default: auto -> hybrid)",
    )
    m2d.add_argument("--show", action="store_true", help="Show OpenCV lane HUD window")
    m2d.add_argument(
        "--deterministic",
        action="store_true",
        help="Read every frame as fast as possible (no realtime 1x frame-skipping)",
    )
    m2d.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier for non-deterministic file playback (default: 1.0)",
    )
    m2d.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    m2d.add_argument(
        "--save-screenshots",
        default=None,
        help="Optional directory to save sample annotated frames",
    )
    m2d.add_argument(
        "--screenshot-count",
        type=int,
        default=3,
        help="Number of evenly spaced screenshots to save (default: 3)",
    )

    cal = subparsers.add_parser(
        "calibrate", help="Camera calibration, validation, and ground-plane overlay"
    )
    cal_sub = cal.add_subparsers(dest="calib_command", required=True)

    cal_int = cal_sub.add_parser("intrinsics", help="Calibrate intrinsics from chessboard images")
    cal_int.add_argument("--images", default=None, help="Glob for chessboard images")
    cal_int.add_argument("--board", default="9x6", help="Inner corners COLSxROWS (default: 9x6)")
    cal_int.add_argument("--square-mm", type=float, default=25.0, help="Square size in mm")
    cal_int.add_argument("--out", default=None, help="Output calibration YAML path")
    cal_int.add_argument(
        "--nominal-hfov",
        type=float,
        default=None,
        help="Use lower-accuracy nominal horizontal FOV (deg) fallback instead of chessboard",
    )
    cal_int.add_argument(
        "--size",
        default=None,
        help="Image size WxH for --nominal-hfov (default: config source.width x source.height)",
    )
    cal_int.add_argument("--height-m", type=float, default=None, help="Camera height in metres")
    cal_int.add_argument(
        "--lateral-offset-m",
        type=float,
        default=None,
        help="Camera lateral offset (+right of vehicle centre) in metres",
    )

    cal_ext = cal_sub.add_parser("extrinsics", help="Estimate pitch/horizon from road video")
    cal_ext.add_argument("--video", required=True, help="Video clip or image path")
    cal_ext.add_argument("--calib", default=None, help="Calibration YAML path")
    cal_ext.add_argument(
        "--mode",
        choices=("horizon", "lines"),
        default="horizon",
        help="Click 2 horizon points or 4 points (2 lane lines) (default: horizon)",
    )
    cal_ext.add_argument("--height-m", type=float, default=None, help="Camera height in metres")
    cal_ext.add_argument(
        "--lateral-offset-m",
        type=float,
        default=None,
        help="Camera lateral offset (+right of vehicle centre) in metres",
    )
    cal_ext.add_argument("--horizon-y", type=float, default=None, help="Non-interactive horizon row")
    cal_ext.add_argument(
        "--points",
        default=None,
        help="Non-interactive pixel points 'u1,v1;u2,v2;...'",
    )
    cal_ext.add_argument("--frame-index", type=int, default=0, help="Frame index to inspect")

    cal_val = cal_sub.add_parser("validate", help="Validate distance error on ground markers")
    cal_val.add_argument("--video", required=True, help="Marker clip or image path")
    cal_val.add_argument(
        "--markers",
        default="10,20,30,40,50",
        help="Comma-separated true marker distances in metres (default: 10,20,30,40,50)",
    )
    cal_val.add_argument("--calib", default=None, help="Calibration YAML path")
    cal_val.add_argument(
        "--points",
        default=None,
        help="Non-interactive pixel points 'u1,v1;u2,v2;...'",
    )
    cal_val.add_argument("--frame-index", type=int, default=0, help="Frame index to inspect")
    cal_val.add_argument("--out-csv", default=None, help="Optional CSV output path")
    cal_val.add_argument(
        "--no-write-doc",
        action="store_true",
        help="Do not update docs/CALIBRATION.md",
    )

    cal_ov = cal_sub.add_parser("overlay", help="Render ground-plane distance lines onto a frame")
    cal_ov.add_argument("--source", required=True, help="Video clip or image path")
    cal_ov.add_argument("--calib", default=None, help="Calibration YAML path")
    cal_ov.add_argument(
        "--out",
        default="docs/figures/calib",
        help="Output directory (default: docs/figures/calib)",
    )
    cal_ov.add_argument("--frame-index", type=int, default=0, help="Frame index to inspect")
    cal_ov.add_argument(
        "--allow-nominal",
        action="store_true",
        help="Allow lower-accuracy nominal-HFOV model when calibration YAML is absent",
    )

    m3d = subparsers.add_parser(
        "m3-demo", help="Run M1 + M2 + M3 demo (roles, distance, v_rel, TTC; no decision)"
    )
    m3d.add_argument("--source", required=True, help="Camera index, video path, or stream URL")
    m3d.add_argument(
        "--backend",
        choices=("ufld", "classical", "hybrid", "auto"),
        default="auto",
        help="M2 lane backend (default: auto)",
    )
    m3d.add_argument("--calib", default=None, help="Calibration YAML path override")
    m3d.add_argument("--gps-port", default=None, help="Optional GPS serial port override")
    m3d.add_argument("--ego-speed-file", default=None, help="Optional CSV ego speed file override")
    m3d.add_argument("--ego-speed-kmh", type=float, default=None, help="Manual ego speed (km/h)")
    m3d.add_argument("--show", action="store_true", help="Show OpenCV M3 HUD window")
    m3d.add_argument(
        "--deterministic",
        action="store_true",
        help="Process every frame sequentially without skipping or async UFLD",
    )
    m3d.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier for non-deterministic file playback (default: 1.0)",
    )
    m3d.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    m3d.add_argument(
        "--save-screenshot",
        default=None,
        help="Optional path to save the last rendered frame as PNG",
    )

    sim = subparsers.add_parser(
        "sim-run", help="Run M4 decision chain on a scripted YAML scenario (no video)"
    )
    sim.add_argument("scenario", help="Path to scenario YAML file")
    sim.add_argument("--plot", action="store_true", help="Save timeline plot to docs/figures/sim/")
    sim.add_argument(
        "--out-dir",
        default="docs/figures/sim",
        help="Output directory for --plot (default: docs/figures/sim)",
    )

    run_p = subparsers.add_parser(
        "run", help="Run full integrated SOVA pipeline (M1 || M2 -> M3 -> M4 -> M5)"
    )
    run_p.add_argument("--source", required=True, help="Camera index, video path, or stream URL")
    run_p.add_argument(
        "--output",
        choices=("virtual", "serial", "none"),
        default="virtual",
        help="M5 output backend (default: virtual)",
    )
    run_p.add_argument("--show", action="store_true", help="Show HUD and virtual LED windows")
    run_p.add_argument(
        "--record-session",
        action="store_true",
        help="Save annotated.mp4 alongside session.jsonl in logs/sessions/<timestamp>/",
    )
    run_p.add_argument(
        "--deterministic",
        action="store_true",
        help="Process every frame with no dropping (for evaluation/regression)",
    )
    run_p.add_argument(
        "--profile",
        action="store_true",
        help="Print per-stage latency table and target check at exit",
    )
    run_p.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    run_p.add_argument("--speed", type=float, default=1.0, help="Realtime file speed multiplier")
    run_p.add_argument(
        "--backend",
        choices=("ufld", "classical", "hybrid", "auto"),
        default=None,
        help="Optional M2 lane backend override",
    )
    run_p.add_argument("--calib", default=None, help="Calibration YAML path override")
    run_p.add_argument("--port", default=None, help="M5 serial port override")
    run_p.add_argument("--gps-port", default=None, help="Optional GPS serial port override")
    run_p.add_argument("--ego-speed-file", default=None, help="Optional CSV ego speed file override")
    run_p.add_argument("--ego-speed-kmh", type=float, default=None, help="Manual ego speed (km/h)")
    run_p.add_argument("--session-dir", default=None, help="Custom session output directory")

    hwt = subparsers.add_parser(
        "hw-test", help="Verify real ESP32 serial link, ACKs, invalid frames, and unplug/replug"
    )
    hwt.add_argument("--port", default=None, help="Serial port override (default: config m5.port)")
    hwt.add_argument(
        "--skip-unplug",
        action="store_true",
        help="Skip interactive USB unplug/replug prompts",
    )

    for cmd, day in STUB_COMMANDS.items():
        subparsers.add_parser(cmd, help=f"Not implemented yet (Day {day})")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    # Allow extra unparsed flags on stub commands so e.g. `sova run --show` still prints the stub.
    args, unknown = parser.parse_known_args(argv)

    if args.command in STUB_COMMANDS:
        day = STUB_COMMANDS[args.command]
        print(f"not implemented yet (Day {day})")
        return 2

    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")

    if args.command == "doctor":
        from sova.doctor import run_doctor

        return run_doctor(
            config_path=args.config,
            override_path=args.override,
            overrides=args.overrides,
        )

    from sova.config import ConfigError, load_config
    from sova.logging_utils import setup_logging

    setup_logging()
    try:
        cfg = load_config(
            config_path=args.config,
            override_path=args.override,
            overrides=args.overrides,
        )
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.command == "record":
        from sova.io.recorder import record_command

        return record_command(
            source_spec=args.source,
            out_prefix=args.out,
            cfg=cfg,
            show=not args.no_show,
            max_frames=args.max_frames,
            max_seconds=args.max_seconds,
            min_free_mb=args.min_free_mb,
        )

    if args.command == "replay":
        from sova.io.replay import replay_command

        return replay_command(
            video=args.video,
            cfg=cfg,
            show=args.show,
            deterministic=args.deterministic,
            speed=args.speed,
            max_frames=args.max_frames,
        )

    if args.command == "output-test":
        from sova.m5_output.module import output_test_command

        return output_test_command(
            cfg=cfg,
            transport_kind=args.transport,
            sequence=args.sequence,
            hold_s=args.hold,
            port=args.port,
            headless=args.headless,
        )

    if args.command == "m1-demo":
        from sova.m1_perception.detector import m1_demo_command

        return m1_demo_command(
            source_spec=args.source,
            cfg=cfg,
            show=args.show,
            deterministic=args.deterministic,
            max_frames=args.max_frames,
        )

    if args.command == "m1-run":
        from sova.m1_perception.module import m1_run_command

        return m1_run_command(
            video=args.video,
            out_path=args.out,
            cfg=cfg,
            show=args.show,
            deterministic=args.deterministic,
            max_frames=args.max_frames,
        )

    if args.command == "m2-demo":
        from sova.m2_lane.module import m2_demo_command
        from sova.m3_spatial.ground_plane import make_ego_ref_provider

        ego_provider = make_ego_ref_provider(cfg.m3.calibration.path)
        return m2_demo_command(
            source_spec=args.source,
            cfg=cfg,
            backend=args.backend,
            show=args.show,
            deterministic=args.deterministic,
            speed=args.speed,
            max_frames=args.max_frames,
            save_screenshots=args.save_screenshots,
            screenshot_count=args.screenshot_count,
            ego_ref_provider=ego_provider,
        )

    if args.command == "calibrate":
        from sova.m3_spatial.calib_cli import (
            calibrate_extrinsics_command,
            calibrate_intrinsics_command,
            calibrate_overlay_command,
            calibrate_validate_command,
        )

        if args.calib_command == "intrinsics":
            img_sz = None
            if args.size:
                parts = args.size.lower().split("x")
                if len(parts) != 2:
                    parser.error(f"Invalid --size {args.size!r}; expected WxH")
                img_sz = (int(parts[0]), int(parts[1]))
            return calibrate_intrinsics_command(
                cfg,
                images_glob=args.images,
                board=args.board,
                square_mm=args.square_mm,
                out_path=args.out,
                nominal_hfov=args.nominal_hfov,
                image_size=img_sz,
                height_m=args.height_m,
                lateral_offset_m=args.lateral_offset_m,
            )
        if args.calib_command == "extrinsics":
            return calibrate_extrinsics_command(
                cfg,
                video_path=args.video,
                calib_path=args.calib,
                mode=args.mode,
                height_m=args.height_m,
                lateral_offset_m=args.lateral_offset_m,
                horizon_y=args.horizon_y,
                points_spec=args.points,
                frame_index=args.frame_index,
            )
        if args.calib_command == "validate":
            return calibrate_validate_command(
                cfg,
                video_path=args.video,
                markers_spec=args.markers,
                calib_path=args.calib,
                points_spec=args.points,
                frame_index=args.frame_index,
                out_csv=args.out_csv,
                write_doc=not args.no_write_doc,
            )
        if args.calib_command == "overlay":
            return calibrate_overlay_command(
                cfg,
                source_path=args.source,
                calib_path=args.calib,
                out_dir=args.out,
                frame_index=args.frame_index,
                allow_nominal=args.allow_nominal,
            )

    if args.command == "m3-demo":
        from sova.m3_spatial.module import m3_demo_command

        return m3_demo_command(
            source_spec=args.source,
            cfg=cfg,
            backend=args.backend,
            calib_path=args.calib,
            gps_port=args.gps_port,
            ego_speed_file=args.ego_speed_file,
            ego_speed_kmh=args.ego_speed_kmh,
            show=args.show,
            deterministic=args.deterministic,
            speed=args.speed,
            max_frames=args.max_frames,
            save_screenshot=args.save_screenshot,
        )

    if args.command == "sim-run":
        from sova.sim.scenario_gen import sim_run_command

        return sim_run_command(
            scenario_path=args.scenario,
            cfg=cfg,
            plot=args.plot,
            out_dir=args.out_dir,
            extra_overrides=tuple(args.overrides),
        )

    if args.command == "run":
        from sova.pipeline.orchestrator import run_command

        return run_command(
            source_spec=args.source,
            cfg=cfg,
            output=args.output,
            show=args.show,
            record_session=args.record_session,
            deterministic=args.deterministic,
            profile=args.profile,
            max_frames=args.max_frames,
            speed=args.speed,
            backend=args.backend,
            calib_path=args.calib,
            port=args.port,
            gps_port=args.gps_port,
            ego_speed_file=args.ego_speed_file,
            ego_speed_kmh=args.ego_speed_kmh,
            session_dir=args.session_dir,
        )

    if args.command == "hw-test":
        from sova.m5_output.hw_test import hw_test_command

        return hw_test_command(
            cfg,
            port=args.port,
            skip_unplug=args.skip_unplug,
        )

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
