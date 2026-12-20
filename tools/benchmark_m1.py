"""Benchmark M1 YOLOv8n VehicleDetector across imgsz and far_roi settings.

Appends/updates the Day 4 M1 section in docs/BENCHMARK.md using real runs only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

from sova.config import load_config
from sova.io.sources import FileSource
from sova.m1_perception.detector import VehicleDetector, load_yolo_weights

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
from benchmark_io import collect_machine_specs  # noqa: E402

_SECTION_PREFIX = "## Day 4 — M1 YOLOv8n detection benchmark"


@dataclass(frozen=True)
class M1BenchRow:
    imgsz: int
    far_roi: bool
    frames: int
    elapsed_s: float
    fps: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    dets_total: int
    dets_per_frame: float
    device: str


def _pick_default_video() -> Path:
    raw_dir = Path("data/raw")
    if not raw_dir.is_dir():
        raise FileNotFoundError("data/raw directory not found.")
    for name in ("video3.mp4", "video5.mp4", "video1.mp4"):
        cand = raw_dir / name
        if cand.is_file():
            return cand
    mp4s = sorted(raw_dir.glob("*.mp4"))
    if not mp4s:
        raise FileNotFoundError("No .mp4 clips found in data/raw/.")
    return mp4s[0]


def _load_frames(video_path: Path, max_frames: int) -> tuple[list, int, int, float]:
    frames = []
    with FileSource(video_path, mode="deterministic") as src:
        props = src.properties()
        while len(frames) < max_frames:
            pkt = src.read()
            if pkt is None:
                break
            frames.append(pkt.image)
    if not frames:
        raise RuntimeError(f"No frames read from {video_path}")
    return frames, props.width, props.height, props.fps


def _run_combo(
    model,
    base_m1_cfg,
    frames: list,
    *,
    imgsz: int,
    far_roi_enabled: bool,
    warmup_iters: int,
) -> M1BenchRow:
    m1_cfg = replace(
        base_m1_cfg,
        imgsz=imgsz,
        far_roi=replace(base_m1_cfg.far_roi, enabled=far_roi_enabled),
    )
    detector = VehicleDetector(m1_cfg, model=model, warmup=False, stats_window=max(1, len(frames)))
    for i in range(max(1, warmup_iters)):
        detector.detect(frames[i % len(frames)])
    detector.rolling_stats.clear()

    dets_total = 0
    t0 = time.perf_counter()
    for img in frames:
        dets = detector.detect(img)
        dets_total += len(dets)
    elapsed = max(1e-9, time.perf_counter() - t0)
    st = detector.latency_stats
    n = len(frames)
    return M1BenchRow(
        imgsz=imgsz,
        far_roi=far_roi_enabled,
        frames=n,
        elapsed_s=elapsed,
        fps=n / elapsed,
        mean_ms=st.mean_ms,
        p50_ms=st.p50_ms,
        p95_ms=st.p95_ms,
        dets_total=dets_total,
        dets_per_frame=dets_total / n,
        device=detector.device,
    )


def _render_section(
    *,
    video_name: str,
    width: int,
    height: int,
    video_fps: float,
    conf: float,
    iou: float,
    device: str,
    model_name: str,
    rows: list[M1BenchRow],
    specs: dict[str, str],
) -> str:
    today = dt.date.today().isoformat()
    lines = [
        f"{_SECTION_PREFIX} ({today})",
        "",
        f"Clip: `{video_name}` ({width}x{height}, container fps={video_fps:.2f}), "
        f"frames={rows[0].frames}, model=`{model_name}`, device=`{device}`, "
        f"conf={conf:.2f}, iou={iou:.2f}.",
        "",
        f"Machine: {specs.get('OS', 'unknown')} | {specs.get('CPU', 'unknown')} | "
        f"RAM {specs.get('RAM', 'unknown')} | GPU {specs.get('GPU', 'unknown')} | "
        f"Python {specs.get('Python', 'unknown')}.",
        "",
        "| imgsz | far_roi | Frames | Elapsed (s) | FPS | Mean (ms) | p50 (ms) | p95 (ms) | Dets/frame |",
        "| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        roi_str = "on" if r.far_roi else "off"
        lines.append(
            f"| {r.imgsz} | {roi_str} | {r.frames} | {r.elapsed_s:.3f} | {r.fps:.2f} | "
            f"{r.mean_ms:.2f} | {r.p50_ms:.2f} | {r.p95_ms:.2f} | {r.dets_per_frame:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _upsert_benchmark_section(out_path: Path, section_md: str) -> None:
    if out_path.is_file():
        existing = out_path.read_text(encoding="utf-8")
        idx = existing.find(_SECTION_PREFIX)
        if idx != -1:
            base = existing[:idx].rstrip() + "\n\n"
        else:
            base = existing.rstrip() + "\n\n"
        out_path.write_text(base + section_md, encoding="utf-8")
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("# SOVA Benchmark Log\n\n" + section_md, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark M1 YOLOv8n detection speed")
    parser.add_argument("--video", type=Path, default=None, help="Video clip path")
    parser.add_argument("--max-frames", type=int, default=60, help="Frames per config (default: 60)")
    parser.add_argument("--warmup", type=int, default=3, help="Warm-up frames per config (default: 3)")
    parser.add_argument(
        "--imgsz",
        type=int,
        nargs="+",
        default=[480, 640, 960],
        help="Image sizes to benchmark (default: 480 640 960)",
    )
    parser.add_argument("--out", type=Path, default=Path("docs/BENCHMARK.md"))
    args = parser.parse_args()

    cfg = load_config()
    video_path = args.video if args.video is not None else _pick_default_video()
    print(f"Loading up to {args.max_frames} frames from {video_path}...")
    frames, width, height, video_fps = _load_frames(video_path, args.max_frames)
    print(f"Loaded {len(frames)} frames ({width}x{height}, fps={video_fps:.2f}).")

    model, model_path = load_yolo_weights(cfg.m1.model, auto_download=True)
    rows: list[M1BenchRow] = []
    for size in args.imgsz:
        for far_roi_enabled in (False, True):
            print(f"Benchmarking imgsz={size}, far_roi={'on' if far_roi_enabled else 'off'}...")
            row = _run_combo(
                model,
                cfg.m1,
                frames,
                imgsz=size,
                far_roi_enabled=far_roi_enabled,
                warmup_iters=args.warmup,
            )
            rows.append(row)
            print(
                f"  -> FPS={row.fps:.2f}, mean={row.mean_ms:.2f}ms, "
                f"p50={row.p50_ms:.2f}ms, p95={row.p95_ms:.2f}ms, "
                f"dets/frame={row.dets_per_frame:.2f}"
            )

    specs = collect_machine_specs()
    section_md = _render_section(
        video_name=video_path.name,
        width=width,
        height=height,
        video_fps=video_fps,
        conf=cfg.m1.conf,
        iou=cfg.m1.iou,
        device=rows[0].device if rows else "unknown",
        model_name=model_path.name,
        rows=rows,
        specs=specs,
    )
    _upsert_benchmark_section(args.out, section_md)
    print(f"\nUpdated {args.out}")
    print(section_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
