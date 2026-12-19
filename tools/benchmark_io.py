"""Measure FrameSource read throughput for a video file and optional camera.

Writes machine specs and real measured numbers to docs/BENCHMARK.md.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sova.config import load_config
from sova.io.sources import CameraSource, FileSource
from sova.timing import RollingStats, StageTimer


@dataclass(frozen=True)
class BenchRow:
    source: str
    resolution: str
    frames: int
    elapsed_s: float
    fps: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    drops: int
    note: str = ""


def _total_ram_gb() -> str:
    try:
        if sys.platform == "win32":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return f"{stat.ullTotalPhys / (1024**3):.1f} GB"
        elif Path("/proc/meminfo").is_file():
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return f"{kb / (1024**2):.1f} GB"
    except Exception:
        pass
    return "unknown"


def _windows_cim_field(cls: str, prop: str) -> str | None:
    if sys.platform != "win32":
        return None
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", f"(Get-CimInstance {cls}).{prop}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        return "; ".join(lines) if lines else None
    except Exception:
        return None


def collect_machine_specs() -> dict[str, str]:
    cpu = _windows_cim_field("Win32_Processor", "Name") or platform.processor() or "unknown"
    cores = str(os.cpu_count() or "unknown")
    gpu = "unknown"
    try:
        import torch

        if torch.cuda.is_available():
            gpu = f"CUDA: {torch.cuda.get_device_name(0)}"
        else:
            win_gpu = _windows_cim_field("Win32_VideoController", "Name")
            gpu = f"{win_gpu} (PyTorch CUDA unavailable)" if win_gpu else "none (CPU only)"
    except Exception:
        win_gpu = _windows_cim_field("Win32_VideoController", "Name")
        gpu = win_gpu or "unknown"

    return {
        "OS": platform.platform(),
        "CPU": f"{cpu} ({cores} logical cores)",
        "RAM": _total_ram_gb(),
        "GPU": gpu,
        "Python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "OpenCV": cv2.__version__,
        "NumPy": np.__version__,
    }


def _make_synthetic_video(path: Path, width: int = 1280, height: int = 720, frames: int = 150) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Could not create synthetic video for benchmark")
    try:
        for i in range(frames):
            img = np.full((height, width, 3), (i * 2) % 255, dtype=np.uint8)
            cv2.putText(
                img,
                f"frame {i}",
                (40, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3,
            )
            writer.write(img)
    finally:
        writer.release()
    return path


def bench_file(video_path: Path, max_frames: int, label: str | None = None) -> BenchRow:
    stats = RollingStats(window_size=max(1, max_frames))
    src = FileSource(video_path, mode="deterministic")
    with src:
        props = src.properties()
        frames = 0
        t0 = time.perf_counter()
        while frames < max_frames:
            with StageTimer("read", stats=stats):
                pkt = src.read()
            if pkt is None:
                break
            frames += 1
        elapsed = max(1e-9, time.perf_counter() - t0)
        st = stats.stats()
        return BenchRow(
            source=label or f"FileSource ({video_path.name})",
            resolution=f"{props.width}x{props.height}",
            frames=frames,
            elapsed_s=elapsed,
            fps=frames / elapsed,
            mean_ms=st.mean_ms,
            p50_ms=st.p50_ms,
            p95_ms=st.p95_ms,
            drops=src.dropped_frames,
            note=f"container fps={props.fps:.2f}, mode=deterministic",
        )


def _camera_available(index: int, timeout_s: float = 3.0) -> bool:
    code = (
        "import sys, cv2; "
        f"cap = cv2.VideoCapture({index}, cv2.CAP_DSHOW) if sys.platform == 'win32' else cv2.VideoCapture({index}); "
        "ok = cap.isOpened(); "
        "cap.release() if ok else None; "
        "sys.exit(0 if ok else 3)"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", code], timeout=timeout_s, check=False)
        return proc.returncode == 0
    except Exception:
        return False


def bench_camera(index: int, max_frames: int) -> BenchRow | None:
    if not _camera_available(index):
        return None
    cfg = load_config()
    stats = RollingStats(window_size=max(1, max_frames))
    src = CameraSource(index=index, source_config=cfg.source, queue_size=cfg.pipeline.queue_size)
    with src:
        props = src.properties()
        frames = 0
        t0 = time.perf_counter()
        while frames < max_frames:
            with StageTimer("read", stats=stats):
                pkt = src.read()
            if pkt is None:
                break
            frames += 1
        elapsed = max(1e-9, time.perf_counter() - t0)
        st = stats.stats()
        return BenchRow(
            source=f"CameraSource (index {index}, {props.backend})",
            resolution=f"{props.width}x{props.height}",
            frames=frames,
            elapsed_s=elapsed,
            fps=frames / elapsed,
            mean_ms=st.mean_ms,
            p50_ms=st.p50_ms,
            p95_ms=st.p95_ms,
            drops=src.dropped_frames,
            note=f"reported fps={props.fps:.2f}, queue_size={cfg.pipeline.queue_size}",
        )


def render_markdown(specs: dict[str, str], rows: list[BenchRow], camera_note: str) -> str:
    today = dt.date.today().isoformat()
    lines: list[str] = [
        "# SOVA Benchmark Log",
        "",
        "All numbers below are from real executions on this machine.",
        "",
        "## Machine specs",
        "",
        "| Field | Value |",
        "| --- | --- |",
    ]
    for k, v in specs.items():
        lines.append(f"| {k} | {v} |")

    lines.extend(
        [
            "",
            f"## Day 2 — Video I/O throughput ({today})",
            "",
            "| Source | Resolution | Frames | Elapsed (s) | Read FPS | Mean (ms) | p50 (ms) | p95 (ms) | Drops | Note |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in rows:
        lines.append(
            f"| {r.source} | {r.resolution} | {r.frames} | {r.elapsed_s:.3f} | "
            f"{r.fps:.1f} | {r.mean_ms:.2f} | {r.p50_ms:.2f} | {r.p95_ms:.2f} | "
            f"{r.drops} | {r.note} |"
        )
    lines.extend(["", f"Camera probe: {camera_note}", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark SOVA FrameSource I/O throughput")
    parser.add_argument("--video", type=Path, default=None, help="Video file to benchmark")
    parser.add_argument("--max-frames", type=int, default=300, help="Frames to read per file")
    parser.add_argument("--camera", type=int, default=0, help="Camera index to probe/benchmark")
    parser.add_argument("--camera-frames", type=int, default=120, help="Frames to read from camera")
    parser.add_argument("--out", type=Path, default=Path("docs/BENCHMARK.md"))
    args = parser.parse_args()

    specs = collect_machine_specs()
    rows: list[BenchRow] = []

    video_path = args.video
    if video_path is None:
        raw_dir = Path("data/raw")
        mp4s = sorted(raw_dir.glob("*.mp4")) if raw_dir.is_dir() else []
        if mp4s:
            video_path = mp4s[0]

    if video_path is not None and video_path.is_file():
        rows.append(bench_file(video_path, max_frames=args.max_frames))

    with tempfile.TemporaryDirectory() as tmp:
        syn = _make_synthetic_video(Path(tmp) / "synthetic_720p.mp4", 1280, 720, min(150, args.max_frames))
        rows.append(bench_file(syn, max_frames=args.max_frames, label="FileSource (synthetic 720p)"))

    cam_row = bench_camera(args.camera, args.camera_frames)
    if cam_row is not None:
        rows.append(cam_row)
        camera_note = f"camera index {args.camera} measured ({cam_row.frames} frames)"
    else:
        camera_note = f"camera index {args.camera} not detected or failed to open; skipped"

    md = render_markdown(specs, rows, camera_note)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(md)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
