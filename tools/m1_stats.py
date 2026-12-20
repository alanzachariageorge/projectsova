"""Compute summary tracking statistics from an M1 JSONL log (`python -m sova m1-run`).

Usage:
    python tools/m1_stats.py logs/m1_<name>.jsonl [--short-frames 5]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

_HIST_BINS: list[tuple[str, int, int | None]] = [
    ("1-2", 1, 2),
    ("3-5", 3, 5),
    ("6-15", 6, 15),
    ("16-30", 16, 30),
    ("31-60", 31, 60),
    ("61+", 61, None),
]


@dataclass(frozen=True)
class TrackSummary:
    track_id: int
    cls_name: str
    first_active_frame: int
    last_active_frame: int
    active_span_frames: int
    hits: int


def compute_m1_stats(records: Sequence[dict[str, Any]], *, short_frames: int = 5) -> dict[str, Any]:
    """Compute M1 tracking sanity metrics from parsed M1Output JSONL records."""
    n_frames = len(records)
    if n_frames == 0:
        return {
            "n_frames": 0,
            "n_ok_frames": 0,
            "duration_s": 0.0,
            "total_detections": 0,
            "dets_per_frame": 0.0,
            "unique_tracks": 0,
            "tracks_per_minute": 0.0,
            "short_frames_thresh": int(short_frames),
            "very_short_tracks": 0,
            "very_short_fraction": 0.0,
            "lifetime_hist": {label: 0 for label, _, _ in _HIST_BINS},
            "mean_active_span_frames": 0.0,
            "max_active_span_frames": 0,
            "mean_hits": 0.0,
            "tracks": [],
        }

    times = [float(r["t"]) for r in records if "t" in r]
    duration_s = (max(times) - min(times)) if len(times) >= 2 else 0.0
    n_ok_frames = sum(1 for r in records if bool(r.get("ok", False)))
    total_detections = sum(int(r.get("n_detections", 0)) for r in records)

    # Track active (non-lost) frame spans and max hits per track_id.
    active_info: dict[int, dict[str, Any]] = {}
    for rec in records:
        fid = int(rec.get("frame_id", 0))
        for tr in rec.get("tracks", []):
            tid = int(tr["track_id"])
            state = str(tr.get("state", ""))
            hits = int(tr.get("hits", 0))
            if tid not in active_info:
                active_info[tid] = {
                    "cls_name": str(tr.get("cls_name", "unknown")),
                    "first_active": fid if state != "lost" else None,
                    "last_active": fid if state != "lost" else None,
                    "max_hits": hits,
                }
            entry = active_info[tid]
            if hits > entry["max_hits"]:
                entry["max_hits"] = hits
            if state != "lost":
                entry["cls_name"] = str(tr.get("cls_name", entry["cls_name"]))
                if entry["first_active"] is None or fid < entry["first_active"]:
                    entry["first_active"] = fid
                if entry["last_active"] is None or fid > entry["last_active"]:
                    entry["last_active"] = fid

    summaries: list[TrackSummary] = []
    for tid in sorted(active_info):
        entry = active_info[tid]
        if entry["first_active"] is not None and entry["last_active"] is not None:
            first_f = int(entry["first_active"])
            last_f = int(entry["last_active"])
            span = max(1, last_f - first_f + 1)
        else:
            first_f = 0
            last_f = 0
            span = max(1, int(entry["max_hits"]))
        summaries.append(
            TrackSummary(
                track_id=tid,
                cls_name=str(entry["cls_name"]),
                first_active_frame=first_f,
                last_active_frame=last_f,
                active_span_frames=span,
                hits=int(entry["max_hits"]),
            )
        )

    n_tracks = len(summaries)
    hist: dict[str, int] = {label: 0 for label, _, _ in _HIST_BINS}
    for s in summaries:
        for label, lo, hi in _HIST_BINS:
            if s.active_span_frames >= lo and (hi is None or s.active_span_frames <= hi):
                hist[label] += 1
                break

    very_short = sum(1 for s in summaries if s.active_span_frames <= short_frames)
    tracks_per_min = (n_tracks / (duration_s / 60.0)) if duration_s > 0.0 else 0.0
    mean_span = (sum(s.active_span_frames for s in summaries) / n_tracks) if n_tracks > 0 else 0.0
    max_span = max((s.active_span_frames for s in summaries), default=0)
    mean_hits = (sum(s.hits for s in summaries) / n_tracks) if n_tracks > 0 else 0.0

    return {
        "n_frames": n_frames,
        "n_ok_frames": n_ok_frames,
        "duration_s": duration_s,
        "total_detections": total_detections,
        "dets_per_frame": total_detections / n_frames,
        "unique_tracks": n_tracks,
        "tracks_per_minute": tracks_per_min,
        "short_frames_thresh": int(short_frames),
        "very_short_tracks": very_short,
        "very_short_fraction": (very_short / n_tracks) if n_tracks > 0 else 0.0,
        "lifetime_hist": hist,
        "mean_active_span_frames": mean_span,
        "max_active_span_frames": max_span,
        "mean_hits": mean_hits,
        "tracks": summaries,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def format_report(path: Path, stats: dict[str, Any]) -> str:
    n_tracks = int(stats["unique_tracks"])
    hist: dict[str, int] = stats["lifetime_hist"]
    max_bin = max(hist.values(), default=0)
    lines = [
        f"M1 Tracking Stats: {path}",
        f"  Frames:            {stats['n_frames']} (ok={stats['n_ok_frames']})",
        f"  Duration:          {stats['duration_s']:.2f} s",
        f"  Detections/frame:  {stats['dets_per_frame']:.2f} (total={stats['total_detections']})",
        f"  Unique tracks:     {n_tracks}",
        f"  Tracks/minute:     {stats['tracks_per_minute']:.2f}"
        if stats["duration_s"] > 0.0
        else "  Tracks/minute:     n/a (duration <= 0 s)",
        f"  Active span (fr):  mean={stats['mean_active_span_frames']:.2f}, max={stats['max_active_span_frames']}",
        f"  Hits per track:    mean={stats['mean_hits']:.2f}",
        (
            f"  Very short tracks (<= {stats['short_frames_thresh']} frames, fragmentation proxy): "
            f"{stats['very_short_tracks']} / {n_tracks} "
            f"({stats['very_short_fraction'] * 100.0:.1f}%)"
        ),
        "  Track-lifetime histogram (active span in frames):",
    ]
    for label, _, _ in _HIST_BINS:
        count = hist[label]
        bar_len = int(round((count / max_bin) * 24)) if max_bin > 0 else 0
        pct = (count / n_tracks * 100.0) if n_tracks > 0 else 0.0
        lines.append(f"    {label:>5}: {count:4d} ({pct:5.1f}%)  {'#' * bar_len}")
    lines.append(
        "  NOTE: Short-track count is ONLY a fragmentation proxy. "
        "Real ID-switch measurement requires ground-truth annotations (Day 16)."
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute M1 tracking statistics from a JSONL file.")
    parser.add_argument("jsonl", type=Path, help="Path to JSONL output from `python -m sova m1-run`")
    parser.add_argument(
        "--short-frames",
        type=int,
        default=5,
        help="Threshold (frames) below or equal to which a track counts as very short (default: 5)",
    )
    args = parser.parse_args(argv)

    if not args.jsonl.is_file():
        print(f"Error: file not found: {args.jsonl}")
        return 1

    records = load_jsonl(args.jsonl)
    stats = compute_m1_stats(records, short_frames=args.short_frames)
    print(format_report(args.jsonl, stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
