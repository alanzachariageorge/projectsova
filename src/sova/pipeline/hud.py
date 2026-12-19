"""Reusable OpenCV HUD drawing helpers and keyboard controls."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from sova.timing import TimingStats
from sova.types import Decision

# BGR colour constants for OpenCV rendering.
COLOR_GREEN: tuple[int, int, int] = (46, 184, 46)
COLOR_RED: tuple[int, int, int] = (32, 32, 220)
COLOR_WHITE: tuple[int, int, int] = (240, 240, 240)
COLOR_BLACK: tuple[int, int, int] = (18, 18, 18)
COLOR_TEXT: tuple[int, int, int] = (245, 245, 245)
COLOR_REC: tuple[int, int, int] = (0, 0, 235)
COLOR_PANEL_BG: tuple[int, int, int] = (24, 24, 24)

DECISION_COLORS: dict[Decision, tuple[int, int, int]] = {
    Decision.SAFE: COLOR_GREEN,
    Decision.UNSAFE: COLOR_RED,
    Decision.UNCERTAIN: COLOR_WHITE,
}

# Standard HUD key action names.
ACTION_NONE = "none"
ACTION_QUIT = "quit"
ACTION_PAUSE = "pause"
ACTION_STEP = "step"
ACTION_SNAPSHOT = "snapshot"

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _banner_text_color(bg_bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    """Choose dark or light text for readable contrast against bg_bgr."""
    b, g, r = bg_bgr
    luminance = 0.114 * b + 0.587 * g + 0.299 * r
    return COLOR_BLACK if luminance > 150.0 else COLOR_WHITE


def draw_text_panel(
    frame: np.ndarray,
    lines: Sequence[str],
    *,
    origin: tuple[int, int] = (12, 12),
    bg_alpha: float = 0.60,
    font_scale: float = 0.55,
    thickness: int = 1,
    padding: int = 10,
    line_gap: int = 6,
    text_color: tuple[int, int, int] = COLOR_TEXT,
    bg_color: tuple[int, int, int] = COLOR_PANEL_BG,
    title: str | None = None,
) -> np.ndarray:
    """Draw a semi-transparent text panel on frame (in place) and return it."""
    all_lines = [title, *lines] if title else list(lines)
    if not all_lines:
        return frame

    h, w = frame.shape[:2]
    max_text_w = 0
    line_heights: list[int] = []
    baselines: list[int] = []
    for text in all_lines:
        (tw, th), baseline = cv2.getTextSize(text, _FONT, font_scale, thickness)
        max_text_w = max(max_text_w, tw)
        line_heights.append(th)
        baselines.append(baseline)

    panel_w = max_text_w + 2 * padding
    panel_h = sum(line_heights) + line_gap * (len(all_lines) - 1) + 2 * padding

    x1 = max(0, origin[0])
    y1 = max(0, origin[1])
    x2 = min(w, x1 + panel_w)
    y2 = min(h, y1 + panel_h)
    if x2 <= x1 or y2 <= y1:
        return frame

    alpha = float(max(0.0, min(1.0, bg_alpha)))
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, bg_color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)

    cursor_y = y1 + padding
    for idx, text in enumerate(all_lines):
        cursor_y += line_heights[idx]
        cv2.putText(
            frame,
            text,
            (x1 + padding, cursor_y),
            _FONT,
            font_scale,
            text_color,
            thickness + (1 if title and idx == 0 else 0),
            cv2.LINE_AA,
        )
        cursor_y += line_gap

    return frame


def draw_fps_latency(
    frame: np.ndarray,
    fps: float,
    *,
    latency_ms: float | None = None,
    stage_stats: Mapping[str, TimingStats] | None = None,
    extra_lines: Sequence[str] = (),
    origin: tuple[int, int] = (12, 12),
) -> np.ndarray:
    """Draw FPS, latency, and optional per-stage p50/p95 stats."""
    lines: list[str] = [f"FPS: {fps:5.1f}"]
    if latency_ms is not None:
        lines.append(f"Latency: {latency_ms:6.1f} ms")
    if stage_stats:
        for name, st in stage_stats.items():
            if st.count > 0:
                lines.append(
                    f"{name}: {st.mean_ms:.1f}ms (p50 {st.p50_ms:.1f} / p95 {st.p95_ms:.1f})"
                )
    lines.extend(extra_lines)
    return draw_text_panel(frame, lines, origin=origin, title="SOVA")


def draw_state_banner(
    frame: np.ndarray,
    label: str = "UNCERTAIN",
    *,
    color: tuple[int, int, int] = COLOR_WHITE,
    subtitle: str = "ADVISORY ONLY - NOT A GUARANTEE",
    height: int = 56,
    position: str = "bottom",
) -> np.ndarray:
    """Draw a prominent state banner placeholder at the bottom or top of frame."""
    h, w = frame.shape[:2]
    banner_h = min(max(24, height), h)
    if position == "top":
        y1, y2 = 0, banner_h
    else:
        y1, y2 = h - banner_h, h

    cv2.rectangle(frame, (0, y1), (w, y2), color, thickness=-1)
    fg = _banner_text_color(color)

    font_scale = max(0.55, min(1.1, banner_h / 56.0 * 0.95))
    (lw, lh), _ = cv2.getTextSize(label, _FONT, font_scale, 2)
    text_x = max(12, (w - lw) // 2)
    if subtitle:
        text_y = y1 + max(lh + 4, int(banner_h * 0.52))
        cv2.putText(frame, label, (text_x, text_y), _FONT, font_scale, fg, 2, cv2.LINE_AA)
        sub_scale = max(0.35, font_scale * 0.45)
        (sw, _sh), _ = cv2.getTextSize(subtitle, _FONT, sub_scale, 1)
        sub_x = max(12, (w - sw) // 2)
        sub_y = min(y2 - 6, text_y + int(banner_h * 0.34))
        cv2.putText(frame, subtitle, (sub_x, sub_y), _FONT, sub_scale, fg, 1, cv2.LINE_AA)
    else:
        text_y = y1 + (banner_h + lh) // 2
        cv2.putText(frame, label, (text_x, text_y), _FONT, font_scale, fg, 2, cv2.LINE_AA)

    return frame


def draw_recording_indicator(
    frame: np.ndarray,
    *,
    elapsed_s: float = 0.0,
    frames: int = 0,
    blink_on: bool = True,
) -> np.ndarray:
    """Draw a top-right REC badge while recording."""
    h, w = frame.shape[:2]
    text = f"REC  {elapsed_s:5.1f}s  ({frames} f)"
    font_scale = 0.6
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, _FONT, font_scale, thickness)
    pad = 10
    dot_r = 7
    box_w = tw + 2 * pad + dot_r * 2 + 8
    box_h = th + 2 * pad
    x2 = w - 12
    x1 = max(0, x2 - box_w)
    y1 = 12
    y2 = min(h, y1 + box_h)
    if x2 <= x1 or y2 <= y1:
        return frame

    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, COLOR_PANEL_BG, dtype=np.uint8)
    cv2.addWeighted(overlay, 0.72, roi, 0.28, 0.0, dst=roi)

    center = (x1 + pad + dot_r, (y1 + y2) // 2)
    dot_color = COLOR_REC if blink_on else (80, 80, 80)
    cv2.circle(frame, center, dot_r, dot_color, thickness=-1, lineType=cv2.LINE_AA)
    cv2.putText(
        frame,
        text,
        (x1 + pad + dot_r * 2 + 8, y1 + pad + th),
        _FONT,
        font_scale,
        COLOR_TEXT,
        thickness,
        cv2.LINE_AA,
    )
    return frame


def save_snapshot(
    frame: np.ndarray,
    snapshot_dir: str | Path = "logs/snapshots",
    prefix: str = "snapshot",
) -> Path:
    """Save a BGR frame as a PNG snapshot and return the written path."""
    out_dir = Path(snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = out_dir / f"{prefix}_{stamp}.png"
    counter = 1
    while candidate.exists():
        candidate = out_dir / f"{prefix}_{stamp}_{counter:02d}.png"
        counter += 1
    ok = cv2.imwrite(str(candidate), frame)
    if not ok:
        raise OSError(f"Failed to write snapshot to {candidate}")
    return candidate


def handle_hud_key(
    key_code: int,
    *,
    frame: np.ndarray | None = None,
    snapshot_dir: str | Path = "logs/snapshots",
    prefix: str = "snapshot",
) -> tuple[str, Path | None]:
    """Interpret an OpenCV waitKey code for HUD controls.

    Keys: q quit, space pause, . step one frame, s save snapshot.
    """
    if key_code < 0:
        return ACTION_NONE, None
    key = key_code & 0xFF
    if key in (ord("q"), ord("Q")):
        return ACTION_QUIT, None
    if key == ord(" "):
        return ACTION_PAUSE, None
    if key == ord("."):
        return ACTION_STEP, None
    if key in (ord("s"), ord("S")):
        saved = save_snapshot(frame, snapshot_dir=snapshot_dir, prefix=prefix) if frame is not None else None
        return ACTION_SNAPSHOT, saved
    return ACTION_NONE, None
