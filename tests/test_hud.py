"""Tests for OpenCV HUD drawing helpers and key handling."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from sova.pipeline.hud import (
    ACTION_NONE,
    ACTION_PAUSE,
    ACTION_QUIT,
    ACTION_SNAPSHOT,
    ACTION_STEP,
    COLOR_GREEN,
    COLOR_RED,
    COLOR_WHITE,
    DECISION_COLORS,
    draw_fps_latency,
    draw_recording_indicator,
    draw_state_banner,
    draw_text_panel,
    handle_hud_key,
)
from sova.timing import TimingStats
from sova.types import Decision


def test_decision_color_constants() -> None:
    assert DECISION_COLORS[Decision.SAFE] == COLOR_GREEN
    assert DECISION_COLORS[Decision.UNSAFE] == COLOR_RED
    assert DECISION_COLORS[Decision.UNCERTAIN] == COLOR_WHITE


def test_draw_helpers_modify_frame_without_error() -> None:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    stats = {"read": TimingStats(count=5, mean_ms=2.1, p50_ms=2.0, p95_ms=3.0, min_ms=1.5, max_ms=3.2)}

    draw_text_panel(frame, ["line 1", "line 2"], title="INFO", origin=(10, 10))
    draw_fps_latency(frame, 30.0, latency_ms=2.5, stage_stats=stats, origin=(10, 120))
    draw_recording_indicator(frame, elapsed_s=3.4, frames=102, blink_on=True)
    draw_state_banner(frame, label="UNCERTAIN", color=COLOR_WHITE)

    assert frame.shape == (360, 640, 3)
    assert frame.dtype == np.uint8
    assert np.any(frame > 0)


def test_draw_helpers_handle_tiny_frame() -> None:
    tiny = np.zeros((16, 16, 3), dtype=np.uint8)
    draw_text_panel(tiny, ["hello"], origin=(2, 2))
    draw_recording_indicator(tiny, elapsed_s=1.0, frames=1)
    draw_state_banner(tiny, label="UNCERTAIN", color=COLOR_WHITE, height=56)
    assert tiny.shape == (16, 16, 3)


def test_handle_hud_keys_and_snapshot(tmp_path: Path) -> None:
    assert handle_hud_key(-1) == (ACTION_NONE, None)
    assert handle_hud_key(ord("q")) == (ACTION_QUIT, None)
    assert handle_hud_key(ord("Q")) == (ACTION_QUIT, None)
    assert handle_hud_key(ord(" ")) == (ACTION_PAUSE, None)
    assert handle_hud_key(ord(".")) == (ACTION_STEP, None)
    assert handle_hud_key(ord("x")) == (ACTION_NONE, None)

    frame = np.full((64, 96, 3), 120, dtype=np.uint8)
    action, saved = handle_hud_key(ord("s"), frame=frame, snapshot_dir=tmp_path, prefix="test")
    assert action == ACTION_SNAPSHOT
    assert saved is not None and saved.is_file()
    loaded = cv2.imread(str(saved))
    assert loaded is not None and loaded.shape == (64, 96, 3)
