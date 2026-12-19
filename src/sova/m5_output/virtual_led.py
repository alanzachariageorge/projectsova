"""OpenCV virtual rear-LED indicator display for testing without ESP32 hardware."""

from __future__ import annotations

import cv2
import numpy as np

from sova.pipeline.hud import (
    ACTION_QUIT,
    COLOR_BLACK,
    COLOR_GREEN,
    COLOR_PANEL_BG,
    COLOR_RED,
    COLOR_TEXT,
    COLOR_WHITE,
    handle_hud_key,
)
from sova.types import Led

_LED_COLORS: dict[Led, tuple[int, int, int]] = {
    Led.GREEN: COLOR_GREEN,
    Led.RED: COLOR_RED,
    Led.WHITE: COLOR_WHITE,
}

_LED_SUBTITLES: dict[Led, str] = {
    Led.GREEN: "ADVISORY ONLY - NOT A GUARANTEE",
    Led.RED: "DO NOT OVERTAKE - HAZARD / UNSAFE",
    Led.WHITE: "UNCERTAIN - DEFAULT / FAIL-SAFE",
}

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _contrast_fg(bg_bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    b, g, r = bg_bgr
    luminance = 0.114 * b + 0.587 * g + 0.299 * r
    return COLOR_BLACK if luminance > 150.0 else COLOR_WHITE


class VirtualLedDisplay:
    """Renders a large virtual LED status panel in OpenCV (or headless)."""

    def __init__(
        self,
        *,
        window_name: str = "SOVA Virtual LED (M5)",
        width: int = 560,
        height: int = 420,
        headless: bool = False,
    ) -> None:
        if width < 160 or height < 160:
            raise ValueError(f"Display size too small: {width}x{height}")
        self.window_name = window_name
        self.width = int(width)
        self.height = int(height)
        self.headless = bool(headless)
        self._window_open = False

    def render(
        self,
        led: Led,
        *,
        last_cmd_age_ms: float | None = None,
        link_status: str = "DISCONNECTED",
        frames_sent: int | None = None,
        acks_received: int | None = None,
        note: str = "",
    ) -> np.ndarray:
        """Render the virtual LED panel into a BGR uint8 numpy image."""
        canvas = np.full((self.height, self.width, 3), COLOR_PANEL_BG, dtype=np.uint8)
        bg = _LED_COLORS.get(led, COLOR_WHITE)
        fg = _contrast_fg(bg)

        pad = 24
        info_h = 112
        panel_y1 = pad
        panel_y2 = self.height - info_h - pad
        cv2.rectangle(canvas, (pad, panel_y1), (self.width - pad, panel_y2), bg, thickness=-1)
        cv2.rectangle(
            canvas,
            (pad, panel_y1),
            (self.width - pad, panel_y2),
            (80, 80, 80),
            thickness=2,
        )

        # Centered state name inside LED panel
        label = led.value
        font_scale = 2.0
        thickness = 4
        (lw, lh), _ = cv2.getTextSize(label, _FONT, font_scale, thickness)
        tx = max(pad + 8, (self.width - lw) // 2)
        ty = panel_y1 + (panel_y2 - panel_y1 + lh) // 2 - 12
        cv2.putText(canvas, label, (tx, ty), _FONT, font_scale, fg, thickness, cv2.LINE_AA)

        # Advisory subtitle (never claims safe to overtake)
        subtitle = _LED_SUBTITLES.get(led, _LED_SUBTITLES[Led.WHITE])
        sub_scale = 0.50
        (sw, _sh), _ = cv2.getTextSize(subtitle, _FONT, sub_scale, 1)
        sx = max(pad + 8, (self.width - sw) // 2)
        sy = min(panel_y2 - 14, ty + 34)
        cv2.putText(canvas, subtitle, (sx, sy), _FONT, sub_scale, fg, 1, cv2.LINE_AA)

        # Bottom telemetry block
        age_str = "none" if last_cmd_age_ms is None else f"{last_cmd_age_ms:6.1f} ms"
        lines = [
            f"Link status : {link_status}",
            f"Last cmd age: {age_str}",
        ]
        if frames_sent is not None or acks_received is not None:
            tx_s = "-" if frames_sent is None else str(frames_sent)
            rx_s = "-" if acks_received is None else str(acks_received)
            lines.append(f"Frames / ACK: {tx_s} / {rx_s}")
        if note:
            lines.append(note)

        cursor_y = panel_y2 + 30
        for line in lines:
            cv2.putText(
                canvas,
                line,
                (pad, cursor_y),
                _FONT,
                0.55,
                COLOR_TEXT,
                1,
                cv2.LINE_AA,
            )
            cursor_y += 24

        return canvas

    def show(
        self,
        led: Led,
        *,
        last_cmd_age_ms: float | None = None,
        link_status: str = "DISCONNECTED",
        frames_sent: int | None = None,
        acks_received: int | None = None,
        note: str = "",
        wait_ms: int = 1,
    ) -> bool:
        """Render and display the frame. Returns False if user pressed quit."""
        frame = self.render(
            led,
            last_cmd_age_ms=last_cmd_age_ms,
            link_status=link_status,
            frames_sent=frames_sent,
            acks_received=acks_received,
            note=note,
        )
        if self.headless:
            return True
        if not self._window_open:
            cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
            self._window_open = True
        cv2.imshow(self.window_name, frame)
        key = cv2.waitKey(max(1, int(wait_ms)))
        action, _ = handle_hud_key(key, frame=frame, prefix="virtual_led")
        return action != ACTION_QUIT

    def close(self) -> None:
        if self._window_open:
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                pass
            self._window_open = False
