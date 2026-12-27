"""M1 vehicle detector wrapping Ultralytics YOLO with optional far-ROI pass."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from sova.config import FarRoiConfig, M1Config, SovaConfig
from sova.io.sources import create_source
from sova.pipeline.hud import (
    ACTION_PAUSE,
    ACTION_QUIT,
    ACTION_STEP,
    COLOR_BLACK,
    COLOR_WHITE,
    draw_fps_latency,
    draw_state_banner,
    handle_hud_key,
)
from sova.timing import FpsMeter, RollingStats, StageTimer, StageTimers, TimingStats
from sova.types import Detection, FramePacket

logger = logging.getLogger("sova.m1_perception.detector")

_FONT = cv2.FONT_HERSHEY_SIMPLEX

# Distinct BGR colours for vehicle overlay boxes (display only).
_DEFAULT_BOX_COLOR: tuple[int, int, int] = (255, 190, 0)
_CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "car": (255, 180, 40),
    "motorcycle": (0, 215, 255),
    "bus": (255, 100, 180),
    "truck": (60, 140, 255),
}
_FAR_ROI_COLOR: tuple[int, int, int] = (255, 255, 0)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_model_path(model_spec: str) -> Path:
    """Resolve model path, anchoring relative paths to the repository root if needed."""
    candidate = Path(model_spec)
    if candidate.is_absolute():
        return candidate
    if candidate.is_file():
        return candidate
    return _repo_root() / candidate


def resolve_device(device: str) -> str:
    """Resolve configured device string ('auto' -> 'cuda' if available else 'cpu')."""
    spec = device.strip().lower()
    if spec == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    if spec.startswith("cuda"):
        try:
            import torch

            if not torch.cuda.is_available():
                logger.warning("CUDA requested (%r) but unavailable; falling back to cpu.", device)
                return "cpu"
        except Exception:
            logger.warning("PyTorch CUDA check failed; falling back to cpu.")
            return "cpu"
        return spec
    return spec


def resolve_class_ids(
    names: Mapping[int, str] | Sequence[str],
    target_classes: Sequence[str],
) -> dict[int, str]:
    """Resolve class names to integer IDs using model.names (never hard-coded).

    Matching is case-insensitive. Raises ValueError if any configured class name
    cannot be found in model.names.
    """
    if isinstance(names, Mapping):
        id_to_name = {int(k): str(v) for k, v in names.items()}
    else:
        id_to_name = {int(i): str(v) for i, v in enumerate(names)}

    lower_to_id: dict[str, int] = {v.strip().lower(): k for k, v in id_to_name.items()}
    resolved: dict[int, str] = {}
    missing: list[str] = []
    for cls_name in target_classes:
        key = cls_name.strip().lower()
        if key not in lower_to_id:
            missing.append(cls_name)
            continue
        cls_id = lower_to_id[key]
        resolved[cls_id] = id_to_name[cls_id]

    if missing:
        raise ValueError(
            f"Configured m1.classes entry/entries not found in model.names: {missing}. "
            f"Available sample: {list(id_to_name.values())[:20]}"
        )
    if not resolved:
        raise ValueError("No target classes resolved from model.names.")
    return resolved


def clip_xyxy(
    xyxy: Sequence[float],
    width: int,
    height: int,
) -> tuple[float, float, float, float] | None:
    """Clip a bounding box (x1, y1, x2, y2) to [0, width] x [0, height].

    Returns None if the clipped box has non-positive width or height.
    """
    if width <= 0 or height <= 0:
        return None
    x1 = max(0.0, min(float(width), float(xyxy[0])))
    y1 = max(0.0, min(float(height), float(xyxy[1])))
    x2 = max(0.0, min(float(width), float(xyxy[2])))
    y2 = max(0.0, min(float(height), float(xyxy[3])))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def compute_far_roi_rect(
    frame_w: int,
    frame_h: int,
    far_roi: FarRoiConfig,
) -> tuple[int, int, int, int] | None:
    """Convert normalized far-ROI config into integer pixel rect (x1, y1, x2, y2)."""
    if frame_w <= 0 or frame_h <= 0:
        return None
    rx1 = max(0, min(frame_w, int(round(far_roi.x * frame_w))))
    ry1 = max(0, min(frame_h, int(round(far_roi.y * frame_h))))
    rx2 = max(0, min(frame_w, int(round((far_roi.x + far_roi.w) * frame_w))))
    ry2 = max(0, min(frame_h, int(round((far_roi.y + far_roi.h) * frame_h))))
    if rx2 <= rx1 or ry2 <= ry1:
        return None
    return (rx1, ry1, rx2, ry2)


def _iou_matrix(boxes: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix for boxes of shape (N, 4) in xyxy format."""
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    ix1 = np.maximum(x1[:, None], x1[None, :])
    iy1 = np.maximum(y1[:, None], y1[None, :])
    ix2 = np.minimum(x2[:, None], x2[None, :])
    iy2 = np.minimum(y2[:, None], y2[None, :])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    union = areas[:, None] + areas[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def nms_detections(
    detections: Sequence[Detection],
    iou_thresh: float,
) -> list[Detection]:
    """Class-aware greedy NMS returning detections sorted by descending confidence."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d.conf, reverse=True)
    if len(ordered) == 1:
        return ordered

    kept: list[Detection] = []
    by_class: dict[int, list[Detection]] = {}
    for det in ordered:
        by_class.setdefault(det.cls_id, []).append(det)

    for cls_dets in by_class.values():
        boxes = np.asarray([d.xyxy for d in cls_dets], dtype=np.float64)
        ious = _iou_matrix(boxes)
        suppressed = np.zeros(len(cls_dets), dtype=bool)
        for i in range(len(cls_dets)):
            if suppressed[i]:
                continue
            kept.append(cls_dets[i])
            suppressed |= ious[i] > iou_thresh
            suppressed[i] = True

    kept.sort(key=lambda d: d.conf, reverse=True)
    return kept


def _to_numpy(arr: Any) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    if hasattr(arr, "numpy"):
        arr = arr.numpy()
    return np.asarray(arr)


def _manual_download_hint(model_path: Path) -> str:
    return (
        f"Could not download YOLO weights to '{model_path}'. "
        f"Place '{model_path.name}' manually at '{model_path}' "
        f"(for example download from Ultralytics assets release for {model_path.name}), "
        f"then re-run."
    )


def load_yolo_weights(model_spec: str, *, auto_download: bool = True) -> tuple[Any, Path]:
    """Load an Ultralytics YOLO model from model_spec, downloading once into models/ if absent."""
    model_path = resolve_model_path(model_spec)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    if not model_path.is_file():
        if not auto_download:
            raise FileNotFoundError(
                f"Model weights not found at '{model_path}'. {_manual_download_hint(model_path)}"
            )
        logger.info("Weights not found at %s; attempting one-time download via Ultralytics...", model_path)
        try:
            from ultralytics.utils.downloads import attempt_download_asset

            downloaded = Path(attempt_download_asset(str(model_path)))
            if not model_path.is_file() and downloaded.is_file():
                model_path = downloaded
        except Exception as exc:
            raise RuntimeError(f"{_manual_download_hint(model_path)} Error: {exc}") from exc

        if not model_path.is_file():
            raise RuntimeError(_manual_download_hint(model_path))

    from ultralytics import YOLO

    return YOLO(str(model_path), verbose=False), model_path


class VehicleDetector:
    """YOLOv8 vehicle detector with class resolution, clipping, timing, and optional far-ROI."""

    def __init__(
        self,
        m1_config: M1Config,
        *,
        model: Any | None = None,
        timers: StageTimers | None = None,
        warmup: bool = True,
        auto_download: bool = True,
        stats_window: int = 120,
    ) -> None:
        self.config = m1_config
        self.device = resolve_device(m1_config.device)
        self.use_half = self.device.startswith("cuda")
        self.model_path: Path | None = None

        if model is None:
            self._model, self.model_path = load_yolo_weights(
                m1_config.model, auto_download=auto_download
            )
        else:
            self._model = model

        names = getattr(self._model, "names", None)
        if not names:
            raise ValueError("Loaded YOLO model exposes no class names (model.names is empty).")
        self.class_id_to_name: dict[int, str] = resolve_class_ids(names, m1_config.classes)
        self.class_ids: list[int] = sorted(self.class_id_to_name.keys())

        if timers is not None:
            self._latency_stats = timers.get("m1_detect")
        else:
            self._latency_stats = RollingStats(window_size=stats_window)

        self.last_latency_ms: float = 0.0
        self.last_far_roi_rect: tuple[int, int, int, int] | None = None

        logger.info(
            "VehicleDetector ready: model=%s device=%s half=%s imgsz=%d conf=%.2f iou=%.2f "
            "far_roi=%s classes=%s",
            self.model_path or "<injected>",
            self.device,
            self.use_half,
            self.config.imgsz,
            self.config.conf,
            self.config.iou,
            self.config.far_roi.enabled,
            self.class_id_to_name,
        )

        if warmup:
            self.warmup()

    @property
    def latency_stats(self) -> TimingStats:
        return self._latency_stats.stats()

    @property
    def rolling_stats(self) -> RollingStats:
        return self._latency_stats

    def warmup(self) -> None:
        """Run one dummy inference pass to initialise lazy kernels/buffers."""
        size = int(self.config.imgsz)
        dummy = np.zeros((size, size, 3), dtype=np.uint8)
        self._predict_raw(dummy, conf=self.config.conf)

    def _predict_raw(self, image: np.ndarray, *, conf: float) -> list[Any]:
        kwargs: dict[str, Any] = {
            "source": image,
            "imgsz": int(self.config.imgsz),
            "conf": float(conf),
            "iou": float(self.config.iou),
            "classes": self.class_ids,
            "device": self.device,
            "verbose": False,
        }
        # Only pass half=True on CUDA; passing half=False emits a deprecation warning on Ultralytics 8.4+.
        if self.use_half:
            kwargs["half"] = True
        return self._model.predict(**kwargs)

    def _parse_results(
        self,
        results: Sequence[Any],
        *,
        frame_w: int,
        frame_h: int,
        conf_thresh: float,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> list[Detection]:
        if not results:
            return []
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_arr = _to_numpy(boxes.xyxy).reshape(-1, 4)
        conf_arr = _to_numpy(boxes.conf).reshape(-1)
        cls_arr = _to_numpy(boxes.cls).reshape(-1)

        detections: list[Detection] = []
        for raw_xyxy, raw_conf, raw_cls in zip(xyxy_arr, conf_arr, cls_arr):
            conf_val = float(raw_conf)
            if conf_val < conf_thresh:
                continue
            conf_val = max(0.0, min(1.0, conf_val))

            cls_id = int(round(float(raw_cls)))
            if cls_id not in self.class_id_to_name:
                continue

            mapped = (
                offset_x + float(raw_xyxy[0]) / scale_x,
                offset_y + float(raw_xyxy[1]) / scale_y,
                offset_x + float(raw_xyxy[2]) / scale_x,
                offset_y + float(raw_xyxy[3]) / scale_y,
            )
            clipped = clip_xyxy(mapped, frame_w, frame_h)
            if clipped is None:
                continue

            detections.append(
                Detection(
                    cls_id=cls_id,
                    cls_name=self.class_id_to_name[cls_id],
                    conf=conf_val,
                    xyxy=clipped,
                )
            )
        return detections

    def detect(
        self,
        image: np.ndarray,
        *,
        conf_override: float | None = None,
    ) -> list[Detection]:
        """Run vehicle detection on a BGR uint8 frame and return clipped Detection objects."""
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected BGR image of shape (H, W, 3), got {getattr(image, 'shape', None)}")
        frame_h, frame_w = int(image.shape[0]), int(image.shape[1])
        conf_thresh = self.config.conf if conf_override is None else float(conf_override)
        self.last_far_roi_rect = None

        with StageTimer("m1_detect", stats=self._latency_stats) as timer:
            full_results = self._predict_raw(image, conf=conf_thresh)
            detections = self._parse_results(
                full_results,
                frame_w=frame_w,
                frame_h=frame_h,
                conf_thresh=conf_thresh,
            )

            if self.config.far_roi.enabled:
                roi_rect = compute_far_roi_rect(frame_w, frame_h, self.config.far_roi)
                self.last_far_roi_rect = roi_rect
                if roi_rect is not None:
                    rx1, ry1, rx2, ry2 = roi_rect
                    crop = image[ry1:ry2, rx1:rx2]
                    crop_h, crop_w = crop.shape[:2]
                    max_side = max(crop_w, crop_h)
                    target = int(self.config.imgsz)
                    if max_side < target and max_side > 0:
                        scale = target / float(max_side)
                        up_w = max(1, int(round(crop_w * scale)))
                        up_h = max(1, int(round(crop_h * scale)))
                        crop_input = cv2.resize(crop, (up_w, up_h), interpolation=cv2.INTER_LINEAR)
                        scale_x = up_w / float(crop_w)
                        scale_y = up_h / float(crop_h)
                    else:
                        crop_input = crop
                        scale_x = 1.0
                        scale_y = 1.0

                    roi_results = self._predict_raw(crop_input, conf=conf_thresh)
                    roi_dets = self._parse_results(
                        roi_results,
                        frame_w=frame_w,
                        frame_h=frame_h,
                        conf_thresh=conf_thresh,
                        offset_x=float(rx1),
                        offset_y=float(ry1),
                        scale_x=scale_x,
                        scale_y=scale_y,
                    )
                    detections = nms_detections([*detections, *roi_dets], iou_thresh=self.config.iou)
                else:
                    detections.sort(key=lambda d: d.conf, reverse=True)

            # Filter wide, flat ego-vehicle hood / handlebar self-detections touching bottom edge.
            sm = self.config.self_mask
            if sm.enabled and detections:
                kept_dets: list[Detection] = []
                for det in detections:
                    w_frac = (det.xyxy[2] - det.xyxy[0]) / max(1.0, float(frame_w))
                    h_frac = (det.xyxy[3] - det.xyxy[1]) / max(1.0, float(frame_h))
                    y2_frac = det.xyxy[3] / max(1.0, float(frame_h))
                    if (
                        w_frac >= sm.min_width_frac
                        and h_frac <= sm.max_height_frac
                        and y2_frac >= sm.bottom_y_frac
                    ):
                        continue
                    kept_dets.append(det)
                detections = kept_dets
            else:
                detections.sort(key=lambda d: d.conf, reverse=True)

        self.last_latency_ms = timer.elapsed_ms
        return detections


def draw_detections(
    frame: np.ndarray,
    detections: Sequence[Detection],
    *,
    far_roi_rect: tuple[int, int, int, int] | None = None,
    thickness: int = 2,
    font_scale: float = 0.55,
) -> np.ndarray:
    """Draw detection boxes with class name and confidence on frame (in place)."""
    h, w = frame.shape[:2]
    if far_roi_rect is not None:
        rx1, ry1, rx2, ry2 = far_roi_rect
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), _FAR_ROI_COLOR, 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            "FAR ROI",
            (rx1 + 4, max(16, ry1 - 6)),
            _FONT,
            0.45,
            _FAR_ROI_COLOR,
            1,
            cv2.LINE_AA,
        )

    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.xyxy)
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))
        color = _CLASS_COLORS.get(det.cls_name.lower(), _DEFAULT_BOX_COLOR)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        label = f"{det.cls_name} {det.conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, _FONT, font_scale, 1)
        pad = 3
        ly2 = y1 if y1 - (th + baseline + 2 * pad) >= 0 else min(h, y1 + th + baseline + 2 * pad)
        ly1 = max(0, ly2 - (th + baseline + 2 * pad))
        lx2 = min(w, x1 + tw + 2 * pad)
        cv2.rectangle(frame, (x1, ly1), (lx2, ly2), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + pad, ly2 - baseline - pad),
            _FONT,
            font_scale,
            COLOR_BLACK,
            1,
            cv2.LINE_AA,
        )

    return frame


def m1_demo_command(
    source_spec: str,
    cfg: SovaConfig,
    *,
    show: bool = False,
    deterministic: bool = False,
    max_frames: int | None = None,
    window_name: str = "SOVA M1 Detection Demo",
) -> int:
    """CLI handler for `python -m sova m1-demo`."""
    timers = StageTimers(window_size=120)
    fps_meter = FpsMeter(window_size=60)
    try:
        detector = VehicleDetector(cfg.m1, timers=timers, warmup=True)
    except Exception as exc:
        logger.error("Failed to initialise M1 VehicleDetector: %s", exc)
        return 1

    mode = "deterministic" if deterministic else "realtime"
    frames = 0
    total_detections = 0
    paused = False
    last_packet: FramePacket | None = None
    last_dets: list[Detection] = []
    last_roi: tuple[int, int, int, int] | None = None
    last_canvas: np.ndarray | None = None

    try:
        src = create_source(source_spec, cfg, mode=mode)
        with src:
            while True:
                if not paused or last_packet is None:
                    if max_frames is not None and frames >= max_frames:
                        break
                    with timers.time("read"):
                        packet = src.read()
                    if packet is None:
                        break
                    last_dets = detector.detect(packet.image)
                    last_roi = detector.last_far_roi_rect
                    last_packet = packet
                    frames += 1
                    total_detections += len(last_dets)
                    fps_meter.tick()

                if show and last_packet is not None:
                    canvas = last_packet.image.copy()
                    draw_detections(canvas, last_dets, far_roi_rect=last_roi)
                    status = "PAUSED" if paused else "LIVE"
                    draw_fps_latency(
                        canvas,
                        fps_meter.fps,
                        latency_ms=detector.last_latency_ms,
                        stage_stats=timers.summary(),
                        extra_lines=[
                            f"Frame: {last_packet.frame_id}  Dets: {len(last_dets)}  [{status}]",
                            f"imgsz={cfg.m1.imgsz} conf={cfg.m1.conf:.2f} far_roi={cfg.m1.far_roi.enabled}",
                            "Keys: q=quit  space=pause  .=step  s=snapshot",
                        ],
                    )
                    draw_state_banner(
                        canvas,
                        label="UNCERTAIN",
                        color=COLOR_WHITE,
                        subtitle="M1 DETECTION DEMO ONLY - DECISION MODULE NOT ACTIVE",
                    )
                    last_canvas = canvas
                    cv2.imshow(window_name, last_canvas)

                    wait_ms = 30 if paused else 1
                    action, saved = handle_hud_key(
                        cv2.waitKey(wait_ms),
                        frame=last_canvas,
                        prefix="m1_demo",
                    )
                    if saved is not None:
                        logger.info("Saved snapshot: %s", saved)
                    if action == ACTION_QUIT:
                        break
                    if action == ACTION_PAUSE:
                        paused = not paused
                    elif action == ACTION_STEP:
                        paused = True
                        if max_frames is not None and frames >= max_frames:
                            break
                        with timers.time("read"):
                            step_pkt = src.read()
                        if step_pkt is None:
                            break
                        last_dets = detector.detect(step_pkt.image)
                        last_roi = detector.last_far_roi_rect
                        last_packet = step_pkt
                        frames += 1
                        total_detections += len(last_dets)
                        fps_meter.tick()
    except KeyboardInterrupt:
        logger.info("M1 demo interrupted by user.")
    except Exception as exc:
        logger.error("M1 demo failed: %s", exc)
        return 1
    finally:
        if show:
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass

    st = detector.latency_stats
    avg_dets = (total_detections / frames) if frames > 0 else 0.0
    print(
        f"M1 demo complete: frames={frames}, avg_fps={fps_meter.fps:.2f}, "
        f"dets_total={total_detections}, dets_per_frame={avg_dets:.2f}"
    )
    print(
        f"  m1_detect: mean={st.mean_ms:.2f} ms, p50={st.p50_ms:.2f} ms, "
        f"p95={st.p95_ms:.2f} ms (n={st.count})"
    )
    return 0
