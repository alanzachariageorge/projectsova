"""M2 UFLD-v2 (CULane, ResNet-18) lane detection backend (inference only).

All preprocessing geometry (input size, crop ratio, anchors, normalization,
and post-processing constants) is read directly from the vendored upstream
files under ``third_party/ufld_v2/``.

Scale-and-crop mapping between network space and original-frame pixels is
centralised in :func:`to_original_coords`.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
import sys
import types as pytypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from sova.config import SovaConfig
from sova.io.sources import create_source
from sova.pipeline.hud import (
    ACTION_PAUSE,
    ACTION_QUIT,
    ACTION_STEP,
    COLOR_WHITE,
    draw_fps_latency,
    draw_state_banner,
    handle_hud_key,
)
from sova.timing import FpsMeter, StageTimer, StageTimers

logger = logging.getLogger("sova.m2_lane.ufld_backend")

_FONT = cv2.FONT_HERSHEY_SIMPLEX

# Distinct BGR colours per CULane slot index (0..3), display only.
_LANE_COLORS: dict[int, tuple[int, int, int]] = {
    0: (255, 160, 0),    # left outer (blue-ish)
    1: (0, 255, 0),      # ego left (green)
    2: (0, 255, 255),    # ego right (yellow)
    3: (0, 140, 255),    # right outer (orange)
}
_DEFAULT_LANE_COLOR: tuple[int, int, int] = (200, 200, 200)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_vendor_dir() -> Path:
    return _repo_root() / "third_party" / "ufld_v2"


def resolve_weights_path(weights_spec: str) -> Path:
    """Resolve weights path, anchoring relative paths to repository root if needed."""
    candidate = Path(weights_spec)
    if candidate.is_absolute():
        return candidate
    if candidate.is_file():
        return candidate
    return _repo_root() / candidate


def resolve_device(device: str = "auto") -> str:
    """Resolve device string ('auto' -> 'cuda' if available else 'cpu')."""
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


# ---------------------------------------------------------------------------
# Internal M2 data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UFLDv2Config:
    """Model/preprocessing parameters parsed from vendored UFLD-v2 files."""

    dataset: str
    backbone: str
    num_lanes: int
    num_row: int
    num_col: int
    train_width: int
    train_height: int
    num_cell_row: int
    num_cell_col: int
    fc_norm: bool
    use_aux: bool
    crop_ratio: float
    row_anchor: np.ndarray
    col_anchor: np.ndarray
    norm_mean: tuple[float, float, float]
    norm_std: tuple[float, float, float]
    local_width: int
    row_lane_idx: tuple[int, ...]
    col_lane_idx: tuple[int, ...]

    @property
    def resize_height(self) -> int:
        """Height before bottom-cropping (matches demo.py Resize)."""
        return int(self.train_height / self.crop_ratio)

    @property
    def crop_top(self) -> int:
        """Number of top rows discarded after resizing (matches LaneTestDataset)."""
        return self.resize_height - self.train_height


@dataclass(frozen=True)
class RawLanes:
    """Raw lane polylines in original-frame pixels produced by an M2 backend."""

    lanes: list[np.ndarray]
    confidences: list[float]
    lane_indices: list[int]
    latency_ms: float
    backend: str
    loc_probs: list[float] | None = None
    sources: list[str] | None = None


# ---------------------------------------------------------------------------
# Config loading from vendored UFLD-v2 repo files (no hard-coded constants)
# ---------------------------------------------------------------------------


def _parse_python_assignments(path: Path) -> dict[str, Any]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    values: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    values[target.id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
    return values


def _parse_demo_constants(demo_path: Path) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    int,
    tuple[int, ...],
    tuple[int, ...],
]:
    """Read Normalize(mean, std), local_width, row_lane_idx, col_lane_idx from demo.py."""
    tree = ast.parse(demo_path.read_text(encoding="utf-8"), filename=str(demo_path))
    norm_mean: tuple[float, float, float] | None = None
    norm_std: tuple[float, float, float] | None = None
    local_width: int | None = None
    row_lane_idx: tuple[int, ...] | None = None
    col_lane_idx: tuple[int, ...] | None = None

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "Normalize" and len(node.args) >= 2:
                m = ast.literal_eval(node.args[0])
                s = ast.literal_eval(node.args[1])
                norm_mean = tuple(float(v) for v in m)  # type: ignore[assignment]
                norm_std = tuple(float(v) for v in s)  # type: ignore[assignment]
        elif isinstance(node, ast.FunctionDef) and node.name == "pred2coords":
            args = node.args
            n_defaults = len(args.defaults)
            offset = len(args.args) - n_defaults
            for i, default_node in enumerate(args.defaults):
                arg_name = args.args[offset + i].arg
                if arg_name == "local_width":
                    local_width = int(ast.literal_eval(default_node))
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    tgt = stmt.targets[0]
                    if isinstance(tgt, ast.Name) and tgt.id == "row_lane_idx":
                        row_lane_idx = tuple(int(v) for v in ast.literal_eval(stmt.value))
                    elif isinstance(tgt, ast.Name) and tgt.id == "col_lane_idx":
                        col_lane_idx = tuple(int(v) for v in ast.literal_eval(stmt.value))

    if (
        norm_mean is None
        or norm_std is None
        or local_width is None
        or row_lane_idx is None
        or col_lane_idx is None
    ):
        raise ValueError(f"Failed to parse required inference constants from {demo_path}")

    return norm_mean, norm_std, local_width, row_lane_idx, col_lane_idx


def _compute_anchors(dataset: str, num_row: int, num_col: int) -> tuple[np.ndarray, np.ndarray]:
    """Match upstream utils/common.py anchor generation for CULane / Tusimple / CurveLanes."""
    if dataset == "CULane":
        return np.linspace(0.42, 1.0, num_row, dtype=np.float64), np.linspace(0.0, 1.0, num_col, dtype=np.float64)
    if dataset == "Tusimple":
        return np.linspace(160.0, 710.0, num_row, dtype=np.float64) / 720.0, np.linspace(0.0, 1.0, num_col, dtype=np.float64)
    if dataset == "CurveLanes":
        return np.linspace(0.4, 1.0, num_row, dtype=np.float64), np.linspace(0.0, 1.0, num_col, dtype=np.float64)
    raise ValueError(f"Unsupported UFLD-v2 dataset: {dataset!r}")


def load_ufld_config(
    config_path: str | Path | None = None,
    vendor_dir: str | Path | None = None,
) -> UFLDv2Config:
    """Load UFLD-v2 inference configuration from vendored repo files."""
    vdir = Path(vendor_dir) if vendor_dir is not None else _default_vendor_dir()
    cfg_file = Path(config_path) if config_path is not None else vdir / "configs" / "culane_res18.py"
    demo_file = vdir / "demo.py"

    if not cfg_file.is_file():
        raise FileNotFoundError(f"UFLD-v2 config file not found: {cfg_file}")
    if not demo_file.is_file():
        raise FileNotFoundError(f"UFLD-v2 demo reference file not found: {demo_file}")

    cfg_map = _parse_python_assignments(cfg_file)
    required = (
        "dataset",
        "backbone",
        "num_lanes",
        "num_row",
        "num_col",
        "train_width",
        "train_height",
        "num_cell_row",
        "num_cell_col",
        "fc_norm",
        "use_aux",
        "crop_ratio",
    )
    missing = [k for k in required if k not in cfg_map]
    if missing:
        raise ValueError(f"Missing keys in UFLD-v2 config {cfg_file}: {missing}")

    dataset = str(cfg_map["dataset"])
    num_row = int(cfg_map["num_row"])
    num_col = int(cfg_map["num_col"])
    row_anchor, col_anchor = _compute_anchors(dataset, num_row, num_col)
    norm_mean, norm_std, local_width, row_lane_idx, col_lane_idx = _parse_demo_constants(demo_file)

    return UFLDv2Config(
        dataset=dataset,
        backbone=str(cfg_map["backbone"]),
        num_lanes=int(cfg_map["num_lanes"]),
        num_row=num_row,
        num_col=num_col,
        train_width=int(cfg_map["train_width"]),
        train_height=int(cfg_map["train_height"]),
        num_cell_row=int(cfg_map["num_cell_row"]),
        num_cell_col=int(cfg_map["num_cell_col"]),
        fc_norm=bool(cfg_map["fc_norm"]),
        use_aux=bool(cfg_map["use_aux"]),
        crop_ratio=float(cfg_map["crop_ratio"]),
        row_anchor=row_anchor,
        col_anchor=col_anchor,
        norm_mean=norm_mean,
        norm_std=norm_std,
        local_width=local_width,
        row_lane_idx=row_lane_idx,
        col_lane_idx=col_lane_idx,
    )


# ---------------------------------------------------------------------------
# Coordinate mapping (single source of truth for crop + resize)
# ---------------------------------------------------------------------------


def to_original_coords(
    points_net: np.ndarray | Sequence[tuple[float, float]],
    orig_size: tuple[int, int],
    ufld_cfg: UFLDv2Config,
    *,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Map points from cropped/resized network input space to original frame pixels.

    When ``roi`` is ``None`` (official full-frame mode):
      ``x_orig = x_net * (orig_w / train_width)``
      ``y_orig = (y_net + crop_top) * (orig_h / resize_h)``

    When ``roi=(x1, y1, x2, y2)`` is given (Direct ROI mode adapted from
    reference SOVA ``DirectROITransform``):
      ``x_orig = x1 + x_net * ((x2 - x1) / train_width)``
      ``y_orig = y1 + y_net * ((y2 - y1) / train_height)``
    """
    orig_w, orig_h = int(orig_size[0]), int(orig_size[1])
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"orig_size must be positive (w, h), got {orig_size}")

    pts = np.asarray(points_net, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points_net must have shape (N, 2), got {pts.shape}")

    out = np.empty_like(pts, dtype=np.float64)
    if roi is None:
        scale_x = float(orig_w) / float(ufld_cfg.train_width)
        scale_y = float(orig_h) / float(ufld_cfg.resize_height)
        out[:, 0] = pts[:, 0] * scale_x
        out[:, 1] = (pts[:, 1] + float(ufld_cfg.crop_top)) * scale_y
    else:
        rx1, ry1, rx2, ry2 = (int(v) for v in roi)
        if not (0 <= rx1 < rx2 <= orig_w and 0 <= ry1 < ry2 <= orig_h):
            raise ValueError(f"Invalid ROI {roi} for frame size {orig_size}")
        out[:, 0] = float(rx1) + pts[:, 0] * (float(rx2 - rx1) / float(ufld_cfg.train_width))
        out[:, 1] = float(ry1) + pts[:, 1] * (float(ry2 - ry1) / float(ufld_cfg.train_height))
    return out.astype(np.float32)


def to_network_coords(
    points_orig: np.ndarray | Sequence[tuple[float, float]],
    orig_size: tuple[int, int],
    ufld_cfg: UFLDv2Config,
) -> np.ndarray:
    """Inverse of :func:`to_original_coords` (original pixels -> cropped network space)."""
    orig_w, orig_h = int(orig_size[0]), int(orig_size[1])
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"orig_size must be positive (w, h), got {orig_size}")

    pts = np.asarray(points_orig, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points_orig must have shape (N, 2), got {pts.shape}")

    inv_scale_x = float(ufld_cfg.train_width) / float(orig_w)
    inv_scale_y = float(ufld_cfg.resize_height) / float(orig_h)

    out = np.empty_like(pts, dtype=np.float64)
    out[:, 0] = pts[:, 0] * inv_scale_x
    out[:, 1] = pts[:, 1] * inv_scale_y - float(ufld_cfg.crop_top)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Pre-processing and post-processing (NumPy, shared by PyTorch & ONNX paths)
# ---------------------------------------------------------------------------


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _softmax_axis1(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def preprocess_frame(
    image_bgr: np.ndarray,
    ufld_cfg: UFLDv2Config,
    *,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Convert BGR uint8 frame (or road-band ROI) to normalized NCHW float32 tensor."""
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected BGR image (H, W, 3), got {image_bgr.shape}")
    if roi is None:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb,
            (ufld_cfg.train_width, ufld_cfg.resize_height),
            interpolation=cv2.INTER_LINEAR,
        )
        cropped = resized[-ufld_cfg.train_height :, :, :]
    else:
        rx1, ry1, rx2, ry2 = (int(v) for v in roi)
        rgb = cv2.cvtColor(image_bgr[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2RGB)
        cropped = cv2.resize(
            rgb,
            (ufld_cfg.train_width, ufld_cfg.train_height),
            interpolation=cv2.INTER_LINEAR,
        )
    arr = cropped.astype(np.float32) / 255.0
    mean = np.asarray(ufld_cfg.norm_mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(ufld_cfg.norm_std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    chw = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)


def pred2coords_raw(
    pred: Mapping[str, np.ndarray],
    orig_size: tuple[int, int],
    ufld_cfg: UFLDv2Config,
    *,
    roi: tuple[int, int, int, int] | None = None,
    keep_out_of_crop: bool = True,
    latency_ms: float = 0.0,
    backend: str = "ufld_v2",
) -> RawLanes:
    """Decode UFLD-v2 output tensors into :class:`RawLanes` (official or Direct ROI)."""
    loc_row = np.asarray(pred["loc_row"], dtype=np.float64)
    loc_col = np.asarray(pred["loc_col"], dtype=np.float64)
    exist_row = np.asarray(pred["exist_row"], dtype=np.float64)
    exist_col = np.asarray(pred["exist_col"], dtype=np.float64)

    _, num_grid_row, num_cls_row, _ = loc_row.shape
    _, num_grid_col, num_cls_col, _ = loc_col.shape

    max_indices_row = loc_row.argmax(axis=1)
    valid_row = exist_row.argmax(axis=1)
    prob_row_exist = _softmax_axis1(exist_row)[0, 1]  # (num_cls_row, num_lanes)
    prob_row_loc = _softmax_axis1(loc_row)[0]  # (num_grid_row, num_cls_row, num_lanes)

    max_indices_col = loc_col.argmax(axis=1)
    valid_col = exist_col.argmax(axis=1)
    prob_col_exist = _softmax_axis1(exist_col)[0, 1]  # (num_cls_col, num_lanes)
    prob_col_loc = _softmax_axis1(loc_col)[0]  # (num_grid_col, num_cls_col, num_lanes)

    lw = ufld_cfg.local_width
    resize_h = float(ufld_cfg.resize_height)
    crop_top = float(ufld_cfg.crop_top)
    net_w = float(ufld_cfg.train_width)
    net_h = float(ufld_cfg.train_height)

    lanes: list[np.ndarray] = []
    confidences: list[float] = []
    lane_indices: list[int] = []
    loc_probs: list[float] = []

    for lane_idx in ufld_cfg.row_lane_idx:
        valid_mask = valid_row[0, :, lane_idx].astype(bool)
        if int(valid_mask.sum()) > num_cls_row / 2:
            pts_net: list[tuple[float, float]] = []
            l_vals: list[float] = []
            for k in range(num_cls_row):
                if valid_mask[k]:
                    center = int(max_indices_row[0, k, lane_idx])
                    lo = max(0, center - lw)
                    hi = min(num_grid_row - 1, center + lw)
                    all_ind = np.arange(lo, hi + 1, dtype=np.float64)
                    probs = _softmax_1d(loc_row[0, lo : hi + 1, k, lane_idx])
                    out_tmp = float(np.sum(probs * all_ind)) + 0.5
                    x_net = out_tmp / float(num_grid_row - 1) * net_w
                    y_net = float(ufld_cfg.row_anchor[k]) * resize_h - crop_top
                    in_bounds = 0.0 <= x_net <= net_w and 0.0 <= y_net <= net_h
                    l_vals.append(float(prob_row_loc[center, k, lane_idx]))
                    if keep_out_of_crop or in_bounds:
                        pts_net.append((x_net, y_net))
            if pts_net:
                lanes.append(to_original_coords(pts_net, orig_size, ufld_cfg, roi=roi))
                conf = float(np.clip(np.mean(prob_row_exist[valid_mask, lane_idx]), 0.0, 1.0))
                confidences.append(conf)
                lane_indices.append(int(lane_idx))
                loc_probs.append(float(np.clip(np.mean(l_vals), 0.0, 1.0)))

    for lane_idx in ufld_cfg.col_lane_idx:
        valid_mask = valid_col[0, :, lane_idx].astype(bool)
        if int(valid_mask.sum()) > num_cls_col / 4:
            pts_net = []
            l_vals = []
            for k in range(num_cls_col):
                if valid_mask[k]:
                    center = int(max_indices_col[0, k, lane_idx])
                    lo = max(0, center - lw)
                    hi = min(num_grid_col - 1, center + lw)
                    all_ind = np.arange(lo, hi + 1, dtype=np.float64)
                    probs = _softmax_1d(loc_col[0, lo : hi + 1, k, lane_idx])
                    out_tmp = float(np.sum(probs * all_ind)) + 0.5
                    x_net = float(ufld_cfg.col_anchor[k]) * net_w
                    y_norm = out_tmp / float(num_grid_col - 1)
                    y_net = y_norm * resize_h - crop_top
                    in_bounds = 0.0 <= x_net <= net_w and 0.0 <= y_net <= net_h
                    l_vals.append(float(prob_col_loc[center, k, lane_idx]))
                    if keep_out_of_crop or in_bounds:
                        pts_net.append((x_net, y_net))
            if pts_net:
                lanes.append(to_original_coords(pts_net, orig_size, ufld_cfg, roi=roi))
                conf = float(np.clip(np.mean(prob_col_exist[valid_mask, lane_idx]), 0.0, 1.0))
                confidences.append(conf)
                lane_indices.append(int(lane_idx))
                loc_probs.append(float(np.clip(np.mean(l_vals), 0.0, 1.0)))

    return RawLanes(
        lanes=lanes,
        confidences=confidences,
        lane_indices=lane_indices,
        latency_ms=max(0.0, float(latency_ms)),
        backend=backend,
        loc_probs=loc_probs,
        sources=["ufld"] * len(lanes),
    )


# ---------------------------------------------------------------------------
# Isolated loader for vendored PyTorch model
# ---------------------------------------------------------------------------


def _load_vendored_model_module(vendor_dir: Path) -> Any:
    pkg_name = "_sova_vendored_ufld_v2_model"
    model_dir = vendor_dir / "model"
    if pkg_name not in sys.modules:
        pkg = pytypes.ModuleType(pkg_name)
        pkg.__path__ = [str(model_dir)]
        sys.modules[pkg_name] = pkg

    backbone_mod_name = f"{pkg_name}.backbone"
    if backbone_mod_name not in sys.modules:
        spec_b = importlib.util.spec_from_file_location(backbone_mod_name, model_dir / "backbone.py")
        if spec_b is None or spec_b.loader is None:
            raise ImportError(f"Could not load vendored backbone from {model_dir / 'backbone.py'}")
        mod_b = importlib.util.module_from_spec(spec_b)
        sys.modules[backbone_mod_name] = mod_b
        spec_b.loader.exec_module(mod_b)

    culane_mod_name = f"{pkg_name}.model_culane"
    if culane_mod_name not in sys.modules:
        spec_m = importlib.util.spec_from_file_location(culane_mod_name, model_dir / "model_culane.py")
        if spec_m is None or spec_m.loader is None:
            raise ImportError(f"Could not load vendored model from {model_dir / 'model_culane.py'}")
        mod_m = importlib.util.module_from_spec(spec_m)
        sys.modules[culane_mod_name] = mod_m
        spec_m.loader.exec_module(mod_m)

    return sys.modules[culane_mod_name]


# ---------------------------------------------------------------------------
# Backend class
# ---------------------------------------------------------------------------


class UFLDv2Backend:
    """Inference-only UFLD-v2 (CULane ResNet-18) lane backend.

    Supports PyTorch checkpoints (``.pth``) and optional ONNX Runtime models
    (``.onnx`` when ``onnxruntime`` is installed).
    """

    def __init__(
        self,
        weights_path: str | Path,
        *,
        device: str = "auto",
        config_path: str | Path | None = None,
        vendor_dir: str | Path | None = None,
        warmup: bool = True,
    ) -> None:
        self.vendor_dir = Path(vendor_dir) if vendor_dir is not None else _default_vendor_dir()
        self.ufld_cfg = load_ufld_config(config_path=config_path, vendor_dir=self.vendor_dir)
        self.weights_path = resolve_weights_path(str(weights_path))
        if not self.weights_path.is_file():
            raise FileNotFoundError(
                f"UFLD-v2 weights not found at {self.weights_path}. "
                "See third_party/ufld_v2/SOURCE.md or docs/PROJECT_STATE.md for download instructions."
            )

        self.timers = StageTimers()
        self._is_onnx = self.weights_path.suffix.lower() == ".onnx"
        self._ort_session: Any = None
        self._ort_input_name: str = ""
        self._ort_output_names: list[str] = []
        self._torch: Any = None
        self._model: Any = None

        if self._is_onnx:
            self.device = "onnxruntime"
            self.backend_name = "ufld_v2_onnx"
            self._init_onnx()
        else:
            self.device = resolve_device(device)
            self.backend_name = "ufld_v2"
            self._init_torch()

        if warmup:
            self._warmup()

    def _init_onnx(self) -> None:
        if importlib.util.find_spec("onnxruntime") is None:
            raise RuntimeError(
                "ONNX weights provided, but 'onnxruntime' is not installed in this environment."
            )
        import onnxruntime as ort

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        avail = ort.get_available_providers()
        selected = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        self._ort_session = ort.InferenceSession(str(self.weights_path), providers=selected)
        self._ort_input_name = self._ort_session.get_inputs()[0].name
        self._ort_output_names = [o.name for o in self._ort_session.get_outputs()]
        logger.info("Loaded UFLD-v2 ONNX model from %s (providers=%s)", self.weights_path, selected)

    def _init_torch(self) -> None:
        import torch

        self._torch = torch
        model_mod = _load_vendored_model_module(self.vendor_dir)
        model = model_mod.get_model(self.ufld_cfg, device=self.device, pretrained=False)

        checkpoint = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
        state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        compatible: dict[str, Any] = {}
        for k, v in state_dict.items():
            compatible[k[7:] if k.startswith("module.") else k] = v

        missing, unexpected = model.load_state_dict(compatible, strict=False)
        if missing:
            logger.warning("UFLD-v2 missing state_dict keys (%d): %s", len(missing), missing[:5])
        if unexpected:
            logger.warning("UFLD-v2 unexpected state_dict keys (%d): %s", len(unexpected), unexpected[:5])
        model.eval()
        self._model = model
        logger.info("Loaded UFLD-v2 PyTorch weights from %s on device=%s", self.weights_path, self.device)

    def _warmup(self) -> None:
        dummy = np.zeros(
            (self.ufld_cfg.resize_height, self.ufld_cfg.train_width, 3),
            dtype=np.uint8,
        )
        _ = self.detect(dummy)
        self.timers.clear()

    def _forward(self, inp: np.ndarray) -> dict[str, np.ndarray]:
        if self._is_onnx:
            outputs = self._ort_session.run(self._ort_output_names, {self._ort_input_name: inp})
            return {name: arr for name, arr in zip(self._ort_output_names, outputs)}

        torch = self._torch
        tensor = torch.from_numpy(inp).to(self.device)
        with torch.no_grad():
            pred = self._model(tensor)
        return {k: v.detach().cpu().numpy() for k, v in pred.items()}

    def detect(
        self,
        image_bgr: np.ndarray,
        *,
        roi: tuple[int, int, int, int] | None = None,
        keep_out_of_crop: bool = True,
    ) -> RawLanes:
        """Run lane detection on a BGR uint8 frame and return :class:`RawLanes`."""
        orig_h, orig_w = image_bgr.shape[:2]
        with self.timers.time("ufld_total") as total_timer:
            with self.timers.time("ufld_pre"):
                inp = preprocess_frame(image_bgr, self.ufld_cfg, roi=roi)
            with self.timers.time("ufld_infer"):
                pred = self._forward(inp)
            with self.timers.time("ufld_post"):
                raw = pred2coords_raw(
                    pred,
                    (orig_w, orig_h),
                    self.ufld_cfg,
                    roi=roi,
                    keep_out_of_crop=keep_out_of_crop if roi is None else False,
                    latency_ms=0.0,
                    backend=self.backend_name,
                )
        return RawLanes(
            lanes=raw.lanes,
            confidences=raw.confidences,
            lane_indices=raw.lane_indices,
            latency_ms=total_timer.elapsed_ms,
            backend=raw.backend,
            loc_probs=raw.loc_probs,
            sources=raw.sources,
        )


# ---------------------------------------------------------------------------
# Overlay helper & CLI command
# ---------------------------------------------------------------------------


def draw_raw_lanes(
    frame: np.ndarray,
    raw_lanes: RawLanes,
    *,
    radius: int = 4,
    draw_polyline: bool = True,
) -> np.ndarray:
    """Draw raw UFLD-v2 lane points (and optional thin polyline) on frame in place."""
    for lane_pts, conf, slot_idx in zip(
        raw_lanes.lanes, raw_lanes.confidences, raw_lanes.lane_indices
    ):
        color = _LANE_COLORS.get(slot_idx, _DEFAULT_LANE_COLOR)
        if lane_pts.shape[0] == 0:
            continue
        pts_i32 = np.round(lane_pts).astype(np.int32)
        if draw_polyline and pts_i32.shape[0] >= 2:
            cv2.polylines(frame, [pts_i32], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)
        for pt in pts_i32:
            cv2.circle(frame, (int(pt[0]), int(pt[1])), radius, color, thickness=-1, lineType=cv2.LINE_AA)
        anchor = pts_i32[0]
        label = f"L{slot_idx} {conf:.2f}"
        cv2.putText(
            frame,
            label,
            (int(anchor[0]) + 6, max(18, int(anchor[1]) - 6)),
            _FONT,
            0.50,
            color,
            1,
            cv2.LINE_AA,
        )
    return frame


def m2_demo_command(
    source_spec: str,
    cfg: SovaConfig,
    *,
    backend: str = "ufld",
    show: bool = False,
    deterministic: bool = False,
    max_frames: int | None = None,
    save_screenshots: str | None = None,
    screenshot_count: int = 3,
) -> int:
    """Run ``python -m sova m2-demo`` drawing raw lane points, FPS, and latency."""
    if backend != "ufld":
        print(f"Backend {backend!r} is not implemented yet (Day 7 adds classical/auto).", file=sys.stderr)
        return 2

    try:
        lane_backend = UFLDv2Backend(cfg.m2.weights, device="auto")
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        logger.error("%s", exc)
        print(f"M2 UFLD-v2 init failed: {exc}", file=sys.stderr)
        return 2

    src = create_source(
        source_spec,
        cfg,
        mode="deterministic" if deterministic else "realtime",
    )
    src.open()

    out_dir: Path | None = None
    screenshot_targets: set[int] = set()
    if save_screenshots:
        out_dir = Path(save_screenshots)
        out_dir.mkdir(parents=True, exist_ok=True)
        src_count = src.properties().frame_count or 0
        total = max_frames if max_frames is not None else int(src_count)
        if total > 0 and screenshot_count > 0:
            idxs = np.linspace(0, max(0, total - 1), screenshot_count, dtype=int)
            screenshot_targets = {int(i) for i in idxs}
        else:
            screenshot_targets = {0, 30, 60}

    fps_meter = FpsMeter()
    window_name = "SOVA M2 UFLD-v2 Demo"
    paused = False
    last_vis: np.ndarray | None = None
    processed = 0
    lanes_sum = 0
    frames_with_lanes = 0
    frames_ge2_lanes = 0
    stem = Path(source_spec).stem if Path(source_spec).exists() else "stream"

    try:
        while True:
            if max_frames is not None and processed >= max_frames:
                break
            if not paused:
                packet = src.read()
                if packet is None:
                    break
                raw = lane_backend.detect(packet.image)
                n_lanes = len(raw.lanes)
                lanes_sum += n_lanes
                if n_lanes >= 1:
                    frames_with_lanes += 1
                if n_lanes >= 2:
                    frames_ge2_lanes += 1
                fps = fps_meter.tick()

                if show or (out_dir is not None and processed in screenshot_targets):
                    vis = packet.image.copy()
                    draw_raw_lanes(vis, raw)
                    draw_fps_latency(
                        vis,
                        fps,
                        latency_ms=raw.latency_ms,
                        stage_stats=lane_backend.timers.summary(),
                        extra_lines=[
                            f"Backend: {raw.backend} ({lane_backend.device})",
                            f"Frame: {packet.frame_id}  Lanes: {n_lanes}",
                            "Day 6: raw lane points only",
                        ],
                    )
                    draw_state_banner(
                        vis,
                        "M2 UFLD-v2 RAW",
                        color=COLOR_WHITE,
                        subtitle="NO DECISION LOGIC - DIAGNOSTIC DEMO ONLY",
                    )
                    last_vis = vis

                    if out_dir is not None and processed in screenshot_targets:
                        shot_path = out_dir / f"{stem}_f{packet.frame_id:05d}.png"
                        cv2.imwrite(str(shot_path), vis)
                processed += 1

            if show and last_vis is not None:
                cv2.imshow(window_name, last_vis)
                action, _ = handle_hud_key(
                    cv2.waitKey(1 if not paused else 30),
                    frame=last_vis,
                    prefix="m2_demo",
                )
                if action == ACTION_QUIT:
                    break
                if action == ACTION_PAUSE:
                    paused = not paused
                elif action == ACTION_STEP:
                    paused = True
                    packet = src.read()
                    if packet is None:
                        break
                    raw = lane_backend.detect(packet.image)
                    vis = packet.image.copy()
                    draw_raw_lanes(vis, raw)
                    draw_fps_latency(
                        vis,
                        fps_meter.tick(),
                        latency_ms=raw.latency_ms,
                        stage_stats=lane_backend.timers.summary(),
                        extra_lines=[
                            f"Backend: {raw.backend} ({lane_backend.device})",
                            f"Frame: {packet.frame_id}  Lanes: {len(raw.lanes)}",
                        ],
                    )
                    draw_state_banner(
                        vis,
                        "M2 UFLD-v2 RAW",
                        color=COLOR_WHITE,
                        subtitle="NO DECISION LOGIC - DIAGNOSTIC DEMO ONLY",
                    )
                    last_vis = vis
                    processed += 1
    finally:
        src.close()
        if show:
            cv2.destroyAllWindows()

    summary = lane_backend.timers.summary()
    total_st = summary.get("ufld_total")
    pre_st = summary.get("ufld_pre")
    inf_st = summary.get("ufld_infer")
    post_st = summary.get("ufld_post")
    avg_fps = (1000.0 / total_st.mean_ms) if total_st and total_st.mean_ms > 0 else 0.0
    avg_lanes = (lanes_sum / processed) if processed else 0.0
    pct_ge1 = (100.0 * frames_with_lanes / processed) if processed else 0.0
    pct_ge2 = (100.0 * frames_ge2_lanes / processed) if processed else 0.0
    print(
        f"m2-demo done: frames={processed} device={lane_backend.device} "
        f"avg_fps={avg_fps:.2f} lanes/frame={avg_lanes:.2f} "
        f">=1_lane={pct_ge1:.1f}% >=2_lanes={pct_ge2:.1f}%"
    )
    if total_st:
        print(
            f"  ufld_total mean={total_st.mean_ms:.2f}ms p50={total_st.p50_ms:.2f}ms p95={total_st.p95_ms:.2f}ms"
        )
    if pre_st and inf_st and post_st:
        print(
            f"  breakdown mean: pre={pre_st.mean_ms:.2f}ms infer={inf_st.mean_ms:.2f}ms post={post_st.mean_ms:.2f}ms"
        )
    return 0
