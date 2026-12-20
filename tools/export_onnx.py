"""Export YOLOv8n weights to ONNX and optionally benchmark against PyTorch on CPU."""

from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np

from sova.config import load_config
from sova.m1_perception.detector import load_yolo_weights
from sova.timing import RollingStats


def _bench_pytorch(model, image: np.ndarray, *, imgsz: int, conf: float, iou: float, runs: int, warmup: int) -> dict[str, float]:
    for _ in range(warmup):
        model.predict(source=image, imgsz=imgsz, conf=conf, iou=iou, device="cpu", verbose=False)
    stats = RollingStats(window_size=max(1, runs))
    t0 = time.perf_counter()
    for _ in range(runs):
        s = time.perf_counter()
        model.predict(source=image, imgsz=imgsz, conf=conf, iou=iou, device="cpu", verbose=False)
        stats.add((time.perf_counter() - s) * 1000.0)
    elapsed = max(1e-9, time.perf_counter() - t0)
    st = stats.stats()
    return {"fps": runs / elapsed, "mean_ms": st.mean_ms, "p50_ms": st.p50_ms, "p95_ms": st.p95_ms}


def _bench_onnxruntime(onnx_path: Path, *, imgsz: int, runs: int, warmup: int) -> dict[str, float]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    for _ in range(warmup):
        sess.run(None, {input_name: dummy})
    stats = RollingStats(window_size=max(1, runs))
    t0 = time.perf_counter()
    for _ in range(runs):
        s = time.perf_counter()
        sess.run(None, {input_name: dummy})
        stats.add((time.perf_counter() - s) * 1000.0)
    elapsed = max(1e-9, time.perf_counter() - t0)
    st = stats.stats()
    return {"fps": runs / elapsed, "mean_ms": st.mean_ms, "p50_ms": st.p50_ms, "p95_ms": st.p95_ms}


def main() -> int:
    parser = argparse.ArgumentParser(description="Export SOVA YOLOv8n model to ONNX")
    parser.add_argument("--imgsz", type=int, default=None, help="Export input size (default: config m1.imgsz)")
    parser.add_argument("--runs", type=int, default=30, help="Benchmark iterations (default: 30)")
    parser.add_argument("--warmup", type=int, default=5, help="Warm-up iterations (default: 5)")
    parser.add_argument("--opset", type=int, default=None, help="Optional ONNX opset version")
    args = parser.parse_args()

    cfg = load_config()
    imgsz = int(args.imgsz if args.imgsz is not None else cfg.m1.imgsz)

    has_onnx = importlib.util.find_spec("onnx") is not None
    has_ort = importlib.util.find_spec("onnxruntime") is not None

    if not has_onnx:
        print(
            "SKIPPED: Python package 'onnx' is not installed in this environment. "
            "Install 'onnx' (and optionally 'onnxruntime' to benchmark) inside .venv, then re-run "
            "python tools/export_onnx.py."
        )
        return 0

    model, model_path = load_yolo_weights(cfg.m1.model, auto_download=True)
    export_kwargs: dict[str, object] = {
        "format": "onnx",
        "imgsz": imgsz,
        "dynamic": False,
        "simplify": False,
    }
    if args.opset is not None:
        export_kwargs["opset"] = args.opset

    print(f"Exporting {model_path} to ONNX (imgsz={imgsz})...")
    exported_str = model.export(**export_kwargs)
    onnx_path = Path(exported_str)
    print(f"Exported ONNX model: {onnx_path}")

    if not has_ort:
        print(
            "onnxruntime is not installed; skipping CPU benchmark against PyTorch. "
            "Install 'onnxruntime' in .venv and re-run to compare."
        )
        return 0

    dummy_bgr = np.zeros((cfg.source.height, cfg.source.width, 3), dtype=np.uint8)
    pt = _bench_pytorch(
        model,
        dummy_bgr,
        imgsz=imgsz,
        conf=cfg.m1.conf,
        iou=cfg.m1.iou,
        runs=args.runs,
        warmup=args.warmup,
    )
    ort_res = _bench_onnxruntime(onnx_path, imgsz=imgsz, runs=args.runs, warmup=args.warmup)
    print(f"PyTorch CPU ({imgsz}):     FPS={pt['fps']:.2f}, mean={pt['mean_ms']:.2f}ms, p50={pt['p50_ms']:.2f}ms, p95={pt['p95_ms']:.2f}ms")
    print(f"ONNXRuntime CPU ({imgsz}): FPS={ort_res['fps']:.2f}, mean={ort_res['mean_ms']:.2f}ms, p50={ort_res['p50_ms']:.2f}ms, p95={ort_res['p95_ms']:.2f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
