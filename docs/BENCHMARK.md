# SOVA Benchmark Log

All numbers below are from real executions on this machine.

## Machine specs

| Field | Value |
| --- | --- |
| OS | Windows-11-10.0.22000-SP0 |
| CPU | 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz (4 logical cores) |
| RAM | 7.8 GB |
| GPU | Intel(R) UHD Graphics (PyTorch CUDA unavailable) |
| Python | 3.13.3 |
| OpenCV | 5.1.0 |
| NumPy | 2.5.5 |

## Day 2 — Video I/O throughput (2026-12-20)

| Source | Resolution | Frames | Elapsed (s) | Read FPS | Mean (ms) | p50 (ms) | p95 (ms) | Drops | Note |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| FileSource (video1.mp4) | 848x478 | 300 | 0.403 | 743.7 | 1.34 | 1.04 | 2.14 | 0 | container fps=55.75, mode=deterministic |
| FileSource (synthetic 720p) | 1280x720 | 150 | 0.441 | 340.2 | 2.92 | 1.77 | 2.40 | 0 | container fps=30.00, mode=deterministic |

Camera probe: camera index 0 not detected or failed to open; skipped

## Day 4 — M1 YOLOv8n detection benchmark (2026-12-20)

Clip: `video3.mp4` (1280x720, container fps=59.92), frames=30, model=`yolov8n.pt`, device=`cpu`, conf=0.40, iou=0.50.

Machine: Windows-11-10.0.22000-SP0 | 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz (4 logical cores) | RAM 7.8 GB | GPU Intel(R) UHD Graphics (PyTorch CUDA unavailable) | Python 3.13.3.

| imgsz | far_roi | Frames | Elapsed (s) | FPS | Mean (ms) | p50 (ms) | p95 (ms) | Dets/frame |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 480 | off | 30 | 1.934 | 15.51 | 64.47 | 66.15 | 74.02 | 2.13 |
| 480 | on | 30 | 3.031 | 9.90 | 101.00 | 100.56 | 117.44 | 2.20 |
| 640 | off | 30 | 2.383 | 12.59 | 79.41 | 76.64 | 91.03 | 2.20 |
| 640 | on | 30 | 5.472 | 5.48 | 182.38 | 169.11 | 265.12 | 2.23 |
| 960 | off | 30 | 5.374 | 5.58 | 179.13 | 176.82 | 201.81 | 1.53 |
| 960 | on | 30 | 8.790 | 3.41 | 293.00 | 291.50 | 343.48 | 1.57 |
