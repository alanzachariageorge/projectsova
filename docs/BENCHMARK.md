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

## Day 2 — Video I/O throughput (2026-12-19)

| Source | Resolution | Frames | Elapsed (s) | Read FPS | Mean (ms) | p50 (ms) | p95 (ms) | Drops | Note |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| FileSource (video1.mp4) | 848x478 | 300 | 0.354 | 847.3 | 1.17 | 0.99 | 2.59 | 0 | container fps=55.75, mode=deterministic |
| FileSource (synthetic 720p) | 1280x720 | 150 | 0.355 | 422.7 | 2.34 | 2.04 | 4.03 | 0 | container fps=30.00, mode=deterministic |

Camera probe: camera index 0 not detected or failed to open; skipped
