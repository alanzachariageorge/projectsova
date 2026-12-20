# SOVA project state
Last updated: 2026-12-20
Current day: 5

## Day log
| Day | Scope | Status | Tag | Notes |
| --- | --- | --- | --- | --- |
| 1 | Bootstrap, env, config, contracts | done | | Repaired `.venv` deps on 2026-12-19; Python 3.13.3 (WARN) |
| 2 | Video I/O, recorder, replay, HUD | done | day02 | Sources, recorder, replay, timing, HUD, benchmark, 48 tests pass |
| 3 | M5 software: protocol, virtual LED, ESP32 sim | done | day03 | Protocol, 34 golden/invalid vectors, transports, ESP32Sim, VirtualLed, DriverOutput, 74 tests pass |
| 4 | M1 detection | done | day04 | YOLOv8n `VehicleDetector`, far-ROI NMS, overlay, `m1-demo`, `benchmark_m1.py`, `export_onnx.py`, 81 tests pass |
| 5 | M1 tracking | done | day05 | `configs/bytetrack.yaml`, `VehicleTracker` (`BYTETracker`), `VehiclePerception`, `m1-run`, `tools/m1_stats.py`, `docs/ARCHITECTURE.md`, 89 tests pass |
| 6 | M2 UFLD-v2 backend | todo | | |
| 7 | M2 lane structure + fallback | todo | | |
| 8 | Calibration + ground plane | todo | | |
| 9 | M3 association + fused distance | todo | | |
| 10 | M3 Kalman, v_rel, TTC, ego speed | todo | | |
| 11 | M4 rule engine | todo | | |
| 12 | M4 FSM, watchdog, simulator | todo | | |
| 13 | Full pipeline integration | todo | | |
| 14 | ESP32 firmware + wiring | todo | | |
| 15 | Hardware-in-the-loop, latency | todo | | |
| 16 | Eval framework + annotation | todo | | |
| 17 | Tuning experiments | todo | | |
| 18 | Fault injection, robustness, speed | todo | | |
| 19 | Field protocol, demo, packaging | todo | | |
| 20 | Final results, docs, viva | todo | | |

## Decisions (date - decision - reason)
- 2026-12-19 - Installed missing `requirements.txt` packages (`opencv-python`, `pyyaml`, `rich`, `pyserial`, `scipy`, `matplotlib`, `tqdm`, `ultralytics`), `pytest`, and editable `sova` (`--no-deps`) into `.venv`, keeping existing `torch 2.16.0+cpu` and `torchvision 0.29.2+cpu` - required for `sova doctor`, `pytest`, and Day 2 I/O.
- 2026-12-19 - Ran `git init` inside `project_sova/` - previously `git` resolved to `C:\Users\GOD\.git`.
- 2026-12-19 - Used `uint8`-safe synthetic pixel values (`(i * 25) % 256`) in recorder tests for NumPy 2.x compatibility.
- 2026-12-19 - Updated `AGENTS.md` session-end rule to review/update `AGENTS.md`, `docs/PROJECT_STATE.md`, and `docs/INTERFACES.md` on every daily prompt; added Day 2 entry to `docs/INTERFACES.md` change log.
- 2026-12-19 - Verified all 4 golden UART checksums programmatically and fixed 6 semantic invalid vectors in `tests/golden/protocol_vectors.json` to carry valid XOR checksums so they test code/seq/field validation rather than short-circuiting on checksum mismatch.
- 2026-12-19 - Kept `configs/default.yaml` unchanged for Day 3; `DriverOutput` reuses `m5.*` and `m4.stale_s`. `output-test` stops heartbeat without sending a final `W` so timeout-to-WHITE is exercised genuinely.
- 2026-12-20 - Omitted `half=False` on CPU inference in `VehicleDetector` and `export_onnx.py` because Ultralytics `8.4.249` emits a deprecation warning for `half` (use `half=True` only when CUDA is active). Kept `configs/default.yaml` unchanged for Day 4.
- 2026-12-20 - `tools/export_onnx.py` checks `importlib.util.find_spec("onnx")` and skips cleanly instead of letting Ultralytics auto-install packages silently.
- 2026-12-20 - Fed SOVA-filtered `Detection` objects into Ultralytics `BYTETracker` (`ultralytics 8.4.249`) via a lightweight NumPy adapter instead of calling `model.track()`, keeping `config.m1.conf` and optional `far_roi` under SOVA's control (`docs/ARCHITECTURE.md`).
- 2026-12-20 - Kept `configs/default.yaml` unchanged for Day 5; `configs/bytetrack.yaml` carries Ultralytics `8.4.249` defaults and runtime overrides inject `config.m1.conf`, `track_buffer`, and `match_thresh`. Retained recently lost activated tracks in `VehicleTracker` metadata for `config.m3.recent_lost_window_s` even if `BYTETracker` evicts them earlier (`track_buffer`).

## Parameters changed from configs/default.yaml (value - evidence)

## Measured facts (only from real runs: machine, FPS, latency, ranges, errors)
- Machine: Windows-11-10.0.22000-SP0, 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz (4 logical cores), 7.8 GB RAM, Intel(R) UHD Graphics (PyTorch CUDA unavailable), Python 3.13.3, OpenCV 5.1.0, NumPy 2.5.5.
- Day 2 I/O (`docs/BENCHMARK.md`, deterministic mode):
  - `FileSource (video1.mp4)` 848x478 (300 frames, container fps=55.75): 847.3 FPS, mean=1.17 ms, p50=0.99 ms, p95=2.59 ms, drops=0.
  - `FileSource (synthetic 720p)` 1280x720 (150 frames, container fps=30.00): 422.7 FPS, mean=2.34 ms, p50=2.04 ms, p95=4.03 ms, drops=0.
  - Camera index 0: not detected / failed to open (skipped).
- Replay CLI smoke check (`video1.mp4`, deterministic, 30 frames): avg FPS=831.8, read mean=1.36 ms, p50=0.94 ms, p95=2.97 ms.
- Tests: `.venv\Scripts\python.exe -m pytest -q` -> `89 passed in 33.72s` (includes Day 3 fuzz test, Day 4 YOLOv8n test, and Day 5 ByteTrack tests).
- Day 4 weights: `models/yolov8n.pt` downloaded once via Ultralytics (`6,549,796` bytes, 80 COCO class names; gitignored).
- Day 4 M1 benchmark (`docs/BENCHMARK.md`, `video3.mp4` 1280x720, 30 frames, CPU, `conf=0.40`, `iou=0.50`, `ultralytics 8.4.249`, `torch 2.16.0+cpu`):
  - `imgsz=480 far_roi=off`: 15.51 FPS, mean=64.47 ms, p50=66.15 ms, p95=74.02 ms, dets/frame=2.13
  - `imgsz=480 far_roi=on`:  9.90 FPS, mean=101.00 ms, p50=100.56 ms, p95=117.44 ms, dets/frame=2.20
  - `imgsz=640 far_roi=off`: 12.59 FPS, mean=79.41 ms, p50=76.64 ms, p95=91.03 ms, dets/frame=2.20
  - `imgsz=640 far_roi=on`:  5.48 FPS, mean=182.38 ms, p50=169.11 ms, p95=265.12 ms, dets/frame=2.23
  - `imgsz=960 far_roi=off`: 5.58 FPS, mean=179.13 ms, p50=176.82 ms, p95=201.81 ms, dets/frame=1.53
  - `imgsz=960 far_roi=on`:  3.41 FPS, mean=293.00 ms, p50=291.50 ms, p95=343.48 ms, dets/frame=1.57
- Day 4 `m1-demo` headless smoke check (`video3.mp4`, `--deterministic --max-frames 20`): `avg_fps=12.39, dets_total=44, dets_per_frame=2.20, m1_detect mean=80.29 ms p50=77.50 ms p95=89.84 ms`.
- Day 4 `tools/export_onnx.py`: skipped cleanly (`onnx` and `onnxruntime` not installed in `.venv`).
- Day 5 `m1-run` headless checks (`--deterministic --max-frames 60`, `conf=0.40`, `use_low_conf=False`, CPU):
  - `data/raw/video3.mp4` (1280x720, 60 frames, `0.98 s`): `unique_tracks=11`, `avg_fps=13.21`, `dets_per_frame=1.77`, `m1_total mean=84.25 ms p50=73.63 ms p95=105.13 ms`; `m1_stats.py`: `tracks/min=670.34`, `active_span mean=14.00 max=48`, `hits mean=9.64`, `very_short(<=5)=6/11 (54.5%)`.
  - `data/raw/video1.mp4` (848x478, 60 frames, `1.06 s`): `unique_tracks=2`, `avg_fps=15.89`, `dets_per_frame=0.08`, `m1_total mean=62.30 ms p50=60.15 ms p95=72.78 ms`; `m1_stats.py`: `tracks/min=113.39`, `active_span mean=2.50 max=3`, `hits mean=2.50`, `very_short(<=5)=2/2 (100.0%)`.
- Day 3 `output-test` (loopback, headless, `pyserial 3.5`):
  - `--sequence G,R,W --hold 1 --headless`: `sent=31 acks=31 invalid_replies=0 send_failures=0 errors=0 rtt_ms(min/mean/p95)=0.07/0.14/0.27`, `sim_led=WHITE timed_out=True` (already WHITE before timeout).
  - `--sequence R,G --hold 0.3 --headless`: `sent=7 acks=7 invalid_replies=0 send_failures=0 errors=0 rtt_ms(min/mean/p95)=0.11/0.20/0.36`, `sim_led=WHITE timed_out=True reverted_at_ms=443.90`.

## Known issues
- `.venv` uses Python 3.13.3; spec requests Python 3.10–3.12 (`sova doctor` reports `WARN`).
- Live camera capture (`--source 0`) and interactive OpenCV GUI (`--show` / virtual LED window) were not visually verified in this environment (no camera detected; ran `--headless`).
- Real ESP32 serial hardware (`--transport serial`) was not verified (Day 14 firmware/hardware pending).
- `data/raw/` contains `video1.mp4`..`video5.mp4` and a large zip; verify clip metadata/height notes before Day 16.
- `onnx`, `onnxruntime`, and `onnxslim` are not installed in `.venv`, so `tools/export_onnx.py` skips export and CPU comparison.
- `m1-demo --show` and `m1-run --show` interactive OpenCV GUIs were not visually verified in this session (ran headless `--deterministic`).
- Track-ID stability on real clips by eye (`m1-run --show`) and real ID-switch rates (need Day 16 ground truth) were not measured.

## BLOCKERS (needs a human)

## Next-day first steps
- Day 6: M2 UFLD-v2 lane backend (`third_party/ufld_v2/`, `models/culane_res18.pth`, `src/sova/m2_lane/ufld_backend.py`, `m2-demo`, `docs/M2_UFLD_ASSESSMENT.md`).

## Command cheat sheet
python -m sova doctor
python -m sova record --source 0 --out data/raw/test_cam
python -m sova replay data/raw/test_cam.mp4 --show
python -m sova output-test --transport loopback --sequence G,R,W --hold 1
python -m sova m1-demo --source data/raw/video3.mp4 --show
python -m sova m1-run data/raw/video3.mp4 --out logs/m1_video3.jsonl --show
python tools/m1_stats.py logs/m1_video3.jsonl
python tools/benchmark_io.py
python tools/benchmark_m1.py --video data/raw/video3.mp4 --max-frames 30
python tools/export_onnx.py
python -m pytest -q
