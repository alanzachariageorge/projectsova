# SOVA project state
Last updated: 2026-12-19
Current day: 2

## Day log
| Day | Scope | Status | Tag | Notes |
| --- | --- | --- | --- | --- |
| 1 | Bootstrap, env, config, contracts | done | | Repaired `.venv` deps on 2026-12-19; Python 3.13.3 (WARN) |
| 2 | Video I/O, recorder, replay, HUD | done | day02 | Sources, recorder, replay, timing, HUD, benchmark, 48 tests pass |
| 3 | M5 software: protocol, virtual LED, ESP32 sim | todo | | |
| 4 | M1 detection | todo | | |
| 5 | M1 tracking | todo | | |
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

## Parameters changed from configs/default.yaml (value - evidence)

## Measured facts (only from real runs: machine, FPS, latency, ranges, errors)
- Machine: Windows-11-10.0.22000-SP0, 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz (4 logical cores), 7.8 GB RAM, Intel(R) UHD Graphics (PyTorch CUDA unavailable), Python 3.13.3, OpenCV 5.1.0, NumPy 2.5.5.
- Day 2 I/O (`docs/BENCHMARK.md`, deterministic mode):
  - `FileSource (video1.mp4)` 848x478 (300 frames, container fps=55.75): 847.3 FPS, mean=1.17 ms, p50=0.99 ms, p95=2.59 ms, drops=0.
  - `FileSource (synthetic 720p)` 1280x720 (150 frames, container fps=30.00): 422.7 FPS, mean=2.34 ms, p50=2.04 ms, p95=4.03 ms, drops=0.
  - Camera index 0: not detected / failed to open (skipped).
- Replay CLI smoke check (`video1.mp4`, deterministic, 30 frames): avg FPS=831.8, read mean=1.36 ms, p50=0.94 ms, p95=2.97 ms.
- Tests: `.venv\Scripts\python.exe -m pytest -q` -> `48 passed in 4.19s`.

## Known issues
- `.venv` uses Python 3.13.3; spec requests Python 3.10–3.12 (`sova doctor` reports `WARN`).
- Live camera capture (`--source 0`) and interactive OpenCV GUI (`--show`) were not verified in this environment (no camera detected).
- `data/raw/` contains `video1.mp4`..`video5.mp4` and a large zip; verify clip metadata/height notes before Day 16.

## BLOCKERS (needs a human)

## Next-day first steps
- Day 3: M5 driver output software side (`protocol.py`, `tests/golden/protocol_vectors.json`, `transport.py`, `esp32_sim.py`, `virtual_led.py`, `module.py`, CLI `output-test`).

## Command cheat sheet
python -m sova doctor
python -m sova record --source 0 --out data/raw/test_cam
python -m sova replay data/raw/test_cam.mp4 --show
python tools/benchmark_io.py
python -m pytest -q
