# M2 UFLD-v2 (CULane, ResNet-18) Reality Check & Assessment

- **Date:** 2026-12-21
- **Model:** Ultra-Fast-Lane-Detection-v2 (`culane_res18.py`, commit `c903880678454dfd9b55a63022368db05c00bc6d`, MIT licence)
- **Weights:** `models/culane_res18.pth` (`825,264,756` bytes, downloaded from the official README Google Drive link)
- **Hardware:** Windows 11, Intel Core i3-1115G4 @ 3.00 GHz (4 logical cores), 7.8 GB RAM, CPU only (no CUDA)
- **Runtime:** Python 3.13.3, PyTorch `2.16.0+cpu`, torchvision `0.29.2+cpu`, OpenCV `5.1.0`
- **Screenshots:** `docs/figures/m2_ufld/` (3 evenly spaced frames per clip, 18 images total)

## Quantitative Summary (15 evenly spaced frames per clip; 14 read from `video2.mp4`)

`init + warmup`: `11.99 s` (first cold inference before warmup is ~`4.7 s`; subsequent CPU frames are ~`0.43–0.74 s`).

| Clip | Resolution | Source FPS | Sampled | Lanes/frame | `>=1` lane | `>=2` lanes | Slots `{0,1,2,3}` | Mean exist conf | Total ms (mean / p50 / p95) | Breakdown ms (pre / infer / post) | Avg FPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `video1.mp4` | 848×478 | 55.75 | 15 | 1.60 | 73.3% | 60.0% | `{0:0, 1:7, 2:7, 3:10}` | 0.790 | 505.3 / 499.1 / 595.4 | 21.6 / 477.8 / 5.8 | 1.98 |
| `video1_rec.mp4` | 848×478 | 55.75 | 15 | 0.87 | 53.3% | 33.3% | `{0:0, 1:3, 2:3, 3:7}` | 0.808 | 426.3 / 428.0 / 472.0 | 17.2 / 408.1 / 1.0 | 2.35 |
| `video2.mp4` | 848×478 | 58.18 | 14 | 0.93 | 42.9% | 28.6% | `{0:1, 1:4, 2:4, 3:4}` | 0.829 | 450.7 / 444.2 / 501.2 | 17.9 / 431.7 / 1.1 | 2.22 |
| `video3.mp4` | 1280×720 | 59.92 | 15 | 1.53 | 60.0% | 60.0% | `{0:2, 1:7, 2:7, 3:7}` | 0.823 | 442.8 / 442.3 / 500.4 | 17.9 / 423.1 / 1.8 | 2.26 |
| `video4.mp4` | 720×1280 | 60.01 | 15 | 0.07 | 6.7% | 0.0% | `{0:0, 1:1, 2:0, 3:0}` | 0.594 | 465.0 / 459.4 / 531.6 | 18.9 / 445.6 / 0.5 | 2.15 |
| `video5.mp4` | 1280×720 | 60.13 | 15 | 1.93 | 80.0% | 66.7% | `{0:2, 1:10, 2:7, 3:10}` | 0.813 | 742.8 / 539.9 / 1167.0 | 35.1 / 704.2 / 3.4 | 1.35 |

Notes on latency:
- Inference dominates CPU time (~95% of `ufld_total`), primarily due to the `1600×320` input and large fully connected classification head (`2048 × 91,224` parameters).
- On this CPU-only laptop, UFLD-v2 alone runs at **1.35–2.35 FPS**, far below the Day 13 proposed target of **10 FPS / 300 ms p95** even before adding YOLOv8n (`m1` takes ~79 ms/frame at `imgsz=640`). Running UFLD-v2 on every frame is not viable on this CPU; `m2.run_every_n > 1`, a classical fallback (Day 7), and/or ONNX/smaller models will be needed.

## Visual Observations (from inspecting the saved screenshots)

### What works
- **Clear unobstructed road with dashed centre line and left road edge:** In `video5_f00846.png`, `L1` (conf `0.94`) tracks the unpaved/faded left road edge and `L2` (conf `0.95`) cleanly follows the dashed white centre line even alongside a car ahead and an oncoming pickup truck.
- **Partial centre-line tracking under moderate shadow:** In `video3_f05246.png` and `video3_f08994.png`, `L2` (`0.77` and `0.83`) aligns well with the dashed centre line despite tree shadows and partial lower-frame occlusion.

### Where it fails
1. **Heavy foreground occlusion (motorcycle filming setup):** All clips in `data/raw/` are filmed from a motorcycle/pillion viewpoint with the rider's left mirror, arm, blue shoulder, and helmet covering 25–45% of the lower/right frame. The model frequently misses markings or hallucinates jagged outer lanes across the rider's body and helmet:
   - `video2_f03572.png`: hallucinates a jagged `L2` (`0.85`) polyline purely on the rider's blue shirt while missing the actual centre line on a curve.
   - `video3_f05246.png`, `video3_f08994.png`, `video5_f02964.png`: `L3` (`0.78–0.79`) tracks the silhouette of the helmet/shoulder/wall rather than a lane line.
   - `video3_f01499.png`: rider's hand + mirror + shadow leave `0` detected lanes even though a white dashed centre line is clearly visible.
2. **Duplicate / misaligned lanes and vehicle edges:**
   - `video1_f00481.png`: `L2` (`0.88`) sits noticeably right of the visible dashed centre line, and `L1` (`0.67`) tracks the rider's arm/mirror edge instead of the left road boundary.
   - `video1_f01685.png`: `L2` (`0.67`) and `L3` (`0.89`) overlap on the same dashed centre line.
   - `video1_f02888.png`: `L2` (`0.76`) drifts right of the dashed line and `L3` (`0.78`) runs over the rider's shoulder/wall.
   - `video5_f00846.png`: `L3` (`0.87`) jumps across the oncoming pickup truck.
   - `video1_rec_f00629.png`: `L1` (`0.72`) tracks the mirror/road edge poorly and `L3` (`0.94`) predicts a phantom lane from under the oncoming truck.
3. **Zero detections on clear single-marking frames & curves/occlusion by large vehicles:**
   - `video1_rec_f00179.png`, `video1_rec_f01079.png`: `0` lanes detected despite a clearly visible dashed/solid white centre line.
   - `video2_f01020.png`: `0` lanes detected under dappled tree shadow despite a clear dashed centre line.
   - `video2_f06123.png`: `0` lanes detected with a blue bus directly ahead occluding the left side of the road.
   - `video5_f05081.png`: misses the centre line beside a white truck ahead and places `L3` (`0.73`) on the grass/compound wall edge.
4. **Overconfident false positives:** Mean per-lane existence probability on detected lanes is **0.79–0.83** even on frames where the predicted polylines lie on a helmet, jacket, or truck (`video2_f03572.png` `0.85`, `video1_rec_f00629.png` `0.94`, `video5_f00846.png` `0.87`). **Raw UFLD-v2 existence probability alone cannot be trusted as `lane_conf` in Day 7.**
5. **Rotated / portrait clip (`video4.mp4`):** All three screenshots (`video4_f00909.png`, `video4_f03181.png`, `video4_f05454.png`) show the image is rotated 90° sideways (`720×1280` portrait with the horizon vertical). UFLD-v2 produces `>=2` lanes on **0.0%** of frames (`0.07` lanes/frame). This clip needs rotation/re-export or replacement before evaluation.

### Conditions NOT present / NOT tested in `data/raw/`
- **Night, dusk, rain, wet road:** Not present in `data/raw/` — **not tested**.
- **Severe headlight/sun glare:** Only bright daylight and dappled tree shadows appear in `data/raw/` — direct glare **not tested**.
- **High unobstructed truck/bus windshield mount:** None of the current clips match the intended heavy-vehicle forward camera mount; motorcycle mirror/helmet occlusion severely depresses detection quality.

## Implications for Day 7 and Later
1. Day 7 **must** combine UFLD-v2 with geometric plausibility checks (vertical span, slope/curvature consistency, polynomial residual, overlap suppression) and the classical lane fallback — raw existence confidence (`~0.8`) is far too high on hallucinated lanes.
2. When `<2` usable boundaries survive, Day 7 must emit `synthetic=True` and low `lane_conf` so M4 refuses to output `SAFE`.
3. Re-record clips from a clear, unobstructed forward mount (no helmet/mirror/arm in frame) and fix or replace `video4.mp4` (rotated 90°).
4. On this CPU-only laptop, plan to run lane inference at reduced cadence (`m2.run_every_n`) or rely on the classical fallback when real-time throughput is required.
