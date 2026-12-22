# M2 Reference Repository Benchmark (`amalh918/SOVA`)

- **Date:** 2026-12-21
- **Reference repo:** `https://github.com/amalh918/SOVA.git` (cloned outside repo into scratch; no LICENSE file present in root — concepts adapted cleanly into SOVA's M2 contracts)
- **Hardware:** Windows 11, Intel Core i3-1115G4 @ 3.00 GHz (4 logical cores), 7.8 GB RAM, CPU only
- **Clips tested:** `video5.mp4` (1280×720, ROI `(0, 260, 1280, 516)`), `video3.mp4` (1280×720, ROI `(0, 230, 1280, 486)`), `video1.mp4` (848×478, ROI `(0, 160, 848, 330)`), `video2.mp4` (848×478, ROI `(0, 160, 848, 330)`). `video4.mp4` skipped (rotated 90° portrait).
- **Segments:** 9 contiguous frames per clip (`video5: 836..844`, `video3: 5236..5244`, `video1: 1675..1683`, `video2: 1010..1018`); UFLD outputs cached once per frame so all UFLD-based methods were evaluated on identical model tensors.
- **Visual grids:** `logs/ref_compare/` (gitignored).

## Quantitative Comparison (Measured)

| Clip | Method | Mean ms | Eff. FPS | Avail % | `>=2` b % | Mean b | Active sources |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `video5` | `ufld_official` | 429.2 | 2.3 | 100.0 | 100.0 | 3.00 | `ufld` |
| `video5` | `ufld_direct_roi` | 393.1 | 2.5 | 100.0 | 100.0 | 2.22 | `ufld` |
| `video5` | `ufld_roi_validated_smoothed` | 396.9 | 2.5 | 100.0 | 100.0 | 2.11 | `ufld` |
| `video5` | `classical_only` | 50.3 | 19.9 | 100.0 | 100.0 | 3.67 | `classical_markings`, `classical_road_edge`, `temporal_hold` |
| `video5` | **`hybrid_strided`** | **137.8** | **7.3** | **100.0** | **100.0** | **2.11** | `classical_markings`, `classical_road_edge`, `temporal_hold`, `ufld` |
| `video3` | `ufld_official` | 456.0 | 2.2 | 88.9 | 55.6 | 1.44 | `ufld` |
| `video3` | `ufld_direct_roi` | 427.3 | 2.3 | 44.4 | 44.4 | 1.11 | `ufld` |
| `video3` | `ufld_roi_validated_smoothed` | 427.6 | 2.3 | 88.9 | 88.9 | 1.78 | `temporal_hold`, `ufld` |
| `video3` | `classical_only` | 10.5 | 95.3 | 100.0 | 100.0 | 4.00 | `classical_markings` |
| `video3` | **`hybrid_strided`** | **155.6** | **6.4** | **100.0** | **100.0** | **2.44** | `classical_markings`, `ufld` |
| `video1` | `ufld_official` | 430.7 | 2.3 | 88.9 | 66.7 | 2.00 | `ufld` |
| `video1` | `ufld_direct_roi` | 482.7 | 2.1 | 100.0 | 100.0 | 3.00 | `ufld` |
| `video1` | `ufld_roi_validated_smoothed` | 483.7 | 2.1 | 100.0 | 88.9 | 1.89 | `ufld` |
| `video1` | `classical_only` | 13.3 | 75.2 | 100.0 | 100.0 | 2.78 | `classical_markings` |
| `video1` | **`hybrid_strided`** | **164.6** | **6.1** | **100.0** | **55.6** | **1.56** | `classical_markings`, `temporal_hold`, `ufld` |
| `video2` | `ufld_official` | 472.4 | 2.1 | 0.0 | 0.0 | 0.00 | — |
| `video2` | `ufld_direct_roi` | 467.7 | 2.1 | 55.6 | 33.3 | 0.89 | `ufld` |
| `video2` | `ufld_roi_validated_smoothed` | 468.0 | 2.1 | 77.8 | 0.0 | 0.78 | `temporal_hold`, `ufld` |
| `video2` | `classical_only` | 12.2 | 81.8 | 100.0 | 100.0 | 3.33 | `classical_markings`, `temporal_hold` |
| `video2` | **`hybrid_strided`** | **167.4** | **6.0** | **100.0** | **100.0** | **3.22** | `classical_markings`, `temporal_hold`, `ufld` |

*Note: `avail %` and `>=2 b %` measure output presence, NOT ground-truth accuracy. Visual inspection below is required to judge correctness.*

## Visual Assessment & Integration Decision

1. **No method reaches 100% accuracy** on the current motorcycle-mounted clips because a rider's helmet, shirt, and mirror occlude 25–55% of frames (e.g. `video2 f=3572`, where even `hybrid:ufld` with Direct ROI predicts two straight lines across the rider's blue shirt at `conf=0.76`).
2. **`DirectROITransform` is a dramatic improvement over `OfficialFullFrameTransform`:**
   - On `video5 f=846`, `video1 f=1685`, and `video3 f=8994`, integrated `hybrid:ufld` cleanly tracks both the unpaved left road edge and the dashed white centre line, ignoring the white pickup truck, mirror, and helmet.
3. **Integrated road-edge detection (`classical_road_edge`)** is valuable on unmarked Indian road edges when painted markings are missing. We adapted it into `src/sova/m2_lane/road_edge.py` with an added **HSV saturation seed guard** (`seed_max_mean_sat=55.0`) so strongly coloured occlusions (e.g. blue shirt over the lower-center seed in `video2 f=3572`) are rejected rather than segmented as asphalt. Road-edge-only confidence is capped at `m2.road_edge.max_conf=0.45` (`< lane_conf_min=0.50`).
4. **Winner integrated into `project_sova`:** `hybrid` mode (`config.m2.backend=auto` -> `hybrid` when weights load, permanent fallback to `classical` on failure) combining:
   - Strided UFLD-v2 `DirectROITransform` (`m2.hybrid.ufld_stride=3`),
   - Fast HSV bilateral pavement-flank ridge classical markings (`~15–20 ms`),
   - Integrated Lab road-edge fallback (`road_edge.py`), and
   - `raw_loc_prob` + zigzag sign-flip + RANSAC + slope/curvature + duplicate/crossing filters (`geometry.py`).
5. **Measured `project_sova` integrated checks (`logs/m2_hybrid_final/`):**
   - `video5 f=846`: `hybrid:ufld synth=False bounds=2 ego=0 conf=0.801` (clean left edge + centre line, truck ignored).
   - `video1 f=1685`: `hybrid:ufld synth=False bounds=2 ego=0 conf=0.776` (clean left edge + centre line).
   - `video3 f=8994`: `hybrid:ufld synth=False bounds=2 ego=0 conf=0.771` (clean left edge + centre line).
   - `video2 f=3572`: **rejected** after adding `is_ego_region_road_like()` (`synth=True conf=0.075`; blue-shirt interior measured `S_mean=132.0` vs asphalt `39.9–42.4`).
   - `m2-demo --backend auto --max-frames 60 --speed 1.0` (`video5`, `async=True`): **`avg_fps=34.16`, `mean=29.27 ms`, `p50=23.68 ms`, `p95=41.78 ms`, `playback=0.91x`** (eliminated the `p95=526.26 ms` synchronous stall).
6. **2026-12-22 `road1.mp4` (1920×1080) side-by-side root-cause fix (`logs/diff_ref_vs_ours/`, `logs/road1_final_check/`):**
   - Raw UFLD decoding matched `amalh918/SOVA` `m2_lane/processor.py` within `±0.01` exist/loc probability on identical ROIs.
   - Root cause of dropped clean lanes on 1080p `road1.mp4` (`f=528`, `slot 1 res=8.2 px`, `slot 3 res=7.2 px`) and 4K `road2.mp4`: hardcoded `ransac_inlier_px=8.0` (not width-scaled) + random 3-point RANSAC + `ego_max_mean_sat=65.0` rejecting wet/muddy shoulder (`S=66.6`).
   - After scaling tolerances by `img_width / 1280.0`, adding a direct quadratic fit fast-path before RANSAC, setting `ufld_roi` to `0.32..0.68`, and raising `ego_max_mean_sat=85.0`: `road1` hit **`f=300 (0.811)`, `f=528 (b=3, 0.856)`, `f=600 (b=3, 0.861)`, `f=750 (b=3, 0.871)`, `f=900 (0.712)`**, while `video2 f=3572` blue shirt stayed rejected (`synth=True, 0.075`).
