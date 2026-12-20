# SOVA Architecture Notes

This document records key implementation decisions made across SOVA modules.

## M1: Vehicle Perception and Tracking (YOLOv8n + ByteTrack)

### ByteTrack Integration Choice (Day 5)

SOVA uses **Ultralytics `BYTETracker`** (`ultralytics 8.4.249`,
`ultralytics.trackers.byte_tracker.BYTETracker`) fed directly with our filtered
`list[Detection]` objects via a lightweight NumPy-backed adapter
(`xywh`, `conf`, `cls`, `__len__`, `__getitem__`), rather than calling
`model.track()`.

**Reasons for this choice:**
- Keeps confidence filtering (`config.m1.conf`, default `0.40`) under SOVA's control.
- Preserves the optional far-ROI upscale + class-aware NMS pass from
  `VehicleDetector.detect()` before association.
- Keeps detection (`detector.py`) and tracking (`tracker.py`) cleanly separated
  and independently unit-testable with synthetic boxes and no model weights.
- Avoids coupling SOVA to Ultralytics' predictor/mode wrapper state.

**Installed Ultralytics `bytetrack.yaml` defaults (`8.4.249`):**
- `tracker_type: bytetrack`
- `track_high_thresh: 0.25`
- `track_low_thresh: 0.1`
- `new_track_thresh: 0.25`
- `track_buffer: 30`
- `match_thresh: 0.8`
- `fuse_score: True`

These defaults are copied into `configs/bytetrack.yaml` and overridden at runtime:
- `track_buffer` <- `config.m1.tracker.track_buffer`
- `match_thresh` <- `config.m1.tracker.match_thresh`
- `track_high_thresh`, `new_track_thresh` <- `config.m1.conf`

### Low-Confidence Second-Stage Association

- Default (`config.m1.tracker.use_low_conf: false`): detections below
  `config.m1.conf` (default `0.40`) are discarded **before** entering
  `BYTETracker.update()`. This matches the Phase 1 report design.
- Experimental (`config.m1.tracker.use_low_conf: true`, Day 17):
  `VehiclePerception` lowers the detector threshold to
  `min(track_low_thresh, config.m1.conf)` so ByteTrack's second association
  stage can recover tracks using low-confidence boxes in
  `(track_low_thresh, config.m1.conf)`.

### Track States, History, and Lost-Track Window

- `bottom_center = ((x1 + x2) / 2, y2)` in original-frame pixels.
- `history` is a bounded `deque(maxlen=config.m1.history_len)` storing real
  observed `(t, x, y)` points oldest-first (lost frames do not append
  predicted points).
- `state` is `tentative` while `hits < config.m3.min_track_hits`, `confirmed`
  once `hits >= config.m3.min_track_hits`, and `lost` when unmatched.
- Activated tracks that become unmatched remain in the output with
  `state=lost` only while `(packet.t - last_seen_t) <= config.m3.recent_lost_window_s`,
  allowing M3 to detect a vanished oncoming vehicle instead of treating the
  lane as clear.
- Any exception inside `VehiclePerception.process()` returns an `M1Output` with
  `ok=False` and empty `tracks`, never raising.
