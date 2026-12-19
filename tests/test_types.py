"""Tests for SOVA data contracts in src/sova/types.py."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, fields

import numpy as np
import pytest

from sova.types import (
    CODE_TO_LED,
    DECISION_TO_LED,
    LED_TO_CODE,
    Decision,
    Detection,
    Direction,
    EgoSpeed,
    FramePacket,
    LaneBoundary,
    LaneRegion,
    LaneRole,
    Led,
    M1Output,
    M2Output,
    M3Output,
    M4Output,
    SceneSummary,
    Track,
    TrackState,
    VehicleState,
)


def _field_names(cls: type) -> list[str]:
    return [f.name for f in fields(cls)]


def test_exact_enums_and_mappings() -> None:
    assert [e.value for e in Decision] == ["SAFE", "UNSAFE", "UNCERTAIN"]
    assert [e.value for e in Led] == ["GREEN", "RED", "WHITE"]
    assert LED_TO_CODE == {Led.GREEN: "G", Led.RED: "R", Led.WHITE: "W"}
    assert CODE_TO_LED == {"G": Led.GREEN, "R": Led.RED, "W": Led.WHITE}
    assert DECISION_TO_LED == {
        Decision.SAFE: Led.GREEN,
        Decision.UNSAFE: Led.RED,
        Decision.UNCERTAIN: Led.WHITE,
    }
    assert [e.value for e in LaneRole] == [
        "EGO_AHEAD",
        "OPPOSITE",
        "ADJACENT_SAME",
        "OFF_ROAD",
        "UNKNOWN",
    ]
    assert [e.value for e in Direction] == ["ONCOMING", "SAME_DIR", "STATIONARY", "UNKNOWN"]
    assert [e.value for e in TrackState] == ["tentative", "confirmed", "lost"]


def test_exact_dataclass_fields_no_extras() -> None:
    assert _field_names(FramePacket) == ["frame_id", "t", "image", "source_id"]
    assert _field_names(Detection) == ["cls_id", "cls_name", "conf", "xyxy"]
    assert _field_names(Track) == [
        "track_id",
        "cls_name",
        "conf",
        "xyxy",
        "bottom_center",
        "history",
        "state",
        "age",
        "hits",
        "time_since_update",
        "frame_id",
        "t",
    ]
    assert _field_names(M1Output) == ["frame_id", "t", "tracks", "n_detections", "latency_ms", "ok"]
    assert _field_names(LaneBoundary) == ["idx", "points", "poly", "conf", "synthetic"]
    assert _field_names(LaneRegion) == [
        "region_id",
        "polygon",
        "left_boundary",
        "right_boundary",
        "role",
    ]
    assert _field_names(M2Output) == [
        "frame_id",
        "t",
        "boundaries",
        "regions",
        "ego_region_id",
        "lane_conf",
        "ego_ref_x_bottom",
        "synthetic",
        "backend",
        "age_frames",
        "latency_ms",
        "ok",
    ]
    assert _field_names(VehicleState) == [
        "track_id",
        "cls_name",
        "lane_role",
        "lateral_m",
        "dist_m",
        "dist_sigma_m",
        "dist_filtered_m",
        "v_rel_mps",
        "ttc_s",
        "ttc_valid",
        "direction",
        "est_conf",
        "flags",
    ]
    assert _field_names(SceneSummary) == [
        "nearest_oncoming",
        "lead_ahead",
        "recent_oncoming_lost",
        "n_oncoming",
    ]
    assert _field_names(EgoSpeed) == ["mps", "t", "source", "valid"]
    assert _field_names(M3Output) == [
        "frame_id",
        "t",
        "vehicles",
        "scene",
        "ego_speed",
        "calib_ok",
        "image_quality",
        "latency_ms",
        "ok",
    ]
    assert _field_names(M4Output) == [
        "frame_id",
        "t",
        "raw",
        "final",
        "risk",
        "confidence",
        "d_required_m",
        "d_available_m",
        "reasons",
        "fsm_state",
        "ok",
    ]


def test_roundtrip_to_dict_json_serializable() -> None:
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    pkt = FramePacket(frame_id=1, t=12.5, image=img, source_id="cam0")
    assert json.loads(json.dumps(pkt.to_dict())) == {
        "frame_id": 1,
        "t": 12.5,
        "image_shape": [48, 64, 3],
        "image_dtype": "uint8",
        "source_id": "cam0",
    }

    det = Detection(cls_id=2, cls_name="car", conf=0.85, xyxy=(10.0, 20.0, 50.0, 60.0))
    assert json.loads(json.dumps(det.to_dict()))["cls_name"] == "car"

    trk = Track(
        track_id=7,
        cls_name="car",
        conf=0.9,
        xyxy=(10.0, 20.0, 50.0, 60.0),
        bottom_center=(30.0, 60.0),
        history=((12.4, 29.0, 59.0), (12.5, 30.0, 60.0)),
        state=TrackState.confirmed,
        age=5,
        hits=5,
        time_since_update=0,
        frame_id=1,
        t=12.5,
    )
    m1 = M1Output(frame_id=1, t=12.5, tracks=[trk], n_detections=1, latency_ms=14.2, ok=True)
    m1_json = json.loads(json.dumps(m1.to_dict()))
    assert m1_json["tracks"][0]["state"] == "confirmed"
    assert m1_json["tracks"][0]["history"] == [[12.4, 29.0, 59.0], [12.5, 30.0, 60.0]]

    lb = LaneBoundary(
        idx=0,
        points=np.array([[10.0, 40.0], [12.0, 20.0]], dtype=np.float32),
        poly=(0.0, 0.1, 10.0),
        conf=0.75,
        synthetic=False,
    )
    lr = LaneRegion(
        region_id=0,
        polygon=np.array([[0.0, 48.0], [20.0, 48.0], [15.0, 20.0]], dtype=np.float32),
        left_boundary=0,
        right_boundary=None,
        role="EGO",
    )
    m2 = M2Output(
        frame_id=1,
        t=12.5,
        boundaries=[lb],
        regions=[lr],
        ego_region_id=0,
        lane_conf=0.75,
        ego_ref_x_bottom=32.0,
        synthetic=False,
        backend="classical",
        age_frames=0,
        latency_ms=8.1,
        ok=True,
    )
    m2_json = json.loads(json.dumps(m2.to_dict()))
    assert m2_json["regions"][0]["role"] == "EGO"
    assert m2_json["boundaries"][0]["poly"] == [0.0, 0.1, 10.0]

    vs = VehicleState(
        track_id=7,
        cls_name="car",
        lane_role=LaneRole.OPPOSITE,
        lateral_m=3.1,
        dist_m=45.0,
        dist_sigma_m=4.5,
        dist_filtered_m=44.2,
        v_rel_mps=-15.0,
        ttc_s=2.95,
        ttc_valid=True,
        direction=Direction.ONCOMING,
        est_conf=0.8,
        flags=("ok",),
    )
    scene = SceneSummary(
        nearest_oncoming=vs,
        lead_ahead=None,
        recent_oncoming_lost=False,
        n_oncoming=1,
    )
    ego = EgoSpeed(mps=8.33, t=12.5, source="manual", valid=True)
    m3 = M3Output(
        frame_id=1,
        t=12.5,
        vehicles=[vs],
        scene=scene,
        ego_speed=ego,
        calib_ok=True,
        image_quality=0.95,
        latency_ms=3.0,
        ok=True,
    )
    m3_json = json.loads(json.dumps(m3.to_dict()))
    assert m3_json["scene"]["nearest_oncoming"]["direction"] == "ONCOMING"
    assert m3_json["ego_speed"]["source"] == "manual"

    m4 = M4Output(
        frame_id=1,
        t=12.5,
        raw=Decision.UNSAFE,
        final=Decision.UNSAFE,
        risk=0.85,
        confidence=0.8,
        d_required_m=95.0,
        d_available_m=44.2,
        reasons=("ONCOMING_TOO_CLOSE",),
        fsm_state="UNSAFE",
        ok=True,
    )
    m4_json = json.loads(json.dumps(m4.to_dict()))
    assert m4_json["raw"] == "UNSAFE"
    assert m4_json["reasons"] == ["ONCOMING_TOO_CLOSE"]


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="conf"):
        Detection(cls_id=0, cls_name="car", conf=1.1, xyxy=(0.0, 0.0, 10.0, 10.0))
    with pytest.raises(ValueError, match="conf"):
        Detection(cls_id=0, cls_name="car", conf=-0.01, xyxy=(0.0, 0.0, 10.0, 10.0))
    with pytest.raises(ValueError, match="x1 <= x2"):
        Detection(cls_id=0, cls_name="car", conf=0.5, xyxy=(10.0, 0.0, 5.0, 10.0))
    with pytest.raises(ValueError, match="image"):
        FramePacket(frame_id=0, t=0.0, image=np.zeros((10, 10), dtype=np.uint8), source_id="s")
    with pytest.raises(ValueError, match="dtype"):
        FramePacket(frame_id=0, t=0.0, image=np.zeros((10, 10, 3), dtype=np.float32), source_id="s")
    with pytest.raises(ValueError, match="role"):
        LaneRegion(
            region_id=0,
            polygon=np.zeros((3, 2)),
            left_boundary=None,
            right_boundary=None,
            role="INVALID",
        )
    with pytest.raises(ValueError, match="source"):
        EgoSpeed(mps=5.0, t=1.0, source="radar", valid=True)
    with pytest.raises(ValueError, match="ttc_s"):
        VehicleState(
            track_id=1,
            cls_name="car",
            lane_role=LaneRole.OPPOSITE,
            lateral_m=3.0,
            dist_m=30.0,
            dist_sigma_m=2.0,
            dist_filtered_m=30.0,
            v_rel_mps=-10.0,
            ttc_s=None,
            ttc_valid=True,
            direction=Direction.ONCOMING,
            est_conf=0.8,
            flags=(),
        )
    with pytest.raises(ValueError, match="lane_conf"):
        M2Output(
            frame_id=0,
            t=0.0,
            boundaries=[],
            regions=[],
            ego_region_id=None,
            lane_conf=float("nan"),
            ego_ref_x_bottom=640.0,
            synthetic=True,
            backend="classical",
            age_frames=0,
            latency_ms=1.0,
            ok=True,
        )


def test_frozen_dataclass_immutable() -> None:
    det = Detection(cls_id=0, cls_name="car", conf=0.5, xyxy=(0.0, 0.0, 10.0, 10.0))
    with pytest.raises(FrozenInstanceError):
        det.conf = 0.9  # type: ignore[misc]
