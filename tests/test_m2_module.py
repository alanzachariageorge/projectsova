"""Unit tests for M2 LaneUnderstanding module (Day 7)."""

from __future__ import annotations

import numpy as np

from sova.config import load_config
from sova.m2_lane.module import LaneUnderstanding, draw_m2_output
from sova.m2_lane.ufld_backend import RawLanes
from sova.types import FramePacket, M2Output


def _packet(frame_id: int = 0, t: float = 0.0, width: int = 1280, height: int = 720) -> FramePacket:
    return FramePacket(
        frame_id=frame_id,
        t=t,
        image=np.full((height, width, 3), 50, dtype=np.uint8),
        source_id="test",
    )


def _sample_raw(backend_name: str = "ufld_v2") -> RawLanes:
    left = np.stack(
        [np.linspace(540.0, 320.0, 20), np.linspace(360.0, 710.0, 20)], axis=1
    ).astype(np.float32)
    right = np.stack(
        [np.linspace(740.0, 960.0, 20), np.linspace(360.0, 710.0, 20)], axis=1
    ).astype(np.float32)
    return RawLanes(
        lanes=[left, right],
        confidences=[0.85, 0.85],
        lane_indices=[1, 2],
        latency_ms=4.0,
        backend=backend_name,
    )


class _StubBackend:
    def __init__(self, name: str, *, fail: bool = False) -> None:
        self.backend_name = name
        self.fail = fail
        self.calls = 0

    def detect(self, image_bgr: np.ndarray) -> RawLanes:
        self.calls += 1
        if self.fail:
            raise RuntimeError(f"{self.backend_name} boom")
        return _sample_raw(self.backend_name)


def test_auto_fallback_when_weights_missing() -> None:
    cfg = load_config(overrides=["m2.backend=auto", "m2.weights=models/does_not_exist.pth"])
    m2 = LaneUnderstanding(cfg)
    assert m2.fell_back_to_classical is True
    assert m2.active_backend_name == "classical"
    out = m2.process(_packet(0, 0.0))
    assert isinstance(out, M2Output)
    assert out.ok is True
    assert out.backend == "classical"
    assert out.synthetic is True


def test_auto_switches_to_classical_on_runtime_exception() -> None:
    cfg = load_config(overrides=["m2.backend=auto"])
    bad_ufld = _StubBackend("ufld_v2", fail=True)
    good_cls = _StubBackend("classical", fail=False)
    m2 = LaneUnderstanding(cfg, ufld_backend=bad_ufld, classical_backend=good_cls)

    out0 = m2.process(_packet(0, 0.0))
    assert out0.ok is True
    assert out0.backend == "classical"
    assert m2.fell_back_to_classical is True
    assert bad_ufld.calls == 1
    assert good_cls.calls == 1

    # Subsequent calls stay on classical without touching UFLD again.
    out1 = m2.process(_packet(1, 0.1))
    assert out1.ok is True
    assert out1.backend == "classical"
    assert bad_ufld.calls == 1
    assert good_cls.calls == 2


def test_explicit_ufld_exception_returns_ok_false() -> None:
    cfg = load_config(overrides=["m2.backend=ufld"])
    bad_ufld = _StubBackend("ufld_v2", fail=True)
    m2 = LaneUnderstanding(cfg, ufld_backend=bad_ufld)

    out = m2.process(_packet(0, 0.0))
    assert out.ok is False
    assert out.synthetic is True
    assert out.lane_conf == 0.0
    assert out.boundaries == []
    assert out.regions == []


def test_run_every_n_reuses_and_increments_age_frames() -> None:
    cfg = load_config(overrides=["m2.backend=classical", "m2.run_every_n=3"])
    stub = _StubBackend("classical")
    m2 = LaneUnderstanding(cfg, classical_backend=stub)

    o0 = m2.process(_packet(0, 0.0))
    o1 = m2.process(_packet(1, 0.1))
    o2 = m2.process(_packet(2, 0.2))
    o3 = m2.process(_packet(3, 0.3))

    assert stub.calls == 2
    assert o0.age_frames == 0
    assert o1.age_frames == 1
    assert o2.age_frames == 2
    assert o3.age_frames == 0
    assert o1.frame_id == 1
    assert o2.frame_id == 2
    assert o3.frame_id == 3


def test_draw_m2_output_smoke() -> None:
    cfg = load_config(overrides=["m2.backend=classical"])
    stub = _StubBackend("classical")
    m2 = LaneUnderstanding(cfg, classical_backend=stub)
    pkt = _packet(0, 0.0)
    out = m2.process(pkt)
    canvas = pkt.image.copy()
    drawn = draw_m2_output(canvas, out)
    assert drawn.shape == pkt.image.shape
    assert not np.array_equal(drawn, pkt.image)


def test_hybrid_stride_calls_ufld_every_n_frames() -> None:
    cfg = load_config(overrides=["m2.backend=hybrid", "m2.hybrid.ufld_stride=3"])
    ufld_stub = _StubBackend("ufld_v2")
    cls_stub = _StubBackend("classical")
    m2 = LaneUnderstanding(cfg, ufld_backend=ufld_stub, classical_backend=cls_stub)

    outs = [m2.process(_packet(i, i * 0.033)) for i in range(6)]
    assert all(o.ok for o in outs)
    assert ufld_stub.calls == 2  # frames 0 and 3
    # Intermediate frames hold smooth UFLD geometry instead of flickering to classical.
    assert cls_stub.calls == 0
    assert outs[0].backend == "hybrid:ufld"
    assert outs[1].backend == "hybrid:ufld_hold"
    assert outs[3].backend == "hybrid:ufld"


def test_async_ufld_mode_is_non_blocking() -> None:
    import time as _time

    class _SlowUFLD:
        backend_name = "ufld_v2"

        def detect(self, image_bgr: np.ndarray) -> RawLanes:
            _time.sleep(0.25)
            return _sample_raw("ufld_v2")

    cfg = load_config(overrides=["m2.backend=hybrid"])
    m2 = LaneUnderstanding(cfg, ufld_backend=_SlowUFLD(), classical_backend=_StubBackend("classical"))
    assert m2.enable_async_ufld() is True
    try:
        t0 = _time.perf_counter()
        out = m2.process(_packet(0, 0.0))
        dt_ms = (_time.perf_counter() - t0) * 1000.0
        assert out.ok is True
        # Display thread must NOT block on the 250 ms background UFLD worker.
        assert dt_ms < 120.0
    finally:
        m2.close()
