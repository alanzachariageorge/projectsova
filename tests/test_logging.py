"""Tests for console/file logging and JSONL EventLogger."""

from __future__ import annotations

import json
from pathlib import Path

from sova.logging_utils import EventLogger, setup_logging
from sova.types import Detection


def test_setup_logging_writes_file(tmp_path: Path) -> None:
    logger = setup_logging(log_dir=tmp_path, log_name="test.log", logger_name="sova.test")
    logger.info("hello sova")
    for h in list(logger.handlers):
        h.flush()
        logger.removeHandler(h)
        h.close()

    content = (tmp_path / "test.log").read_text(encoding="utf-8")
    assert "hello sova" in content


def test_event_logger_writes_valid_jsonl(tmp_path: Path) -> None:
    out_path = tmp_path / "events.jsonl"
    det = Detection(cls_id=2, cls_name="car", conf=0.7, xyxy=(1.0, 2.0, 3.0, 4.0))
    with EventLogger(out_path) as el:
        el.write(det)
        el.write({"frame_id": 2, "det": det})
        el.flush()

    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    rec0 = json.loads(lines[0])
    rec1 = json.loads(lines[1])
    assert rec0["cls_name"] == "car"
    assert rec1["frame_id"] == 2
    assert rec1["det"]["conf"] == 0.7
