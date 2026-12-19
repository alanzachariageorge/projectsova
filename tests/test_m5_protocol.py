"""Tests for M5 UART protocol encoding, strict decoding, golden vectors, and StreamParser."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sova.m5_output.protocol import (
    MAX_LINE_LEN,
    PREFIX_ACK,
    PREFIX_SOVA,
    ProtocolError,
    StreamParser,
    compute_checksum,
    decode,
    decode_ack,
    encode,
    encode_ack,
)
from sova.types import Led

VECTORS_PATH = Path(__file__).parent / "golden" / "protocol_vectors.json"


def _load_vectors() -> dict:
    return json.loads(VECTORS_PATH.read_text(encoding="utf-8"))


def test_golden_vectors_file_has_required_coverage() -> None:
    data = _load_vectors()
    assert len(data["valid"]) == 4
    assert len(data["invalid"]) >= 20


def test_golden_valid_vectors_roundtrip_and_checksum() -> None:
    data = _load_vectors()
    for vec in data["valid"]:
        line = vec["line"]
        raw = line.encode("ascii")
        assert len(raw) <= MAX_LINE_LEN

        # Independently compute XOR between '$' and '*' (exclusive).
        payload = raw[1 : raw.index(b"*")]
        expected_cs = 0
        for b in payload:
            expected_cs ^= b
        assert compute_checksum(payload) == f"{expected_cs:02X}"
        assert raw[raw.index(b"*") + 1 : -1].decode("ascii") == f"{expected_cs:02X}"

        if vec["prefix"] == PREFIX_ACK:
            assert encode_ack(vec["seq"], vec["code"]) == raw
            seq, code = decode_ack(raw)
        else:
            assert encode(vec["seq"], vec["code"]) == raw
            seq, code = decode(raw)

        assert (seq, code) == (vec["seq"], vec["code"])


def test_invalid_vectors_rejected_by_decode_and_parser() -> None:
    data = _load_vectors()
    for vec in data["invalid"]:
        raw = bytes.fromhex(vec["hex"]) if "hex" in vec else vec["line"].encode("utf-8")
        prefix = vec.get("expected_prefix", PREFIX_SOVA)

        with pytest.raises(ProtocolError):
            decode(raw, expected_prefix=prefix)

        parser = StreamParser(expected_prefix=prefix)
        assert parser.feed(raw) == [], f"Parser unexpectedly accepted {vec['name']}"


def test_semantic_invalid_vectors_have_valid_checksums() -> None:
    """Ensure semantic-rejection vectors actually fail the semantic check, not checksum."""
    data = _load_vectors()
    targets = {
        "unknown_code_X": "Unknown LED code",
        "lowercase_code_g": "Unknown LED code",
        "multi_char_code_GR": "Unknown LED code",
        "seq_65536_overflow": "Sequence number out of range",
        "negative_seq": "Invalid sequence field",
        "plus_sign_seq": "Invalid sequence field",
        "leading_zero_seq": "Leading zero",
        "non_numeric_seq": "Invalid sequence field",
        "extra_comma_field": "Expected 3 comma-separated fields",
        "missing_comma_field": "Expected 3 comma-separated fields",
        "wrong_prefix_ack_as_sova": "Expected prefix",
        "whitespace_in_code": "Unknown LED code",
    }
    by_name = {v["name"]: v for v in data["invalid"]}
    for name, expected_msg in targets.items():
        vec = by_name[name]
        with pytest.raises(ProtocolError, match=expected_msg):
            decode(vec["line"], expected_prefix=vec.get("expected_prefix", PREFIX_SOVA))


@pytest.mark.parametrize("bad_seq", [-1, 65536, True, False, "12"])
def test_encode_rejects_bad_seq(bad_seq: object) -> None:
    with pytest.raises(ProtocolError):
        encode(bad_seq, Led.WHITE)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_code", ["X", "GREEN", "g", "", "RR"])
def test_encode_rejects_bad_code(bad_code: str) -> None:
    with pytest.raises(ProtocolError):
        encode(0, bad_code)


def test_stream_parser_handles_chunks_merged_garbage_resync_and_overflow() -> None:
    parser = StreamParser(expected_prefix=PREFIX_SOVA, max_line_len=MAX_LINE_LEN)
    f1 = encode(12, Led.RED)
    f2 = encode(0, Led.GREEN)
    f3 = encode(65535, Led.WHITE)

    # Feed garbage + partial f1
    assert parser.feed(b"\x00\xffNOISE" + f1[:5]) == []
    # Finish f1, merge with full f2 immediately
    assert parser.feed(f1[5:] + f2) == [(12, "R"), (0, "G")]

    # Embedded '$' mid-frame resynchronises to the new frame
    assert parser.feed(b"$SOVA,99" + f3) == [(65535, "W")]
    assert parser.resync_count == 1

    # Over-long frame (> 32 bytes) is dropped cleanly, followed by valid frame
    overlong = b"$" + (b"A" * 40) + b"\n"
    assert parser.feed(overlong + f1) == [(12, "R")]
    assert parser.overflow_count == 1
    assert parser.valid_count == 4
