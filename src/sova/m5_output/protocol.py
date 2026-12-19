"""UART protocol encoder, strict decoder, and stateful StreamParser for M5.

Implements docs/INTERFACES.md section 4:
    PC -> ESP32:  $SOVA,<seq>,<code>*<CS>\\n
    ESP32 -> PC:  $ACK,<seq>,<code>*<CS>\\n
    seq  = decimal 0..65535 (wraps to 0)
    code = G | R | W
    CS   = two uppercase hex digits: XOR of every byte between '$' and '*' (exclusive)
    Maximum line length: 32 bytes (including '\\n').
"""

from __future__ import annotations

from typing import Final

from sova.types import CODE_TO_LED, LED_TO_CODE, Led

PREFIX_SOVA: Final[str] = "SOVA"
PREFIX_ACK: Final[str] = "ACK"
MAX_SEQ: Final[int] = 65535
MIN_SEQ: Final[int] = 0
MAX_LINE_LEN: Final[int] = 32
VALID_CODES: Final[frozenset[str]] = frozenset(CODE_TO_LED.keys())
_UPPER_HEX: Final[frozenset[str]] = frozenset("0123456789ABCDEF")
_ASCII_DIGITS: Final[frozenset[int]] = frozenset(range(ord("0"), ord("9") + 1))


class ProtocolError(ValueError):
    """Raised when encoding or decoding an invalid SOVA UART frame."""


def _normalize_code(led: Led | str) -> str:
    if isinstance(led, Led):
        return LED_TO_CODE[led]
    if isinstance(led, str) and led in VALID_CODES:
        return led
    raise ProtocolError(f"Invalid LED code: {led!r} (expected Led or one of {sorted(VALID_CODES)})")


def _validate_seq(seq: int) -> int:
    if isinstance(seq, bool) or not isinstance(seq, int):
        raise ProtocolError(f"seq must be an int, got {type(seq).__name__}")
    if seq < MIN_SEQ or seq > MAX_SEQ:
        raise ProtocolError(f"seq must be in [{MIN_SEQ}, {MAX_SEQ}], got {seq}")
    return seq


def compute_checksum(payload: bytes) -> str:
    """Return two uppercase hex digits representing the XOR checksum of payload."""
    cs = 0
    for byte in payload:
        cs ^= byte
    return f"{cs:02X}"


def encode_message(prefix: str, seq: int, led: Led | str) -> bytes:
    """Encode a protocol line with the given prefix ($SOVA or $ACK)."""
    if prefix not in (PREFIX_SOVA, PREFIX_ACK):
        raise ProtocolError(f"Unsupported message prefix: {prefix!r}")
    seq_val = _validate_seq(seq)
    code = _normalize_code(led)
    payload = f"{prefix},{seq_val},{code}".encode("ascii")
    cs = compute_checksum(payload)
    line = b"$" + payload + b"*" + cs.encode("ascii") + b"\n"
    if len(line) > MAX_LINE_LEN:
        raise ProtocolError(f"Encoded line length {len(line)} exceeds max {MAX_LINE_LEN}")
    return line


def encode(seq: int, led: Led | str) -> bytes:
    """Encode a PC-to-ESP32 command frame: $SOVA,<seq>,<code>*<CS>\\n."""
    return encode_message(PREFIX_SOVA, seq, led)


def encode_ack(seq: int, led: Led | str) -> bytes:
    """Encode an ESP32-to-PC ACK frame: $ACK,<seq>,<code>*<CS>\\n."""
    return encode_message(PREFIX_ACK, seq, led)


def decode_message(line: bytes | str) -> tuple[str, int, str]:
    """Strictly decode a single protocol line into (prefix, seq, code).

    Raises ProtocolError on any violation of INTERFACES.md section 4.
    """
    if isinstance(line, str):
        try:
            raw = line.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ProtocolError("Frame contains non-ASCII characters") from exc
    elif isinstance(line, (bytes, bytearray, memoryview)):
        raw = bytes(line)
    else:
        raise ProtocolError(f"Frame must be bytes or str, got {type(line).__name__}")

    if not raw:
        raise ProtocolError("Empty frame")
    if len(raw) > MAX_LINE_LEN:
        raise ProtocolError(f"Frame length {len(raw)} exceeds max {MAX_LINE_LEN}")
    if not raw.endswith(b"\n"):
        raise ProtocolError("Missing LF terminator")
    if raw[:1] != b"$":
        raise ProtocolError("Frame must start with '$'")

    body = raw[:-1]
    if b"\r" in body or b"\n" in body:
        raise ProtocolError("Unexpected CR/LF inside frame")
    # Ensure pure printable ASCII inside the line (0x20..0x7E)
    if any(b < 0x20 or b > 0x7E for b in body):
        raise ProtocolError("Frame contains non-printable or non-ASCII byte")

    if body.count(b"$") != 1:
        raise ProtocolError("Frame contains extra '$'")
    if body.count(b"*") != 1:
        raise ProtocolError("Frame must contain exactly one '*'")

    star_idx = body.index(b"*")
    payload = body[1:star_idx]
    cs_bytes = body[star_idx + 1 :]
    if len(cs_bytes) != 2:
        raise ProtocolError(f"Checksum must be exactly 2 uppercase hex digits, got {cs_bytes!r}")

    cs_str = cs_bytes.decode("ascii")
    if any(ch not in _UPPER_HEX for ch in cs_str):
        raise ProtocolError(f"Checksum must be uppercase hex, got {cs_str!r}")

    expected_cs = compute_checksum(payload)
    if cs_str != expected_cs:
        raise ProtocolError(f"Checksum mismatch: got {cs_str}, expected {expected_cs}")

    parts = payload.split(b",")
    if len(parts) != 3:
        raise ProtocolError(f"Expected 3 comma-separated fields, got {len(parts)}")

    prefix_b, seq_b, code_b = parts
    prefix = prefix_b.decode("ascii")
    if prefix not in (PREFIX_SOVA, PREFIX_ACK):
        raise ProtocolError(f"Unknown prefix: {prefix!r}")

    if not seq_b or any(b not in _ASCII_DIGITS for b in seq_b):
        raise ProtocolError(f"Invalid sequence field: {seq_b!r}")
    if len(seq_b) > 1 and seq_b[0] == ord("0"):
        raise ProtocolError(f"Leading zero in sequence number: {seq_b!r}")
    seq = int(seq_b.decode("ascii"))
    if seq < MIN_SEQ or seq > MAX_SEQ:
        raise ProtocolError(f"Sequence number out of range [0, {MAX_SEQ}]: {seq}")

    code = code_b.decode("ascii")
    if code not in VALID_CODES:
        raise ProtocolError(f"Unknown LED code: {code!r}")

    return prefix, seq, code


def decode(line: bytes | str, *, expected_prefix: str = PREFIX_SOVA) -> tuple[int, str]:
    """Strictly decode a protocol line for expected_prefix and return (seq, code)."""
    prefix, seq, code = decode_message(line)
    if prefix != expected_prefix:
        raise ProtocolError(f"Expected prefix {expected_prefix!r}, got {prefix!r}")
    return seq, code


def decode_ack(line: bytes | str) -> tuple[int, str]:
    """Strictly decode an ESP32 ACK line and return (seq, code)."""
    return decode(line, expected_prefix=PREFIX_ACK)


class StreamParser:
    """Stateful byte-stream parser that yields only valid protocol frames.

    Handles partial chunks, merged lines, binary garbage, embedded '$',
    and lines exceeding MAX_LINE_LEN without raising exceptions.
    Resynchronises on the next '$'.
    """

    def __init__(
        self,
        *,
        expected_prefix: str = PREFIX_SOVA,
        max_line_len: int = MAX_LINE_LEN,
    ) -> None:
        if expected_prefix not in (PREFIX_SOVA, PREFIX_ACK):
            raise ValueError(f"Unsupported expected_prefix: {expected_prefix!r}")
        if max_line_len < 1:
            raise ValueError(f"max_line_len must be >= 1, got {max_line_len}")
        self.expected_prefix = expected_prefix
        self.max_line_len = max_line_len
        self._buf = bytearray()
        self._in_frame = False
        self.valid_count = 0
        self.invalid_count = 0
        self.resync_count = 0
        self.overflow_count = 0

    def reset(self) -> None:
        """Clear partial buffer state while preserving counters."""
        self._buf.clear()
        self._in_frame = False

    def feed(self, chunk: bytes | bytearray | memoryview) -> list[tuple[int, str]]:
        """Feed an arbitrary chunk of bytes and return all valid (seq, code) frames."""
        results: list[tuple[int, str]] = []
        for byte in bytes(chunk):
            if byte == ord("$"):
                if self._in_frame and self._buf:
                    self.resync_count += 1
                    self.invalid_count += 1
                self._buf.clear()
                self._buf.append(byte)
                self._in_frame = True
                continue

            if not self._in_frame:
                # Ignore garbage bytes outside a frame.
                continue

            self._buf.append(byte)
            if len(self._buf) > self.max_line_len:
                self.overflow_count += 1
                self.invalid_count += 1
                self._buf.clear()
                self._in_frame = False
                continue

            if byte == ord("\n"):
                candidate = bytes(self._buf)
                self._buf.clear()
                self._in_frame = False
                try:
                    frame = decode(candidate, expected_prefix=self.expected_prefix)
                except ProtocolError:
                    self.invalid_count += 1
                else:
                    self.valid_count += 1
                    results.append(frame)

        return results
