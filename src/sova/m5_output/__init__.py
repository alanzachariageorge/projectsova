"""M5 Driver Output package (protocol, transports, simulator, virtual LED, driver)."""

from sova.m5_output.esp32_sim import ESP32Sim
from sova.m5_output.module import (
    DriverOutput,
    DriverOutputStats,
    create_transport,
    output_test_command,
)
from sova.m5_output.protocol import (
    MAX_LINE_LEN,
    MAX_SEQ,
    PREFIX_ACK,
    PREFIX_SOVA,
    ProtocolError,
    StreamParser,
    compute_checksum,
    decode,
    decode_ack,
    decode_message,
    encode,
    encode_ack,
)
from sova.m5_output.transport import (
    LoopbackTransport,
    NullTransport,
    SerialTransport,
    Transport,
    detect_serial_port,
)
from sova.m5_output.virtual_led import VirtualLedDisplay

__all__ = [
    "DriverOutput",
    "DriverOutputStats",
    "ESP32Sim",
    "LoopbackTransport",
    "MAX_LINE_LEN",
    "MAX_SEQ",
    "NullTransport",
    "PREFIX_ACK",
    "PREFIX_SOVA",
    "ProtocolError",
    "SerialTransport",
    "StreamParser",
    "Transport",
    "VirtualLedDisplay",
    "compute_checksum",
    "create_transport",
    "decode",
    "decode_ack",
    "decode_message",
    "detect_serial_port",
    "encode",
    "encode_ack",
    "output_test_command",
]
