# SOVA ESP32 Firmware (`sova_esp32.ino`)

Implements `docs/INTERFACES.md` section 4 (`$SOVA,<seq>,<code>*<CS>\n` / `$ACK,<seq>,<code>*<CS>\n` at **115200 baud, 8N1**, **500 ms** timeout to `WHITE`, fixed buffer with no `String` objects).

## Compile-time Switches

Edit the `#define` lines at the top of `sova_esp32.ino` (or pass `-D` flags in `arduino-cli`):

| Macro | Value | Meaning |
| --- | --- | --- |
| `SOVA_OUTPUT_MODE` | `1` *(default)* | Three discrete LEDs via 5 V NPN drivers (`GPIO25` Red, `GPIO26` Green, `GPIO27` White) |
| `SOVA_OUTPUT_MODE` | `2` | 8-LED WS2812B / NeoPixel strip on `GPIO18` (brightness capped at `64/255`) |
| `SOVA_SELFTEST` | `0` *(default, field)* | Starts immediately in **WHITE** — never flashes **GREEN** at power-up |
| `SOVA_SELFTEST` | `1` *(bench only)* | Flashes R → G → W (250 ms each) on boot, then settles on WHITE |

> **Task watchdog note:** `esp_task_wdt_init()` changed signatures between
> Arduino-ESP32 core 2.x and 3.x, so the hardware task watchdog is skipped here;
> the non-blocking `millis()` 500 ms fail-safe timer is always active.

## Required Libraries & Board Package

1. Install **Arduino IDE 2**.
2. In **Boards Manager**, install **esp32** by **Espressif Systems**.
3. If using `SOVA_OUTPUT_MODE 2` (WS2812B), install **Adafruit NeoPixel** via **Library Manager**.
4. No extra library is required for `SOVA_OUTPUT_MODE 1` (discrete LEDs).

## How to Flash

1. Connect the ESP32 DevKit with a **USB DATA cable** (charge-only cables will not show a COM port).
2. Open `firmware/sova_esp32/sova_esp32.ino` in Arduino IDE 2.
3. Select **Board:** `ESP32 Dev Module` and the matching **Port** (CP2102 / CH340).
4. Click **Upload**.
5. Confirm **WHITE** lights up immediately at power-up (with `SOVA_SELFTEST 0`).

## Manual Serial Monitor Check (Golden Vectors)

1. Open **Tools → Serial Monitor**, set baud to **`115200`**, line ending to **`Newline (\n)`** (NOT CR+LF!).
2. Paste these exact golden vectors from `tests/golden/protocol_vectors.json`:
   - `$SOVA,12,R*5A` → expects **RED** + reply `$ACK,12,R*18` (then reverts to WHITE after 500 ms)
   - `$SOVA,0,G*7C` → expects **GREEN** + reply `$ACK,0,G*3E` (then reverts to WHITE after 500 ms)
   - `$SOVA,65535,W*6C` → expects **WHITE** + reply `$ACK,65535,W*2E`
3. Type garbage (e.g. `hello`, `$SOVA,12,R*00`, `$SOVA,12,X*40`) → expects **no ACK** and **no LED change**.
4. **CLOSE the Serial Monitor** before running any Python command (`hw-test`, `output-test`, `run`), because only one program can hold the COM port at a time.

## Automated Compile Check (`arduino-cli`)

```powershell
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/sova_esp32
```

## Hardware-in-the-Loop Test

```powershell
.venv\Scripts\python.exe -m sova hw-test --port auto
```
