# SOVA Hardware Guide & Wiring (Day 14)

> **Safety reminder:** This is a college research prototype for **closed-road
> demonstration only**. A red rear light can be mistaken for a brake light, and
> coloured lamps on public roads are regulated. Never wire 12 V vehicle power
> directly to any ESP32 pin.

## 1. Bill of Materials

| Part | Qty | Purpose | Approx. Cost (Rs.) | Notes |
| --- | --- | --- | --- | --- |
| ESP32 DevKit (WROOM-32, CP2102 or CH340) | 1 | M5 UART controller & watchdog | 300–500 | Requires a USB **DATA** cable (not charge-only) |
| **Option A:** Discrete LEDs (Red, Green, White, 5 mm or high-brightness) | 1 each | Rear indicator | 50–150 | White LED Vf ≈ 3.0–3.2 V → drive from 5 V via NPN transistor |
| **Option A:** NPN transistors (BC547 or 2N2222) | 3 | Low-side 5 V LED drivers | 15–30 | Check datasheet pinout (BC547 E-B-C vs 2N2222 C-B-E) |
| **Option A:** 1 kΩ resistors (1/4 W) | 3 | GPIO → transistor base | 5–10 | Limits base current (~2.5 mA from 3.3 V GPIO) |
| **Option A:** 220 Ω resistors (1/4 W) | 3 | 5 V LED current limiters | 5–10 | ~8–15 mA depending on LED forward voltage |
| **Option B:** WS2812B 8-LED strip (5 V) | 1 | Bright multi-LED indicator | 150–400 | Set `SOVA_OUTPUT_MODE 2` in firmware |
| **Option B:** 330 Ω resistor (1/4 W) | 1 | Data line series protection | 2–5 | Placed close to DIN on the strip |
| **Option B:** 1000 µF electrolytic capacitor (≥ 10 V) | 1 | 5 V rail decoupling | 10–20 | Across strip 5 V (+) and GND (−); observe polarity |
| **Option B (recommended):** 74HCT125 / 74AHCT125 level shifter | 1 | 3.3 V → 5 V data shift | 20–50 | Proper fix because 3.3 V data into 5 V WS2812B is out of spec |
| Breadboard + jumper wires | 1 set | Bench assembly | 200–300 | Use secure soldered/terminal joints in vehicle tests |
| 12 V → 5 V USB car charger + inline fuse | 1 | Vehicle power | 200–300 | Rated ≥ 2 A; never apply 12 V to ESP32 pins |

## 2. Pin Selection Rules

Chosen output GPIOs avoid:
- **Strapping pins** (`GPIO 0, 2, 12, 15`) — note onboard status LED on `GPIO2` is used only as a heartbeat blink indicator.
- **Flash/PSRAM pins** (`GPIO 6–11`) — never connect anything to these.
- **Input-only pins** (`GPIO 34–39`) — cannot drive LEDs.

| Signal | ESP32 Pin | Mode |
| --- | --- | --- |
| Red LED (`UNSAFE` / `R`) | `GPIO25` | Option A (`SOVA_OUTPUT_MODE 1`) |
| Green LED (`SAFE` / `G`) | `GPIO26` | Option A (`SOVA_OUTPUT_MODE 1`) |
| White LED (`UNCERTAIN` / `W`) | `GPIO27` | Option A (`SOVA_OUTPUT_MODE 1`) |
| WS2812B Data (`DIN`) | `GPIO18` | Option B (`SOVA_OUTPUT_MODE 2`) |
| Valid-frame blink | `GPIO2` | Onboard LED (both modes) |

## 3. Option A — Three Discrete LEDs (5 V NPN Drivers)

A white LED typically requires ~3.0–3.2 V forward voltage, so driving it
directly from a 3.3 V GPIO through a resistor leaves it very dim. Drive all
three LEDs from the ESP32 **VIN / 5 V** rail switched by NPN transistors
(BC547 or 2N2222):

```text
                    +5V (ESP32 VIN/5V pin)
                      |          |          |
                   [220Ω]     [220Ω]     [220Ω]
                      |          |          |
                    (R LED)    (G LED)    (W LED)    <-- anode (+) to resistor
                      |          |          |            cathode (-) to collector
                      C          C          C
  GPIO25 --[1kΩ]-- B Q1       B Q2       B Q3
  GPIO26 --[1kΩ]------+          |          |        Q1,Q2,Q3 = BC547 or 2N2222
  GPIO27 --[1kΩ]-----------------+          |
                      E          E          E
                      |          |          |
                     GND -------GND--------GND ------> ESP32 GND
```

*(Read the lines cleanly: GPIO25 → 1 kΩ → Q1 base; GPIO26 → 1 kΩ → Q2 base;
GPIO27 → 1 kΩ → Q3 base. All emitters tie directly to ESP32 GND.)*

## 4. Option B — WS2812B 8-LED Strip (NeoPixel)

```text
                     +5V (regulated USB / 5V rail, >= 1 A)
                       |            |
                       |          [+ ] 1000 uF capacitor (observe polarity!)
                       |          [- ]
                       |            |
                       +------> WS2812B 5V
  ESP32 GND ------------------> WS2812B GND  (common ground)

  ESP32 GPIO18 ---> [330Ω] ---> WS2812B DIN
                     ^
                     |
   NOTE: 3.3 V logic into a 5 V WS2812B is out of spec.
   It often works on short bench leads, but for reliable
   operation place a 74HCT125 / 74AHCT125 level shifter
   between GPIO18 and the 330Ω resistor (powered at 5 V).
```

Brightness is limited in firmware (`SOVA_NEOPIXEL_BRIGHTNESS 64` out of 255) to
keep USB 5 V current draw safe and avoid overheating on the bench.

## 5. Vehicle Power & Safety Notes

1. **Never connect 12 V** from a vehicle battery/accessory line to ESP32 `VIN`,
   `5V`, `3V3`, or any GPIO pin.
2. Always step 12 V down using a fused **12 V → 5 V USB car charger** (inline
   1–2 A fuse on the 12 V feed).
3. Keep a **common ground (`GND`)** between the ESP32, LED driver stage, and
   external 5 V supply.
4. Keep the **field build** compiled with `#define SOVA_SELFTEST 0` so power-up
   always displays **WHITE** (`UNCERTAIN`) and never flashes **GREEN**.
5. Before running any Python serial command (`hw-test`, `output-test`, `run`),
   **close the Arduino Serial Monitor** — only one program can open the COM port
   at a time.

## 6. Measured Bench Values

- *Not measured yet (physical ESP32 wiring and flashing pending human action).*
