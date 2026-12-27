/*
 * SOVA ESP32 Rear-LED Firmware (Day 14)
 *
 * Implements docs/INTERFACES.md section 4 EXACTLY:
 *   PC -> ESP32:  $SOVA,<seq>,<code>*<CS>\n
 *   ESP32 -> PC:  $ACK,<seq>,<code>*<CS>\n   (valid frames only)
 *   - 115200 baud, 8N1, ASCII lines
 *   - seq  = decimal 0..65535 (no leading zero except single '0')
 *   - code = G | R | W
 *   - CS   = two uppercase hex digits: XOR of bytes between '$' and '*'
 *   - Maximum line length: 32 bytes (including '\n')
 *   - Resynchronises on next '$'
 *   - WHITE at power-up (field build SOVA_SELFTEST=0 never flashes GREEN)
 *   - Invalid frames are ignored and do NOT refresh the timeout timer
 *   - Reverts to WHITE after SOVA_TIMEOUT_MS (500 ms) without a valid frame
 *
 * No String objects used (fixed static buffer only).
 * Task watchdog is intentionally skipped because Arduino-ESP32 core 2.x vs 3.x
 * changed esp_task_wdt_init(); the 500 ms millis() fail-safe timer is always active.
 */

#include <Arduino.h>

// ---------------------------------------------------------------------------
// Compile-time configuration
// ---------------------------------------------------------------------------

// 1 = Discrete LEDs via NPN transistors (GPIO25 red, GPIO26 green, GPIO27 white)
// 2 = WS2812B / NeoPixel 8-LED strip on GPIO18 (requires Adafruit NeoPixel library)
#ifndef SOVA_OUTPUT_MODE
#define SOVA_OUTPUT_MODE 1
#endif

// 0 = Field build: WHITE immediately at boot (NEVER flashes GREEN)
// 1 = Bench self-test: briefly flashes R, G, W at boot, then settles on WHITE
#ifndef SOVA_SELFTEST
#define SOVA_SELFTEST 0
#endif

// Serial and protocol constants (matching docs/INTERFACES.md section 4)
#define SOVA_BAUD        115200UL
#define SOVA_TIMEOUT_MS  500UL
#define SOVA_MAX_LINE    32U

// Pin assignments (avoid strapping pins 0/12/15, flash pins 6-11, input-only 34-39)
#define PIN_LED_RED      25
#define PIN_LED_GREEN    26
#define PIN_LED_WHITE    27
#define PIN_STATUS_LED   2   // Onboard LED: blinks briefly on each valid frame

#if SOVA_OUTPUT_MODE == 2
#include <Adafruit_NeoPixel.h>
#define PIN_NEOPIXEL              18
#define SOVA_NEOPIXEL_COUNT       8
#define SOVA_NEOPIXEL_BRIGHTNESS  64
static Adafruit_NeoPixel g_strip(
    SOVA_NEOPIXEL_COUNT,
    PIN_NEOPIXEL,
    NEO_GRB + NEO_KHZ800
);
#endif

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

static char     g_lineBuf[SOVA_MAX_LINE];
static uint8_t  g_lineLen      = 0;
static bool     g_inFrame      = false;

static char     g_currentCode  = 'W';
static uint32_t g_lastValidMs  = 0;
static bool     g_hasValid     = false;

static bool     g_blinkActive  = false;
static uint32_t g_blinkEndMs   = 0;

// ---------------------------------------------------------------------------
// Output drivers
// ---------------------------------------------------------------------------

static void applyLedCode(char code) {
    if (code != 'G' && code != 'R' && code != 'W') {
        code = 'W';
    }
    g_currentCode = code;

#if SOVA_OUTPUT_MODE == 1
    digitalWrite(PIN_LED_RED,   (code == 'R') ? HIGH : LOW);
    digitalWrite(PIN_LED_GREEN, (code == 'G') ? HIGH : LOW);
    digitalWrite(PIN_LED_WHITE, (code == 'W') ? HIGH : LOW);
#elif SOVA_OUTPUT_MODE == 2
    uint32_t color;
    if (code == 'G') {
        color = g_strip.Color(0, 255, 0);
    } else if (code == 'R') {
        color = g_strip.Color(255, 0, 0);
    } else {
        color = g_strip.Color(255, 255, 255);
    }
    for (uint16_t i = 0; i < SOVA_NEOPIXEL_COUNT; i++) {
        g_strip.setPixelColor(i, color);
    }
    g_strip.show();
#else
#error "SOVA_OUTPUT_MODE must be 1 (discrete LEDs) or 2 (NeoPixel)"
#endif
}

static void triggerStatusBlink(uint32_t nowMs) {
    digitalWrite(PIN_STATUS_LED, HIGH);
    g_blinkActive = true;
    g_blinkEndMs = nowMs + 30UL;
}

static void updateStatusBlink(uint32_t nowMs) {
    if (g_blinkActive && (int32_t)(nowMs - g_blinkEndMs) >= 0) {
        digitalWrite(PIN_STATUS_LED, LOW);
        g_blinkActive = false;
    }
}

// ---------------------------------------------------------------------------
// Protocol helpers (strict, zero heap allocation)
// ---------------------------------------------------------------------------

static uint8_t xorChecksum(const char *data, uint8_t len) {
    uint8_t cs = 0;
    for (uint8_t i = 0; i < len; i++) {
        cs ^= (uint8_t)data[i];
    }
    return cs;
}

static int hexValUpper(char c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1; // rejects lowercase hex intentionally
}

static void sendAck(uint16_t seq, char code) {
    char payload[24];
    int pLen = snprintf(payload, sizeof(payload), "ACK,%u,%c", (unsigned)seq, code);
    if (pLen <= 0 || pLen >= (int)sizeof(payload)) {
        return;
    }
    uint8_t cs = xorChecksum(payload, (uint8_t)pLen);
    char frame[SOVA_MAX_LINE + 1];
    int fLen = snprintf(frame, sizeof(frame), "$%s*%02X\n", payload, (unsigned)cs);
    if (fLen > 0 && fLen <= (int)SOVA_MAX_LINE) {
        Serial.write((const uint8_t *)frame, (size_t)fLen);
    }
}

static bool parseAndValidateFrame(const char *line, uint8_t len, uint16_t *outSeq, char *outCode) {
    // Must start with '$', end with '\n', and fit within SOVA_MAX_LINE.
    if (len < 12 || len > SOVA_MAX_LINE) return false;
    if (line[0] != '$' || line[len - 1] != '\n') return false;

    uint8_t bodyLen = (uint8_t)(len - 1); // exclude trailing '\n'
    int starIdx = -1;
    for (uint8_t i = 1; i < bodyLen; i++) {
        uint8_t b = (uint8_t)line[i];
        // Printable pure ASCII only (0x20..0x7E)
        if (b < 0x20 || b > 0x7E) return false;
        // Reject embedded '$'
        if (b == '$') return false;
        if (b == '*') {
            if (starIdx >= 0) return false; // multiple '*'
            starIdx = (int)i;
        }
    }
    if (starIdx < 0) return false;
    if ((int)bodyLen - starIdx - 1 != 2) return false; // exactly 2 hex digits

    int hi = hexValUpper(line[starIdx + 1]);
    int lo = hexValUpper(line[starIdx + 2]);
    if (hi < 0 || lo < 0) return false;
    uint8_t givenCs = (uint8_t)((hi << 4) | lo);

    uint8_t payloadLen = (uint8_t)(starIdx - 1);
    const char *payload = &line[1];
    if (xorChecksum(payload, payloadLen) != givenCs) return false;

    // Must match "SOVA,<seq>,<code>" with exactly 2 commas.
    int c1 = -1;
    int c2 = -1;
    for (uint8_t i = 0; i < payloadLen; i++) {
        if (payload[i] == ',') {
            if (c1 < 0) c1 = (int)i;
            else if (c2 < 0) c2 = (int)i;
            else return false; // more than 2 commas
        }
    }
    if (c1 != 4 || c2 <= c1 + 1 || c2 != (int)payloadLen - 2) return false;
    if (payload[0] != 'S' || payload[1] != 'O' || payload[2] != 'V' || payload[3] != 'A') {
        return false;
    }

    // Parse decimal seq in 0..65535 (no leading zero except single '0').
    uint8_t seqStart = (uint8_t)(c1 + 1);
    uint8_t seqLen   = (uint8_t)(c2 - seqStart);
    if (seqLen == 0 || seqLen > 5) return false;
    if (seqLen > 1 && payload[seqStart] == '0') return false;

    uint32_t seqVal = 0;
    for (uint8_t i = 0; i < seqLen; i++) {
        char ch = payload[seqStart + i];
        if (ch < '0' || ch > '9') return false;
        seqVal = seqVal * 10UL + (uint32_t)(ch - '0');
    }
    if (seqVal > 65535UL) return false;

    // Validate code: G | R | W.
    char code = payload[c2 + 1];
    if (code != 'G' && code != 'R' && code != 'W') return false;

    *outSeq = (uint16_t)seqVal;
    *outCode = code;
    return true;
}

static void pollSerial(uint32_t nowMs) {
    while (Serial.available() > 0) {
        int raw = Serial.read();
        if (raw < 0) break;
        char b = (char)(raw & 0xFF);

        // Resynchronise on '$' anywhere in the stream.
        if (b == '$') {
            g_lineBuf[0] = '$';
            g_lineLen = 1;
            g_inFrame = true;
            continue;
        }

        if (!g_inFrame) {
            continue; // ignore garbage outside a frame
        }

        if (g_lineLen >= SOVA_MAX_LINE) {
            // Line overflow: discard until next '$'.
            g_lineLen = 0;
            g_inFrame = false;
            continue;
        }

        g_lineBuf[g_lineLen++] = b;

        if (b == '\n') {
            uint16_t seq = 0;
            char code = 'W';
            if (parseAndValidateFrame(g_lineBuf, g_lineLen, &seq, &code)) {
                applyLedCode(code);
                g_lastValidMs = nowMs;
                g_hasValid = true;
                sendAck(seq, code);
                triggerStatusBlink(nowMs);
            }
            // Invalid frames are ignored and do NOT refresh g_lastValidMs.
            g_lineLen = 0;
            g_inFrame = false;
        }
    }
}

// ---------------------------------------------------------------------------
// Arduino entry points
// ---------------------------------------------------------------------------

void setup() {
    pinMode(PIN_STATUS_LED, OUTPUT);
    digitalWrite(PIN_STATUS_LED, LOW);

#if SOVA_OUTPUT_MODE == 1
    pinMode(PIN_LED_RED, OUTPUT);
    pinMode(PIN_LED_GREEN, OUTPUT);
    pinMode(PIN_LED_WHITE, OUTPUT);
#elif SOVA_OUTPUT_MODE == 2
    g_strip.begin();
    g_strip.setBrightness(SOVA_NEOPIXEL_BRIGHTNESS);
#endif

    // Safe startup state: always WHITE before anything else.
    applyLedCode('W');

#if SOVA_SELFTEST == 1
    // Bench self-test ONLY (must stay 0 in field builds).
    applyLedCode('R'); delay(250);
    applyLedCode('G'); delay(250);
    applyLedCode('W'); delay(250);
#endif

    Serial.begin(SOVA_BAUD);
    g_lastValidMs = millis();
    g_hasValid = false;
}

void loop() {
    uint32_t nowMs = millis();
    pollSerial(nowMs);
    updateStatusBlink(nowMs);

    // Unsigned subtraction handles 32-bit millis() wraparound safely.
    if (g_currentCode != 'W') {
        if (!g_hasValid || (uint32_t)(nowMs - g_lastValidMs) >= SOVA_TIMEOUT_MS) {
            applyLedCode('W');
            g_hasValid = false;
        }
    }
}
