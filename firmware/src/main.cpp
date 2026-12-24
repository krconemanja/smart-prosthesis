#include <Arduino.h>

constexpr uint8_t CH0_PIN = A0;
constexpr uint8_t CH1_PIN = A1;

constexpr uint32_t BAUD_RATE = 115200;
constexpr uint16_t SAMPLE_PERIOD_US = 2000;  // 2000us := 500Hz

static unsigned long next_sample_us = 0;

void setup() {
    Serial.begin(BAUD_RATE);
    next_sample_us = micros();
}

void loop() {
    if ((long)(micros() - next_sample_us) >= 0) {
        next_sample_us += SAMPLE_PERIOD_US;

        int ch0 = analogRead(CH0_PIN);
        int ch1 = analogRead(CH1_PIN);

        Serial.print(ch0);
        Serial.print(',');
        Serial.println(ch1);
    }
}