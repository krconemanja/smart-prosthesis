#include <Arduino.h>

void setup(void) {
    Serial.begin(115200);
}

void loop(void) {
    int val = analogRead(A0);
    Serial.println(val);
    delay(10);
}