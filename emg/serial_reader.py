"""Read and parse two-channel EMG samples streamed from the Arduino Uno."""

import time
from collections.abc import Iterator

import serial

# Arduino Uno's ADC is 10-bit, so valid values are in the range 0-1023
ADC_MIN = 0
ADC_MAX = 1023

DEFAULT_BAUDRATE = 115200


def parse_sample(line: str) -> tuple[int, int] | None:
    """Parse one 'ch0,ch1' serial line into a pair of 10-bit ADC ints.

    Returns None if the line is malformed or either value is outside
    [ADC_MIN, ADC_MAX].
    """

    line = line.strip()

    parts = line.split(",")
    if len(parts) != 2:
        return None

    try:
        str0, str1 = parts[0], parts[1]
        ch0, ch1 = int(str0), int(str1)
    except ValueError:
        return None

    if not (ADC_MIN <= ch0 <= ADC_MAX and ADC_MIN <= ch1 <= ADC_MAX):
        return None

    return ch0, ch1


def read_samples(
    port: str,
    baudrate: int = DEFAULT_BAUDRATE,
    timeout: float = 1.0,
) -> Iterator[tuple[int, int]]:
    """Stream valid (ch0, ch1) ADC samples from the Arduino over serial.

    Malformed or out-of-range lines (such as reset noise on connect) are
    skipped.
    """

    with serial.Serial(port=port, baudrate=baudrate, timeout=timeout) as ser:
        # Arduino reboot takes ~1.5s so we first wait before reading
        # We also clear any existing data in the buffer to start clean
        time.sleep(2.0)
        ser.reset_input_buffer()

        while True:
            raw = ser.readline()

            if not raw:
                raise TimeoutError(f"No data received from {port} within {timeout}s")

            line = raw.decode(encoding="ascii", errors="ignore")
            val = parse_sample(line=line)

            if val is not None:
                yield val
