"""Read and parse two-channel EMG samples streamed from the Arduino Uno."""

# Arduino Uno's ADC is 10-bit, so valid values are in the range 0-1023
ADC_MIN = 0
ADC_MAX = 1023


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
