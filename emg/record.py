"""Record two-channel EMG samples from the Arduino to a CSV file."""

import csv
import time
from pathlib import Path

from emg.serial_reader import DEFAULT_BAUDRATE, read_samples


def record_csv(
    port: str, output_path: Path, duration_s: float, baudrate: int = DEFAULT_BAUDRATE
) -> int:
    """Record EMG samples from serial to a CSV file for duration_s seconds.

    Writes columns timestamp_s, ch0, ch1 starting at t=0 on the first valid
    sample, and returns the number of samples written.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp_s", "ch0", "ch1"])
        writer.writeheader()

        count = 0
        start_time: float | None = None

        for ch0, ch1 in read_samples(port=port, baudrate=baudrate):
            if start_time is None:
                start_time = time.monotonic()

            elapsed = time.monotonic() - start_time

            if elapsed >= duration_s:
                break

            writer.writerow({"timestamp_s": f"{elapsed:.6f}", "ch0": ch0, "ch1": ch1})
            count += 1

        return count
