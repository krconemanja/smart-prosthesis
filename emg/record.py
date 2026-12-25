"""Record two-channel EMG samples from the Arduino to a CSV file."""

import argparse
import csv
import time
from pathlib import Path

from emg.serial_reader import DEFAULT_BAUDRATE, read_samples


def parse_args() -> argparse.Namespace:
    """Read the sEMG recording settings from the command line."""

    parser = argparse.ArgumentParser(description="Save sensor readings to a .csv file.")

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/test_emg.csv"),
        help="Where to save the .csv file. Default: %(default)s",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="How long to record for. Default: %(default)s",
    )
    parser.add_argument(
        "--port",
        type=str,
        default="/dev/ttyACM0",
        help="Which port to read from. Default: %(default)s",
    )
    parser.add_argument(
        "--baudrate",
        type=int,
        default=DEFAULT_BAUDRATE,
        help="Which baudrate to use. Default: %(default)s",
    )

    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("Duration in seconds must be positive.")
    if args.baudrate <= 0:
        parser.error("Baudrate must be positive.")

    return args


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


def main() -> None:
    """Record sEMG samples from serial.

    Print how many samples were recorded.
    """

    args = parse_args()

    count = record_csv(
        port=args.port,
        output_path=args.output,
        duration_s=args.duration,
        baudrate=args.baudrate,
    )

    print(
        f"Recorded {count} samples in {args.duration} s ({count / args.duration} Hz) to {args.output}"
    )


if __name__ == "__main__":
    main()
