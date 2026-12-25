"""Plot a recorded two-channel EMG CSV file."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from emg.serial_reader import ADC_MAX, ADC_MIN


def parse_args() -> argparse.Namespace:
    """Read the plotting settings from the command line."""

    parser = argparse.ArgumentParser(description="Plot sensor readings.")

    parser.add_argument(
        "csv_path",
        type=Path,
        help="Where the .csv file to read from is.",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Where to save the plot. Default: %(default)s",
    )

    args = parser.parse_args()

    return args


def main() -> None:
    """Load the CSV and display or save stacked plots of both EMG channels."""

    args = parse_args()

    df = pd.read_csv(args.csv_path)
    t = df["timestamp_s"]
    ch0 = df["ch0"]
    ch1 = df["ch1"]

    fig, (ax0, ax1) = plt.subplots(2, 1, sharex=True)

    ax0.plot(t, ch0)
    ax0.set_title("Channel 0")
    ax0.set_ylabel("ADC (0-1023)")
    ax0.set_ylim(ADC_MIN, ADC_MAX)
    ax0.grid(True)

    ax1.plot(t, ch1)
    ax1.set_title("Channel 1")
    ax1.set_ylabel("ADC (0-1023)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylim(ADC_MIN, ADC_MAX)
    ax1.grid(True)

    fig.tight_layout()

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
