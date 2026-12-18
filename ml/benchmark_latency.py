"""Measure the inference time of one exported ONNX model.

Takes a random input of the model's shape, runs untimed warm-up runs, then timed session.run() calls.

Numbers from laptop runs are only useful for comparing different backbones.
The numbers from Pi runs are the ones that show actual performance.

With the --output option, it appends measured data as one row to a CSV file.

Prints:
    min, median, p95, p99, max inference times.

Usage:
    python -m ml.benchmark_latency --model resnet18 --warmup 15 --runs 2000 --threads 4 --output latency.csv
"""

import argparse
import csv
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ml.dataset import REPO_ROOT
from ml.model import BACKBONES


def parse_args() -> argparse.Namespace:
    """Read the latency benchmark settings from the command line."""

    parser = argparse.ArgumentParser(description="Measure latency of model inference.")

    parser.add_argument(
        "--model",
        type=str,
        default="mobilenet_v3_small",
        help="Which backbone's latency to measure. Default: %(default)s",
        choices=BACKBONES,
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="How many warm-up runs to have. Default: %(default)s",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1000,
        help="How many runs to benchmark. Default: %(default)s",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=3,
        help="How many threads to use. Default: %(default)s, which leaves "
        "one of the Pi's 4 cores free. 0 lets ONNX Runtime decide.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="CSV file to append one row of results to. Leave it out to only print the results.",
    )

    args = parser.parse_args()

    if args.warmup < 0:
        parser.error("Amount of warm-up runs should be non-negative.")
    if args.runs <= 0:
        parser.error("Amount of timed runs should be positive.")
    if args.threads < 0:
        parser.error("Amount of threads should be 0 or more.")
    if args.output and not args.output.parent.exists():
        parser.error("The output folder doesn't exist.")

    return args


def append_row(path: Path, row: dict, write_header: bool) -> None:
    """Appends a row to a CSV file.

    If write_header true, also writes the header.
    """

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    """Runs warm-up, then the timed runs. Prints the settings and inference times."""

    args = parse_args()

    rng = np.random.default_rng()

    onnx_path = REPO_ROOT / "ml" / "models" / f"{args.model}.onnx"
    if not onnx_path.exists():
        sys.exit(
            f"The ONNX file {onnx_path} doesn't exist. "
            f"Run 'python -m ml.export_onnx --model {args.model}' first."
        )

    print(f"Model: {args.model}")
    print(f"Warm-up runs: {args.warmup}")
    print(f"Timed runs: {args.runs}")
    print(f"Threads: {args.threads}\n")

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(path_or_bytes=onnx_path, sess_options=options)

    shape = tuple(session.get_inputs()[0].shape)
    dummy_input = rng.standard_normal(size=shape, dtype=np.float32)
    input_name = session.get_inputs()[0].name

    # Warm-up
    for _ in range(args.warmup):
        session.run(output_names=None, input_feed={input_name: dummy_input})

    run_times = []

    for _ in range(args.runs):
        start_time = time.perf_counter()
        session.run(output_names=None, input_feed={input_name: dummy_input})
        run_time = time.perf_counter() - start_time
        run_times.append(run_time)

    run_times_ms = np.asarray(run_times) * 1000

    min_ms = run_times_ms.min()
    median_ms = np.median(run_times_ms)
    p95_ms = np.percentile(run_times_ms, 95)
    p99_ms = np.percentile(run_times_ms, 99)
    max_ms = run_times_ms.max()

    print(f"Minimum inference time: {min_ms:.02f}ms")
    print(f"Median inference time: {median_ms:.02f}ms")
    print(f"95th percentile inference time: {p95_ms:.02f}ms")
    print(f"99th percentile inference time: {p99_ms:.02f}ms")
    print(f"Maximum inference time: {max_ms:.02f}ms")

    if args.output is not None:
        row = {
            "date": datetime.now().isoformat(timespec="seconds"),
            "host": platform.node(),
            "model": args.model,
            "threads": args.threads,
            "warmup": args.warmup,
            "runs": args.runs,
            "min_ms": round(float(min_ms), 3),
            "median_ms": round(float(median_ms), 3),
            "p95_ms": round(float(p95_ms), 3),
            "p99_ms": round(float(p99_ms), 3),
            "max_ms": round(float(max_ms), 3),
        }

        write_header = not args.output.exists()
        append_row(path=args.output, row=row, write_header=write_header)

        print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
