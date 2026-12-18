"""Tests for ml/benchmark_latency.py"""

from ml.benchmark_latency import append_row


def test_header_is_only_written_once(tmp_path):
    file = tmp_path / "latency.csv"
    row = {"warmup": 2, "runs": 5}

    append_row(file, row)
    append_row(file, row)

    lines = file.read_text().splitlines()

    assert len(lines) == 3
    assert lines[0] == "warmup,runs"
