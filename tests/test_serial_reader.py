"""Tests for emg/serial_reader.py"""

import pytest

from emg.serial_reader import parse_sample


@pytest.mark.parametrize(
    "line",
    ["", "abc", "1,2,3", "150", "1024,6", ",4", "3.5,45", "-1,15", "1,1024", "1,-1"],
)
def test_bad_inputs_return_none(line):
    assert parse_sample(line) is None


@pytest.mark.parametrize(
    "line, expected",
    [
        ("1,2", (1, 2)),
        ("0,0", (0, 0)),
        ("1,50\r\n", (1, 50)),
        ("1023,10\n", (1023, 10)),
    ],
)
def test_valid_inputs(line, expected):
    assert parse_sample(line) == expected
