"""Tests for emg/serial_reader.py"""

import time

import pytest
import serial

from emg.serial_reader import parse_sample, read_samples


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


class FakeSerial:
    def __init__(self, lines: list[bytes]):
        self._lines = iter(lines)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def reset_input_buffer(self):
        pass

    def readline(self) -> bytes:
        return next(self._lines, b"")


def test_read_samples_skips_bad_lines_and_yields_valid(monkeypatch):
    lines = [b"\xff\xfc\n", b"bad\n", b"300,310\r\n", b"305,315\r\n"]

    def open_fake_serial(*args, **kwargs):
        return FakeSerial(lines=lines)

    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr(serial, "Serial", open_fake_serial)

    gen = read_samples("fake-port")

    assert next(gen) == (300, 310)
    assert next(gen) == (305, 315)


def test_read_samples_raises_timeout_error_on_empty_line(monkeypatch):
    def open_fake_serial(*args, **kwargs):
        return FakeSerial(lines=[])

    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr(serial, "Serial", open_fake_serial)

    with pytest.raises(TimeoutError):
        next(read_samples("fake-port"))
