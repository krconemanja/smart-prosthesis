"""Tests for ml/dataset.py."""

from pathlib import Path

import pytest

from dataset import Sample, list_images


def make_images(root: Path, *relative_paths: str) -> None:
    """Create empty files at the given paths under root."""
    for relative_path in relative_paths:
        file = root / relative_path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()


def test_returns_path_label_and_object_for_each_image(tmp_path):
    make_images(tmp_path, "palmar/mug/001.jpg", "lateral/key/001.jpg")

    samples = list_images(tmp_path)

    assert samples == [
        Sample(path=tmp_path / "lateral/key/001.jpg", label=1, object_name="key"),
        Sample(path=tmp_path / "palmar/mug/001.jpg", label=0, object_name="mug"),
    ]


def test_non_image_files_are_skipped_and_uppercase_jpg_is_included(tmp_path):
    make_images(tmp_path, "palmar/mug/001.JPG", "palmar/mug/not_image.txt")

    samples = list_images(tmp_path)

    assert samples == [
        Sample(path=tmp_path / "palmar/mug/001.JPG", label=0, object_name="mug")
    ]


def test_unknown_class_folder_raises_value_error(tmp_path):
    make_images(tmp_path, "tri-digit/lipstick/001.jpg")

    with pytest.raises(ValueError, match="tri-digit"):
        list_images(tmp_path)


def test_empty_class_folder_gives_no_samples_and_does_not_crash(tmp_path):
    make_images(tmp_path, "palmar/mug/001.jpg")

    empty_folder = tmp_path / "lateral"
    empty_folder.mkdir()

    samples = list_images(tmp_path)

    assert samples == [
        Sample(path=tmp_path / "palmar/mug/001.jpg", label=0, object_name="mug")
    ]
