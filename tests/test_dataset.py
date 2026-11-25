"""Tests for ml/dataset.py."""

import pytest

from dataset import list_images


def test_returns_path_label_and_object_for_each_image(tmp_path):
    mug_folder = tmp_path / "palmar" / "mug"
    mug_folder.mkdir(parents=True)
    (mug_folder / "001.jpg").touch()

    key_folder = tmp_path / "lateral" / "key"
    key_folder.mkdir(parents=True)
    (key_folder / "001.jpg").touch()

    samples = list_images(tmp_path)

    assert samples == [
        (tmp_path / "lateral" / "key" / "001.jpg", 1, "key"),
        (tmp_path / "palmar" / "mug" / "001.jpg", 0, "mug"),
    ]


def test_non_image_files_are_skipped_and_uppercase_jpg_is_included(tmp_path):
    folder = tmp_path / "palmar" / "mug"
    folder.mkdir(parents=True)
    (folder / "001.JPG").touch()
    (folder / "not_image.txt").touch()

    samples = list_images(tmp_path)

    assert samples == [(folder / "001.JPG", 0, "mug")]


def test_unknown_class_folder_raises_value_error(tmp_path):
    folder = tmp_path / "tri-digit" / "lipstick"
    folder.mkdir(parents=True)
    (folder / "001.jpg").touch()

    with pytest.raises(ValueError, match="tri-digit"):
        list_images(tmp_path)


def test_empty_class_folder_gives_no_samples_and_does_not_crash(tmp_path):
    mug_folder = tmp_path / "palmar" / "mug"
    mug_folder.mkdir(parents=True)
    (mug_folder / "001.jpg").touch()

    empty_folder = tmp_path / "lateral"
    empty_folder.mkdir()

    samples = list_images(tmp_path)

    assert samples == [(mug_folder / "001.jpg", 0, "mug")]
