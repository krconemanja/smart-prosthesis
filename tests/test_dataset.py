"""Tests for ml/dataset.py."""

from pathlib import Path

import pytest
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights

import ml.dataset
from ml.dataset import (
    GraspDataset,
    Sample,
    build_train_transform,
    list_images,
    split_by_object,
)


def make_images(root: Path, *relative_paths: str) -> None:
    """Create empty files at the given paths under root."""
    for relative_path in relative_paths:
        file = root / relative_path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()


def make_samples(
    objects: list[tuple[int, str]], images_per_object: int = 3
) -> list[Sample]:
    """Create samples in memory: images_per_object for each (label, object_name)."""
    return [
        Sample(
            path=Path(f"{label}/{object_name}/{i:03}.jpg"),
            label=label,
            object_name=object_name,
        )
        for label, object_name in objects
        for i in range(images_per_object)
    ]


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


def test_no_object_is_in_multiple_splits():
    samples = make_samples(
        [(0, "mug"), (0, "cup"), (0, "glass"), (1, "key"), (1, "card"), (1, "badge")]
    )

    (train, val, test) = split_by_object(samples, val_fraction=0.35, test_fraction=0.35)

    train_objects = {(s.label, s.object_name) for s in train}
    val_objects = {(s.label, s.object_name) for s in val}
    test_objects = {(s.label, s.object_name) for s in test}

    assert train_objects and val_objects and test_objects
    assert train_objects.isdisjoint(val_objects)
    assert train_objects.isdisjoint(test_objects)
    assert val_objects.isdisjoint(test_objects)


@pytest.mark.parametrize("seed", [0, 42, 100])
def test_same_seed_gives_same_split(seed):
    samples = make_samples(
        [(0, "mug"), (0, "cup"), (0, "glass"), (1, "key"), (1, "card"), (1, "badge")]
    )

    split_1 = split_by_object(samples, val_fraction=0.35, test_fraction=0.35, seed=seed)
    split_2 = split_by_object(samples, val_fraction=0.35, test_fraction=0.35, seed=seed)

    assert split_1 == split_2


def test_same_object_name_in_different_classes_not_treated_as_same_object():
    samples = make_samples(
        [(0, "mug"), (0, "cup"), (0, "glass"), (1, "key"), (1, "cup"), (1, "glass")]
    )

    (train, val, test) = split_by_object(
        samples=samples, val_fraction=0.35, test_fraction=0.35
    )

    train_objects = {(s.label, s.object_name) for s in train}
    val_objects = {(s.label, s.object_name) for s in val}
    test_objects = {(s.label, s.object_name) for s in test}

    assert len(train) + len(val) + len(test) == len(samples)
    assert train_objects and val_objects and test_objects
    assert train_objects.isdisjoint(val_objects)
    assert train_objects.isdisjoint(test_objects)
    assert val_objects.isdisjoint(test_objects)


def test_class_with_no_data_in_train_raises_value_error():
    samples = make_samples(
        [(0, "mug"), (0, "cup"), (1, "key"), (1, "cup"), (1, "glass")]
    )

    with pytest.raises(ValueError, match="palmar received no training"):
        split_by_object(samples=samples, val_fraction=0.4, test_fraction=0.4)


def test_val_and_test_fraction_summing_to_1_or_more_raises_value_error():
    samples = make_samples([(0, "mug")])

    with pytest.raises(ValueError, match="val_fraction: 0.6"):
        split_by_object(samples=samples, val_fraction=0.6, test_fraction=0.4)


def test_grasp_dataset_class_returns_transformed_image_and_label(tmp_path):
    image_path = tmp_path / "001.JPG"
    Image.new("RGB", (20, 30)).save(image_path)  # PIL format (width, height)
    samples = [Sample(path=image_path, label=3, object_name="mug")]

    to_tensor = transforms.ToTensor()

    grasp_dataset = GraspDataset(samples=samples, transform=to_tensor)
    (image, label) = grasp_dataset[0]

    assert image.shape == (3, 30, 20)  # tensor format (channels, height, width)
    assert label == 3


def test_train_transform_outputs_float_tensor_of_model_input_size():
    preprocess = MobileNet_V3_Small_Weights.DEFAULT.transforms()
    augment = build_train_transform(preprocess)
    image = Image.new("RGB", (20, 30))

    aug_image = augment(image)

    assert aug_image.shape == (3, 224, 224)
    assert aug_image.dtype == torch.float32


def test_missing_small_data_root_suggests_running_resize_images(tmp_path, monkeypatch):
    small_data_root = tmp_path / "vision_small"
    monkeypatch.setattr(ml.dataset, "SMALL_DATA_ROOT", small_data_root)

    with pytest.raises(FileNotFoundError, match="resize_images"):
        list_images(small_data_root)


def test_missing_data_root_raises_file_not_found_error_with_no_resize_hint(tmp_path):
    missing_root = tmp_path / "missing"

    with pytest.raises(FileNotFoundError) as error_info:
        list_images(missing_root)

    message = str(error_info.value)
    assert str(missing_root) in message
    assert "resize_images" not in message


def test_missing_small_data_root_as_relative_path_suggests_running_resize_images(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(ml.dataset, "SMALL_DATA_ROOT", tmp_path / "vision_small")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError, match="resize_images"):
        list_images(Path("vision_small"))
