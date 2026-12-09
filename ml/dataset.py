"""Load the grasp image dataset for training.

Lists and labels the images on disk, splits them by object into
train/val/test, wraps a split as a torch Dataset, and builds the
augmentation used for training.
"""

import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2
from torchvision.utils import save_image

# ImageClassification imported through model rather than directly to simplify debugging in case of a PyTorch update
from ml.model import GRASP_CLASSES, ImageClassification, build_model

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = REPO_ROOT / "data" / "vision"

GRASP_CLASS_TO_INDEX = {name: i for i, name in enumerate(GRASP_CLASSES)}

# Pilot data: test is 0.0 so each 2-object class keeps 1 object for training.
# TODO: back to ~0.15/0.15 with the full dataset.
VAL_FRACTION = 0.4
TEST_FRACTION = 0.0
SPLIT_SEED = 0


@dataclass(frozen=True)
class Sample:
    """One labelled image: its path, class index and object name."""

    path: Path
    label: int
    object_name: str


class GraspDataset(Dataset):
    """Torch Dataset over a list of samples.

    Returns (image tensor, class index) for a sample, with the transform
    applied to the image.
    """

    def __init__(self, samples: list[Sample], transform: Callable) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        image = Image.open(self.samples[i].path).convert("RGB")
        return self.transform(image), self.samples[i].label


def list_images(root: Path) -> list[Sample]:
    """Return every image under root as a labelled sample.

    Expects the layout root/<class>/<object>/<image files>, where <class>
    is one of GRASP_CLASSES. Non-image files are skipped. Samples are
    sorted by class folder, object folder and file name.

    Raises:
        ValueError: If a class folder name is not in GRASP_CLASSES.
    """

    samples = []

    for class_folder in sorted(root.iterdir()):
        if not class_folder.is_dir():
            continue

        if class_folder.name not in GRASP_CLASS_TO_INDEX:
            raise ValueError(
                f"Unknown class folder {class_folder.name!r} in {root}. "
                f"Expected one of {GRASP_CLASSES}"
            )

        label = GRASP_CLASS_TO_INDEX[class_folder.name]

        for object_folder in sorted(class_folder.iterdir()):
            if not object_folder.is_dir():
                continue

            for file in sorted(object_folder.iterdir()):
                if file.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                samples.append(
                    Sample(path=file, label=label, object_name=object_folder.name)
                )

    return samples


def split_by_object(
    samples: list[Sample],
    val_fraction: float = VAL_FRACTION,
    test_fraction: float = TEST_FRACTION,
    seed: int = SPLIT_SEED,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Split samples into (train, val, test) by object, without data leakage.

    All images of an object end up in the same split. The split is
    stratified: the objects of each class are split separately, and an
    object is identified by its class and name together.

    The fractions are of objects per class, not of images, and are
    rounded, so a class with few objects can get no val or test objects.

    Raises:
        ValueError: if function called with val_fraction and test_fraction
        such that their sum is >= 1, or if a class has objects but ends
        up with no objects in the training split.
    """

    if val_fraction + test_fraction >= 1:
        raise ValueError(
            f"split_by_object is called with val_fraction: {val_fraction} and test_fraction: {test_fraction}, giving total fraction >= 1"
        )

    train = []
    val = []
    test = []

    rng = random.Random(seed)

    for class_name in GRASP_CLASSES:
        label = GRASP_CLASS_TO_INDEX[class_name]

        objects = set()

        for sample in samples:
            if sample.label != label:
                continue

            objects.add(sample.object_name)

        objects_list = sorted(objects)

        rng.shuffle(objects_list)

        n_objects = len(objects_list)

        n_val = round(n_objects * val_fraction)
        n_test = round(n_objects * test_fraction)

        if n_objects != 0 and n_val + n_test >= n_objects:
            raise ValueError(
                f"Class {class_name} received no training data with val_fraction = {val_fraction} and test_fraction = {test_fraction}, even though it has {n_objects} objects."
            )

        val_objects = objects_list[:n_val]
        test_objects = objects_list[n_val : n_val + n_test]

        for sample in samples:
            # Don't take same object name from different class.
            if sample.label != label:
                continue

            if sample.object_name in val_objects:
                val.append(sample)
            elif sample.object_name in test_objects:
                test.append(sample)
            else:
                train.append(sample)

    return (train, val, test)


def build_train_transform(preprocess: ImageClassification) -> Callable:
    """Return the augmentation pipeline for the train split.

    Applies random crop, flip and colour changes, then the same tensor
    conversion and normalization as preprocess.
    """

    return v2.Compose(
        [
            # lower scale minimum = more zoomed in; tune on val
            v2.RandomResizedCrop(size=preprocess.crop_size, scale=(0.6, 1.0)),
            v2.RandomHorizontalFlip(p=0.5),
            v2.ColorJitter(brightness=0.2, contrast=0.2),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=preprocess.mean, std=preprocess.std),
        ]
    )


if __name__ == "__main__":
    samples = list_images(DATA_ROOT)
    print(f"Number of images: {len(samples)}")
    for sample in samples[:3]:
        print(sample)

    (train, val, test) = split_by_object(samples, 0.4, 0.4)
    print(f"train: {len(train)}, val: {len(val)}, test: {len(test)}")

    for string, set_name in [("train: ", train), ("val: ", val), ("test: ", test)]:
        objects = sorted({sample.object_name for sample in set_name})
        print(string, objects)

    _, preprocess = build_model("mobilenet_v3_small")

    grasp_dataset = GraspDataset(samples=samples, transform=preprocess)
    print(f"Number of samples: {len(grasp_dataset)}")
    image, label = grasp_dataset[0]
    print(f"Image shape: {image.shape}")
    print(f"Image label: {label}")

    train_augmentation = build_train_transform(preprocess=preprocess)
    train_dataset = GraspDataset(samples=samples, transform=train_augmentation)

    augmented_image_1, label_1 = train_dataset[1]
    augmented_image_2, label_2 = train_dataset[2]

    print(f"Augmented first image shape: {augmented_image_1.shape}")
    print(f"Augmented first image label: {label_1}")
    print(f"Augmented second image shape: {augmented_image_2.shape}")
    print(f"Augmented second image label: {label_2}")

    mean = torch.tensor(preprocess.mean).view(3, 1, 1)
    std = torch.tensor(preprocess.std).view(3, 1, 1)
    folder = Path("/tmp/augmented_images_preview")
    folder.mkdir(exist_ok=True)

    for i in range(30):
        aug_image, _ = train_dataset[i + 100]

        viewable = (aug_image * std + mean).clamp(0, 1)

        save_image(viewable, folder / f"aug_{i}.png")
