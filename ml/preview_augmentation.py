"""Save NUMBER_IMAGES augmented photos to be able to preview them.

Applies the train augmentation to the train split, and then saves
NUMBER_IMAGES photos to a temporary folder /tmp/augmented_images_preview
as /tmp/augmented_images_preview/aug_<i>.png

Usage:
    python -m ml.preview_augmentation
"""

import random
from pathlib import Path

import torch
from torchvision.utils import save_image

from ml.dataset import (
    GraspDataset,
    build_train_transform,
    list_images,
    split_by_object,
)
from ml.model import build_model
from ml.resize_images import SMALL_DATA_ROOT

SAVE_PATH = Path("/tmp/augmented_images_preview")
NUMBER_IMAGES = 30


def main() -> None:
    """List images, make splits, apply augmentation to the train
    split and save NUMBER_IMAGES augmented photos to a temporary folder.
    """

    if not SMALL_DATA_ROOT.exists():
        raise FileNotFoundError(
            f"The data folder {SMALL_DATA_ROOT} is missing. Run 'python -m ml.resize_images' first"
        )

    samples = list_images(SMALL_DATA_ROOT)

    (train, _, _) = split_by_object(samples)

    _, preprocess = build_model("mobilenet_v3_small")

    train_augmentation = build_train_transform(preprocess=preprocess)
    train_dataset = GraspDataset(samples=train, transform=train_augmentation)

    mean = torch.tensor(preprocess.mean).view(3, 1, 1)
    std = torch.tensor(preprocess.std).view(3, 1, 1)
    SAVE_PATH.mkdir(exist_ok=True)

    number_of_images_saved = min(len(train_dataset), NUMBER_IMAGES)

    for loop_pos, index in enumerate(
        random.sample(range(len(train_dataset)), number_of_images_saved)
    ):
        aug_image, _ = train_dataset[index]
        viewable = (aug_image * std + mean).clamp(0, 1)
        save_image(viewable, SAVE_PATH / f"aug_{loop_pos:02d}.png")

    print(f"Saved images to {SAVE_PATH}")


if __name__ == "__main__":
    main()
