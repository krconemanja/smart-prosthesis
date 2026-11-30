"""Fine-tune a grasp classifier on the phone dataset. Work in progress."""

from torch.utils.data import DataLoader

from ml.dataset import (
    DATA_ROOT,
    GraspDataset,
    build_train_transform,
    list_images,
    split_by_object,
)
from ml.model import build_model


def main() -> None:
    model, preprocess = build_model("mobilenet_v3_small")

    samples = list_images(DATA_ROOT)
    # TODO: Change val and test fraction to ~0.15 once there
    # are more objects (val/test are empty now at 0.15)
    train_split, val_split, test_split = split_by_object(
        samples=samples, val_fraction=0.4, test_fraction=0.4, seed=0
    )

    train_transform = build_train_transform(preprocess=preprocess)

    train_dataset = GraspDataset(samples=train_split, transform=train_transform)
    val_dataset = GraspDataset(samples=val_split, transform=preprocess)
    test_dataset = GraspDataset(samples=test_split, transform=preprocess)

    train_loader = DataLoader(dataset=train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(dataset=test_dataset, batch_size=16, shuffle=False)

    batch_1_images, batch_1_labels = next(iter(train_loader))
    print(batch_1_images.shape)
    print(batch_1_labels.shape)
    print(f"Batches in train: {len(train_loader)}")
    print(f"Batches in val: {len(val_loader)}")
    print(f"Batches in test: {len(test_loader)}")

    print(f"Images in train: {len(train_dataset)}")
    print(f"Images in val: {len(val_dataset)}")
    print(f"Images in test: {len(test_dataset)}")


if __name__ == "__main__":
    main()
