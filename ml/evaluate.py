"""Evaluate a saved grasp classifier checkpoint on the validation set."""

import argparse
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from ml.dataset import (
    DATA_ROOT,
    REPO_ROOT,
    SPLIT_SEED,
    TEST_FRACTION,
    VAL_FRACTION,
    GraspDataset,
    list_images,
    split_by_object,
)
from ml.model import BACKBONES, GRASP_CLASSES, ImageClassification, build_model


def predict(
    model: nn.Module, loader: DataLoader, device: str
) -> tuple[list[int], list[int]]:
    """Run the model on every batch and collect true and predicted labels.

    Runs in eval mode without gradient tracking. Returns
    (true_labels, predicted_labels), two lists of class indices with one
    entry per image, in loader order.
    """

    model.eval()

    true_labels = []
    predicted_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            logits = model(images)

            predictions = logits.argmax(dim=1)

            true_labels.extend(labels.tolist())
            predicted_labels.extend(predictions.cpu().tolist())

    return true_labels, predicted_labels


def load_checkpoint(
    path: Path, device: str
) -> tuple[nn.Module, ImageClassification, dict[str, Any]]:
    """Rebuild a trained model from a checkpoint saved by train.py.

    Builds the backbone named in the checkpoint, loads the saved weights
    into it and moves it to device. Returns (model, preprocess,
    checkpoint), where checkpoint is the full saved dict, including
    epoch and val_accuracy.
    """

    checkpoint = torch.load(path, map_location=device)
    model, preprocess = build_model(checkpoint["model_name"])

    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device=device)

    return model, preprocess, checkpoint


# Hand-written rather than sklearn.metrics.confusion_matrix:
# small and easy to test.
def confusion_matrix(
    true_labels: list[int], predicted_labels: list[int], num_classes: int
) -> list[list[int]]:
    """Count how often each true class was predicted as each class.

    matrix[true][predicted] is the number of images of class true that
    were predicted as class predicted: rows are true labels, columns are
    predicted labels. The diagonal holds the correct predictions.
    """

    matrix = [[0] * num_classes for _ in range(num_classes)]

    true_and_predicted = zip(true_labels, predicted_labels)

    for true, pred in true_and_predicted:
        matrix[true][pred] += 1

    return matrix


def per_class_accuracy(matrix: list[list[int]]) -> list[float | None]:
    """Return, per class, the fraction of its images that were classified correctly.

    Class accuracy is the diagonal entry in the matrix, corresponding to the class,
    divided by the sum of the whole row.
    If no true label from a class present, report the accuracy as None.
    """

    accuracies = []

    for i, row in enumerate(matrix):
        if sum(row) != 0:
            accuracy = row[i] / sum(row)
            accuracies.append(accuracy)
        else:
            accuracies.append(None)

    return accuracies


def parse_args() -> argparse.Namespace:
    """Read the evaluation settings from the command line."""

    parser = argparse.ArgumentParser(
        description="Evaluate a saved checkpoint on the validation set."
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
        help="Where the data lives. Default: %(default)s",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mobilenet_v3_small",
        help="Which backbone's checkpoint to use. Default: %(default)s",
        choices=BACKBONES,
    )

    return parser.parse_args()


def main() -> None:
    """Load the checkpoint, run the model, print the confusion matrix and accuracy."""

    args = parse_args()

    model, preprocess, checkpoint = load_checkpoint(
        REPO_ROOT / "ml" / "models" / f"best_{args.model}.pt", "cpu"
    )
    samples = list_images(args.data_root)
    _, val_split, _ = split_by_object(
        samples=samples,
        val_fraction=VAL_FRACTION,
        test_fraction=TEST_FRACTION,
        seed=SPLIT_SEED,
    )
    val_dataset = GraspDataset(samples=val_split, transform=preprocess)
    val_loader = DataLoader(dataset=val_dataset, batch_size=16, shuffle=False)

    true_labels, predicted_labels = predict(
        model=model, loader=val_loader, device="cpu"
    )

    true_and_predicted = zip(true_labels, predicted_labels)

    correct_predictions = 0
    for true, pred in true_and_predicted:
        if true == pred:
            correct_predictions += 1

    accuracy = correct_predictions / len(true_labels)

    print(
        f"Computed accuracy: {accuracy * 100:.1f}%   |   val_accuracy: {checkpoint['val_accuracy'] * 100:.1f}%   |   epoch: {checkpoint['epoch']}"
    )

    matrix = confusion_matrix(
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        num_classes=len(GRASP_CLASSES),
    )

    print(f"Confusion matrix: {matrix}")

    per_class_acc = per_class_accuracy(matrix=matrix)

    print(f"Per-class accuracies: {per_class_acc}")


if __name__ == "__main__":
    main()
