"""Evaluate a saved grasp classifier checkpoint on the validation set."""

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from ml.dataset import DATA_ROOT, REPO_ROOT, GraspDataset, list_images, split_by_object
from ml.model import ImageClassification, build_model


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


if __name__ == "__main__":
    model, preprocess, checkpoint = load_checkpoint(
        REPO_ROOT / "ml" / "models" / "best_mobilenet_v3_small.pt", "cpu"
    )
    samples = list_images(DATA_ROOT)
    _, val_split, _ = split_by_object(
        samples=samples, val_fraction=0.4, test_fraction=0.0, seed=0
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
