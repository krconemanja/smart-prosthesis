"""Fine-tune a pretrained backbone to classify grasp types from images.

Splits the dataset by object into train/val/test, trains only the new
classification head, and saves the checkpoint with the best validation
accuracy to ml/models/best_<model>.pt.

Usage:
    python -m ml.train --epochs 20 --model resnet18
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ml.dataset import (
    DATA_ROOT,
    REPO_ROOT,
    GraspDataset,
    build_train_transform,
    list_images,
    split_by_object,
)
from ml.model import BACKBONES, GRASP_CLASSES, build_model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    """Train the model for one pass over the loader.

    Returns the average loss per image over the epoch.
    """

    model.train()

    total_loss = 0.0
    images_count = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        logits = model(images)

        # Loss function
        loss = loss_fn(logits, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(images)
        images_count += len(images)

    return total_loss / images_count


def evaluate(model: nn.Module, loader: DataLoader, device: str) -> float:
    """Measure classification accuracy without updating the model.

    Runs in eval mode without gradient tracking. Returns the fraction of
    correctly classified images, from 0 to 1.
    """

    model.eval()

    correct_predictions = 0
    image_count = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)

            predictions = logits.argmax(dim=1)

            is_correct = predictions == labels

            correct_predictions += is_correct.sum().item()

            image_count += len(images)

    return correct_predictions / image_count


def parse_args() -> argparse.Namespace:
    """Read the training settings from the command line."""

    parser = argparse.ArgumentParser(
        description="Fine-tune a grasp classifier and save the best checkpoint."
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
        help="Where the data lives. Default: %(default)s",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="How many epochs in training. Default: %(default)s",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mobilenet_v3_small",
        help="Which backbone to use. Default: %(default)s",
        choices=BACKBONES,
    )

    return parser.parse_args()


def main() -> None:
    """Build the data and model, train, and save the best checkpoint."""

    args = parse_args()

    model, preprocess = build_model(args.model)

    samples = list_images(args.data_root)
    # Pilot data: test is 0.0 so each 2-object class keeps 1 object for training.
    # TODO: back to ~0.15/0.15 with the full dataset.
    train_split, val_split, _ = split_by_object(
        samples=samples, val_fraction=0.4, test_fraction=0.0, seed=0
    )

    train_transform = build_train_transform(preprocess=preprocess)

    train_dataset = GraspDataset(samples=train_split, transform=train_transform)
    val_dataset = GraspDataset(samples=val_split, transform=preprocess)

    train_loader = DataLoader(dataset=train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=16, shuffle=False)

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params=parameters, lr=1e-3)

    # Could also be changed to -1.0 to allow for > in the best
    # val_accuracy check
    best_val_accuracy = 0.0
    checkpoint_path = REPO_ROOT / "ml" / "models" / f"best_{args.model}.pt"

    # Epoch loop
    for i in range(args.epochs):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
        )
        val_accuracy = evaluate(model=model, loader=val_loader, device=device)

        print(
            f"Epoch {i + 1}   |   Training loss: {train_loss:.3f}   |    Val accuracy: {val_accuracy * 100:.1f}%"
        )

        # Could also be changed to > to keep earlier checkpoint if a
        # tie occurs (only if best_val_accuracy set to -1.0 initially)
        if val_accuracy >= best_val_accuracy:
            best_val_accuracy = val_accuracy

            checkpoint = {
                "model_state": model.state_dict(),
                "model_name": args.model,
                "classes": GRASP_CLASSES,
                "epoch": i + 1,
                "val_accuracy": val_accuracy,
            }
            torch.save(checkpoint, checkpoint_path)

            print(f"Saved checkpoint (epoch {i + 1}).")


if __name__ == "__main__":
    main()
