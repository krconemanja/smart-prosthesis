"""Tests for ml/train.py."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.train import evaluate, train_one_epoch


def make_loader(inputs: torch.Tensor, labels: torch.Tensor) -> DataLoader:
    """Wrap tensors in a loader with batches of 4, 4 and 2 for 10 items."""

    dataset = TensorDataset(inputs, labels)
    return DataLoader(dataset=dataset, batch_size=4, shuffle=False)


def test_evaluate_returns_fraction_correct_over_all_batches():
    inputs = [
        [5, 0, 0, 0],  # label 0, predicted 0 ✓
        [0, 0, 0, 5],  # label 1, predicted 3 ×
        [0, 0, 5, 0],  # label 2, predicted 2 ✓
        [5, 0, 0, 0],  # label 3, predicted 0 ×
        [5, 0, 0, 0],  # label 0, predicted 0 ✓
        [0, 5, 0, 0],  # label 1, predicted 1 ✓
        [5, 0, 0, 0],  # label 2, predicted 0 ×
        [0, 0, 0, 5],  # label 3, predicted 3 ✓
        [5, 0, 0, 0],  # label 0, predicted 0 ✓
        [0, 5, 0, 0],  # label 1, predicted 1 ✓
    ]
    labels = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
    inputs = torch.tensor(data=inputs, dtype=torch.float32)
    labels = torch.tensor(labels)
    dataset = TensorDataset(inputs, labels)
    loader = DataLoader(dataset=dataset, batch_size=4, shuffle=False)
    accuracy = evaluate(model=nn.Identity(), loader=loader, device="cpu")

    assert accuracy == pytest.approx(expected=0.7)


def test_train_one_epoch_returns_average_loss_per_image():
    torch.manual_seed(0)
    inputs = torch.randn(10, 4)
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 0, 1])
    loader = make_loader(inputs, labels)

    model = nn.Linear(4, 4)
    loss_fn = nn.CrossEntropyLoss()
    # lr=0 keeps the weights fixed, so every batch sees the same model
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    # CrossEntropyLoss over all items at once is the mean loss per image
    with torch.no_grad():
        expected = loss_fn(model(inputs), labels).item()

    loss = train_one_epoch(model, loader, loss_fn, optimizer, device="cpu")

    assert loss == pytest.approx(expected)


def test_train_one_epoch_reduces_loss_over_epochs():
    torch.manual_seed(0)
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 0, 1])
    # Easy to learn: the input already points at the label, plus some noise
    inputs = nn.functional.one_hot(labels, num_classes=4).float() * 3
    inputs += 0.5 * torch.randn(10, 4)
    loader = make_loader(inputs, labels)

    model = nn.Linear(4, 4)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    losses = [
        train_one_epoch(model, loader, loss_fn, optimizer, device="cpu")
        for _ in range(20)
    ]

    assert losses[-1] < losses[0] / 2
