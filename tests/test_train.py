"""Tests for ml/train.py."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.train import evaluate


def test_train(): ...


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
