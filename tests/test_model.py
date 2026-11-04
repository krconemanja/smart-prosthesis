"""Tests for build_model in ml/model.py."""

import pytest
import torch

from model import build_model, GRASP_CLASSES


# One ResNet and one MobileNet: they take different branches when the head is
# replaced (model.fc vs model.classifier[-1]).
@pytest.mark.parametrize("model_name", ["mobilenet_v3_small", "resnet18"])
def test_build_model_outputs_one_score_per_class(model_name):
    model, _ = build_model(model_name)

    # A black dummy image of the input size (batch, channels, height, width);
    # only its shape matters here.
    out = model.eval()(torch.zeros(1, 3, 224, 224))

    assert out.shape == (1, len(GRASP_CLASSES))


@pytest.mark.parametrize("model_name", ["mobilenet_v3_small", "resnet18"])
def test_only_head_is_trainable_when_frozen(model_name):
    model, _ = build_model(model_name)
    trainable = []
    for n, p in model.named_parameters():
        if p.requires_grad:
            trainable.append(n)

    # The new head's weight and bias.
    assert len(trainable) == 2
