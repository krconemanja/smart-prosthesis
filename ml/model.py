"""Grasp classifier: pretrained torchvision backbones with a new 4-class head."""

from torch import nn
from torchvision import models

# If Pytorch updates, this might change, so if there is an ImportError, check this first.
from torchvision.transforms._presets import ImageClassification

# Grasp classes based on Došen et al. 2010 (see docs/references.md).
# Output order of the classifier. Dataset folders, confusion matrices and the
# fusion code must all use this same order.
GRASP_CLASSES = ["palmar", "lateral", "tri_digit", "bi_digit"]

# Candidate backbones: name -> (constructor, pretrained ImageNet weights).
# Adding a model here makes it available to build_model() by name.
BACKBONES = {
    "mobilenet_v3_small": (
        models.mobilenet_v3_small,
        models.MobileNet_V3_Small_Weights.DEFAULT,
    ),
    "mobilenet_v3_large": (
        models.mobilenet_v3_large,
        models.MobileNet_V3_Large_Weights.DEFAULT,
    ),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
}


def build_model(
    model_name: str, num_classes: int = len(GRASP_CLASSES), freeze_backbone: bool = True
) -> tuple[nn.Module, ImageClassification]:
    """Load a pretrained backbone and replace its last layer with a new head.

    Returns (model, preprocess). preprocess is the resize/crop/normalize
    pipeline the pretrained weights expect; apply it to every image the model
    sees, including on the prosthesis.
    """
    constructor, weights = BACKBONES[model_name]
    model = constructor(weights=weights)

    # Freeze before swapping the head, so only the new head stays trainable.
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False

    # The last layer is named differently per architecture.
    if model_name.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)

    return model, weights.transforms()
