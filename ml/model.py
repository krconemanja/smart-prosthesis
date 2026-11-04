from torchvision import models
import torch.nn as nn

GRASP_CLASSES = ["palmar", "lateral", "tri_digit", "bi_digit"]

BACKBONES = {
    "mobilenet_v3_small": (
        models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT
    ),
    "mobilenet_v3_large": (
        models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT
    ),
    "efficientnet_b0": (
        models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT
    ),
    "resnet18": (
        models.resnet18, models.ResNet18_Weights.DEFAULT
    ),
}

def build_model(model_name, num_classes=len(GRASP_CLASSES), freeze_backbone=True):
    
    constructor, weights = BACKBONES[model_name]
    model = constructor(weights=weights)

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False

    if model_name.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)

    return model, weights.transforms()