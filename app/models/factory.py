"""Torchvision-backed architectures, imported lazily to keep an untrained install usable."""
from __future__ import annotations
import torch.nn as nn


def build_model(name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    try:
        from torchvision import models
    except Exception as exc:
        raise RuntimeError("Model architectures require a compatible PyTorch and torchvision install. See README.md.") from exc
    key = name.lower().replace("-", "").replace("_", "")
    if key == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model
    if key == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if key in {"efficientnetb0", "efficientnet"}:
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {name}. Choose densenet121, resnet50, or efficientnet_b0.")
