"""ResNet18 transfer learning for pet classification."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.resnet import ResNet


def load_resnet18(num_classes: int = 37, *, pretrained: bool = True) -> ResNet:
    """Freeze the backbone and replace the classification layer."""
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def resnet_backbone(model: ResNet) -> nn.Module:
    """Return shared feature layers so their batch statistics stay frozen."""
    return nn.Sequential(*list(model.children())[:-1])
