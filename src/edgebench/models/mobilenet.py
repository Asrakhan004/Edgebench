from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def load_mobilenet(num_classes: int = 37):
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=weights)

    for parameter in model.parameters():
        parameter.requires_grad = False

    model.classifier[-1] = nn.Linear(
        model.classifier[-1].in_features,
        num_classes,
    )

    return model
