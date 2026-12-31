"""Fast ResNet18 checks without downloading pretrained weights."""

import pytest
import torch

from edgebench.models.resnet import load_resnet18, resnet_backbone


def test_resnet18_transfer_learning():
    model = load_resnet18(num_classes=37, pretrained=False)
    assert model.fc.out_features == 37
    assert all(
        not p.requires_grad
        for p in model.parameters()
        if p is not model.fc.weight and p is not model.fc.bias
    )
    assert all(p.requires_grad for p in model.fc.parameters())
    backbone = resnet_backbone(model)
    backbone.eval()
    assert not model.bn1.training
    with torch.inference_mode():
        assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 37)


def test_resnet18_rejects_invalid_class_count():
    with pytest.raises(ValueError, match="num_classes"):
        load_resnet18(num_classes=0, pretrained=False)
