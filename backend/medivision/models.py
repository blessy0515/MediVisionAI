"""Model zoo: a CNN trained from scratch plus three transfer-learning backbones.

Every model exposes the same helpers so training, Grad-CAM and the API never
need architecture-specific code:

    build_model(name, num_classes, pretrained)
    head_parameters(model) / backbone_parameters(model)
    freeze_backbone(model) / unfreeze_all(model)
    gradcam_layer(model)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tvm

from .config import NUM_CLASSES, SUPPORTED_MODELS


# --------------------------------------------------------------------------- #
# Custom CNN (trained from scratch)
# --------------------------------------------------------------------------- #
def _conv_block(cin: int, cout: int) -> nn.Sequential:
    # ReLU is not in-place so Grad-CAM hooks see unmodified activations.
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """5 VGG-style blocks -> global average pooling -> dropout -> linear.

    ~3.4M parameters. Serves as the from-scratch baseline that the pretrained
    backbones are compared against.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.4):
        super().__init__()
        chans = [3, 32, 64, 128, 256, 384]
        self.features = nn.Sequential(*[_conv_block(chans[i], chans[i + 1]) for i in range(len(chans) - 1)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(chans[-1], num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def build_model(name: str, num_classes: int = NUM_CLASSES, pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown model {name!r}; choose from {SUPPORTED_MODELS}")

    if name == "simple_cnn":
        model = SimpleCNN(num_classes)
    elif name in ("resnet50", "resnet18"):
        weights = {"resnet50": tvm.ResNet50_Weights.IMAGENET1K_V2,
                   "resnet18": tvm.ResNet18_Weights.IMAGENET1K_V1}[name] if pretrained else None
        model = getattr(tvm, name)(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    elif name == "efficientnet_b0":
        model = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    elif name == "densenet121":
        model = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.classifier.in_features, num_classes))

    model.arch = name  # type: ignore[attr-defined]
    return model


def _head(model: nn.Module) -> nn.Module:
    arch = model.arch
    if arch.startswith("resnet"):
        return model.fc
    return model.classifier  # simple_cnn, efficientnet, densenet


def head_parameters(model: nn.Module):
    return list(_head(model).parameters())


def backbone_parameters(model: nn.Module):
    head_ids = {id(p) for p in head_parameters(model)}
    return [p for p in model.parameters() if id(p) not in head_ids]


def freeze_backbone(model: nn.Module) -> None:
    """Phase 1 of transfer learning: only the new classifier head learns."""
    for p in backbone_parameters(model):
        p.requires_grad = False
    for p in head_parameters(model):
        p.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True


def set_frozen_bn_eval(model: nn.Module) -> None:
    """Keep BatchNorm running stats fixed for frozen layers (call after model.train())."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def gradcam_layer(model: nn.Module) -> nn.Module:
    """Last spatial feature layer, i.e. the best trade-off of semantics vs. resolution."""
    arch = model.arch
    if arch == "simple_cnn":
        return model.features[-1]
    if arch.startswith("resnet"):
        return model.layer4[-1]
    if arch == "efficientnet_b0":
        return model.features[-1]
    if arch == "densenet121":
        # denseblock4 output is a fresh tensor; norm5's output is later modified
        # by an in-place ReLU inside DenseNet.forward, which breaks hooks.
        return model.features.denseblock4
    raise ValueError(arch)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))
