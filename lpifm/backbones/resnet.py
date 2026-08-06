from __future__ import annotations

import torch.nn as nn
import torchvision.models as M

from . import register_backbone


def _finalize_resnet(base: nn.Module) -> tuple[nn.Module, int]:
    """Replace classifier with identity and return (model, feature_dim)."""

    if hasattr(base, "fc") and isinstance(base.fc, nn.Linear):
        feature_dim = int(base.fc.in_features)
        base.fc = nn.Identity()
    else:
        # Conservative fallback
        feature_dim = 512
    return base, feature_dim


@register_backbone("resnet18")
def build_resnet18(*, pretrained: bool = True, **_: object) -> tuple[nn.Module, int]:
    weights = M.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    base = M.resnet18(weights=weights)
    return _finalize_resnet(base)


@register_backbone("resnet50")
def build_resnet50(*, pretrained: bool = True, **_: object) -> tuple[nn.Module, int]:
    weights = M.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    base = M.resnet50(weights=weights)
    return _finalize_resnet(base)


