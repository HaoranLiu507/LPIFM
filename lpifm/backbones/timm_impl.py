from __future__ import annotations

from typing import Tuple

import torch.nn as nn

from . import register_backbone


def _finalize_timm_model(model: nn.Module) -> Tuple[nn.Module, int]:
    """Reset classifier to return pooled features and get feature_dim.

    Works for most timm models exposing reset_classifier / num_features.
    """

    # Many timm models implement reset_classifier(num_classes, global_pool)
    reset = getattr(model, "reset_classifier", None)
    if callable(reset):
        # num_classes=0 removes classifier head, preserves pooling
        reset(0)
    # num_features should reflect pooled feature dim
    feature_dim = int(getattr(model, "num_features", 0)) or 0
    if feature_dim <= 0:
        # Fallback: try to infer from a common attr
        feat = getattr(model, "feature_info", None)
        if feat and hasattr(feat, "channels"):
            try:
                feature_dim = int(feat.channels()[-1])
            except Exception:
                pass
    if feature_dim <= 0:
        # Conservative default if model lacks the common API
        feature_dim = 512
    return model, feature_dim


@register_backbone("timm")
def build_timm_backbone(*, pretrained: bool = True, model_name: str, **kwargs) -> Tuple[nn.Module, int]:
    """Generic timm backbone builder.

    Params (via config model.backbone.params):
      - model_name: required timm model name (e.g., "convnextv2_base.fcmae_ft_in1k")
      - any extra kwargs passed to timm.create_model
    """

    try:
        import timm
    except Exception as e:
        raise ImportError("timm is required for 'timm' backbone. Please `pip install timm`. ") from e

    if not isinstance(model_name, str) or not model_name:
        raise ValueError("'model_name' must be a non-empty string for timm backbone")

    model = timm.create_model(model_name, pretrained=pretrained, **kwargs)
    return _finalize_timm_model(model)


