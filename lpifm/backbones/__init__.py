from __future__ import annotations

from typing import Callable, Dict, Tuple, Any, List

import importlib
import pkgutil

import torch.nn as nn

# Simple registry for backbone builders
_REGISTRY: Dict[str, Callable[..., Tuple[nn.Module, int]]] = {}


def register_backbone(name: str) -> Callable[[Callable[..., Tuple[nn.Module, int]]], Callable[..., Tuple[nn.Module, int]]]:
    """Decorator to register a backbone builder under a given name.

    Builder signature: (pretrained: bool = True, **kwargs) -> (encoder_module, feature_dim)
    """

    key = str(name).lower()

    def _decorator(fn: Callable[..., Tuple[nn.Module, int]]) -> Callable[..., Tuple[nn.Module, int]]:
        _REGISTRY[key] = fn
        return fn

    return _decorator


def available_backbones() -> List[str]:
    """Return sorted list of available backbone names."""

    return sorted(_REGISTRY.keys())


def build_backbone(name: str, *, pretrained: bool = True, **kwargs: Any) -> Tuple[nn.Module, int]:
    """Build a registered backbone by name.

    Returns (encoder_module, feature_dim).
    """

    if not _REGISTRY:
        _auto_import_submodules()
    key = str(name).lower()
    if key not in _REGISTRY:
        # Retry after attempting auto-import (in case __init__ imported before modules)
        _auto_import_submodules()
    builder = _REGISTRY.get(key)
    if builder is None:
        raise KeyError(f"Backbone '{name}' is not registered. Available: {', '.join(available_backbones())}")
    return builder(pretrained=pretrained, **kwargs)


def _auto_import_submodules() -> None:
    """Import all submodules in this package to trigger registrations."""

    pkg_name = __name__
    pkg_path = __path__  # type: ignore[name-defined]
    for mod in list(pkgutil.iter_modules(pkg_path)):
        if mod.ispkg:
            continue
        full_name = f"{pkg_name}.{mod.name}"
        if full_name not in globals():
            try:
                importlib.import_module(full_name)
            except Exception:
                # Avoid failing package import if an optional backbone has missing deps
                pass


