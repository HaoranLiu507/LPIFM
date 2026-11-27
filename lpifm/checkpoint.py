"""Select one LPIFM checkpoint weight set before training or evaluation."""

from collections.abc import Mapping

WEIGHT_VARIANTS = ("base", "ema", "swa")


def select_weights(checkpoint, variant="base"):
    """Return (state_dict, actual_variant). Old 'auto' configs use paper base."""
    if variant == "auto":
        variant = "base"
    if variant not in WEIGHT_VARIANTS:
        raise ValueError(f"Unknown weight variant {variant!r}; expected {WEIGHT_VARIANTS}")
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Expected a checkpoint dictionary or a raw base state dict")

    keys = ("model_state_dict", "model") if variant == "base" else (f"{variant}_state_dict",)
    for key in keys:
        state = checkpoint.get(key)
        if isinstance(state, Mapping) and state:
            return state, variant
    if variant == "base" and checkpoint and all(
        isinstance(key, str) and hasattr(value, "shape") for key, value in checkpoint.items()
    ):
        return checkpoint, variant
    raise KeyError(f"Checkpoint does not contain the requested {variant!r} weights ({', '.join(keys)})")
