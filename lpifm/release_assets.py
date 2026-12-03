"""Local paths and integrity metadata for individual LPIFM release weights."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "release_assets.json"
MODELS = ("paper", "full")
ASSET_IDS = (*MODELS, "eva-init", "eva-ft")
V1_FILENAME = "lpifm_vifb_baseline_v1.pt"
V1_HF_REVISION = "4f224adc1c7cb47e5add58e53879772656a6a7e7"
V1_VIFB_SHA256 = "28c98f3fdb1da138c3bc7a0ea952b2707dd25a9ec1531fd6375064ed3349cd3a"
R1_SOURCE_SHA256 = {
    "paper": V1_VIFB_SHA256,
    "eva-init": V1_VIFB_SHA256,
    "eva-ft": "2eae85ec927c105d543d3865465486ac6af0129a8cabaf6bc8a98f7c54649807",
}


def verify_release_source(model, digest):
    """Bind historical paper endpoints to their archived training checkpoint."""
    expected = R1_SOURCE_SHA256.get(model)
    if expected is not None and digest != expected:
        raise ValueError(f"{model} requires original R1 source SHA-256 {expected}, got {digest}")



def read_manifest(path: Path = MANIFEST) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != 1 or set(data["assets"]) != set(ASSET_IDS):
        raise ValueError(f"Unexpected LPIFM asset manifest in {path}")
    names = set()
    for key, item in data["assets"].items():
        name = item["filename"]
        if not re.fullmatch(r"lpifm_[a-z0-9_]+\.pt", name) or name in names:
            raise ValueError(f"Invalid or duplicate asset filename for {key}")
        names.add(name)
    return data


def resolve_model_checkpoint(*, model=None, ckpt=None, default_model="paper", weights=None) -> Path:
    if ckpt is not None:
        if model is not None:
            raise ValueError("Specify either --model or --ckpt")
        return Path(ckpt)
    name = model or default_model
    if name not in MODELS:
        raise ValueError(f"VIFB model must be one of {MODELS}")
    item = read_manifest()["assets"][name]
    path = ROOT / "checkpoints" / item["filename"]
    # A pre-existing v1 installation supports old commands without --ckpt.
    if model is None and name == "paper":
        legacy = path.with_name(V1_FILENAME)
        if legacy.is_file() and (not path.is_file() or weights in ("ema", "swa")):
            return legacy
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing local {name} weights at {path}. "
            f"See configs/release_assets.json (status: {item['status']}). "
            f"Download the weights with:\n  python scripts/download_assets.py --model {name}\n"
            "For an existing training checkpoint use --ckpt PATH."
        )
    return path


def file_digest(path: Path, algorithm="sha256") -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve_insertion_checkpoint(*, model=None, ckpt=None) -> Path:
    """Require the same released full weights for every official VIFB ranking."""
    if model not in (None, "full"):
        raise ValueError("Official VIFB insertion requires the full checkpoint. Use --model full.")
    path = resolve_model_checkpoint(model=model, ckpt=ckpt, default_model="full")
    asset = read_manifest()["assets"]["full"]
    identity = asset.get("published") or asset.get("local")
    if not identity or file_digest(path) != identity["sha256"]:
        raise ValueError("Checkpoint SHA-256 does not match the verified full VIFB weights.")
    return path
