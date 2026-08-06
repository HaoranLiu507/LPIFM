"""Frozen-checkpoint LPIFM inference helpers (decode, load, batched forward)."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from lpifm.dataset import build_default_transform
from lpifm.model import LPIFM

LABEL_A, LABEL_B, LABEL_TIE = 0, 1, 2
DEFAULT_T = 0.3
DEFAULT_TCAL = 1.0
DEFAULT_IMAGE_SIZE = 384


def seed_everything(seed: int = 200) -> None:
    """Best-effort determinism for reproducibility."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _ensure_rgb(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    if img.mode in {"L", "I;16", "I"}:
        g = img.convert("L")
        return Image.merge("RGB", (g, g, g))
    return img.convert("RGB")


def decode_gap(
    d: torch.Tensor,
    *,
    t: float = DEFAULT_T,
    t_cal: float = DEFAULT_TCAL,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode gap scores to ternary decisions.

    Contract (paper freeze):
      d_cal = d / T_cal
      if d_cal > t  -> 0 (A better)
      elif d_cal < -t -> 1 (B better)
      else -> 2 (Tie)

    Defaults: t=0.3, T_cal=1.0.
    """
    if d.dim() == 2 and d.size(1) == 1:
        d_flat = d.squeeze(1)
    else:
        d_flat = d.view(d.size(0), -1)[:, 0]
    d_cal = d_flat / max(1e-8, float(t_cal))
    preds = torch.full_like(d_cal, LABEL_TIE, dtype=torch.long)
    preds = torch.where(d_cal > float(t), torch.zeros_like(preds), preds)
    preds = torch.where(d_cal < -float(t), torch.ones_like(preds), preds)
    return d_cal, preds


def _disable_pretrained(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Copy config and force pretrained=False so init does not hit the network."""
    cfg = copy.deepcopy(cfg)
    model_cfg = cfg.setdefault("model", {})
    model_cfg["pretrained"] = False
    bb = model_cfg.get("backbone")
    if isinstance(bb, dict):
        bb["pretrained"] = False
        bb["require_pretrained"] = False
    return cfg


def _pick_state_dict(ckpt: Dict[str, Any]) -> Tuple[Any, str]:
    """Load order: swa_state_dict → ema_state_dict → model_state_dict."""
    for key, name in (
        ("swa_state_dict", "swa"),
        ("ema_state_dict", "ema"),
        ("model_state_dict", "base"),
    ):
        sd = ckpt.get(key)
        if sd is not None:
            return sd, name
    if "model" in ckpt and ckpt["model"] is not None:
        return ckpt["model"], "base"
    raise KeyError("Checkpoint has no swa/ema/model state_dict")


@dataclass
class InferenceBundle:
    model: LPIFM
    device: torch.device
    transform: Any
    image_size: int
    t: float
    t_cal: float
    variant: str
    ckpt_path: Path
    config_source: str


def load_frozen_model(
    ckpt_path: os.PathLike,
    *,
    yaml_backup: Optional[os.PathLike] = None,
    device: Optional[torch.device] = None,
    t: float = DEFAULT_T,
    t_cal: float = DEFAULT_TCAL,
    seed: Optional[int] = 200,
) -> InferenceBundle:
    """Load a frozen LPIFM checkpoint for inference (no training)."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {ckpt_path}")

    if seed is not None:
        seed_everything(int(seed))

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unexpected checkpoint type: {type(ckpt)}")

    if "config" in ckpt and isinstance(ckpt["config"], dict):
        config = ckpt["config"]
        config_source = "checkpoint"
    else:
        import yaml

        if yaml_backup is None:
            raise FileNotFoundError(
                "No ckpt['config'] and yaml_backup was not provided"
            )
        yaml_backup = Path(yaml_backup)
        if not yaml_backup.is_file():
            raise FileNotFoundError(
                f"No ckpt['config'] and YAML backup missing: {yaml_backup}"
            )
        with open(yaml_backup, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        config_source = "yaml_backup"

    image_size = int(config.get("dataset", {}).get("image_size", DEFAULT_IMAGE_SIZE))
    init_cfg = _disable_pretrained(config)
    model = LPIFM(init_cfg)
    state_dict, variant = _pick_state_dict(ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[lpifm.inference] load_state_dict missing keys: {len(missing)}")
    if unexpected:
        print(f"[lpifm.inference] load_state_dict unexpected keys: {len(unexpected)}")

    model.to(device)
    model.eval()
    transform = build_default_transform(image_size=image_size)

    return InferenceBundle(
        model=model,
        device=device,
        transform=transform,
        image_size=image_size,
        t=float(t),
        t_cal=float(t_cal),
        variant=variant,
        ckpt_path=ckpt_path,
        config_source=config_source,
    )


class PairImageDataset(Dataset):
    """Load IR/VI/A/B tensors for a list of relative pair records."""

    def __init__(
        self,
        dataset_root: os.PathLike,
        pairs: Sequence[Dict[str, Any]],
        transform,
        *,
        swap: bool = False,
        ir_dirname: str = "IR",
        vi_dirname: str = "VI",
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.pairs = list(pairs)
        self.transform = transform
        self.swap = bool(swap)
        self.ir_dirname = ir_dirname
        self.vi_dirname = vi_dirname

    def __len__(self) -> int:
        return len(self.pairs)

    def _open(self, rel: str) -> Image.Image:
        path = self.dataset_root / rel.replace("\\", "/")
        return _ensure_rgb(Image.open(path))

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        rec = self.pairs[index]
        a_rel = str(rec["a_path"]).replace("\\", "/")
        b_rel = str(rec["b_path"]).replace("\\", "/")
        if self.swap:
            a_rel, b_rel = b_rel, a_rel
        filename = Path(a_rel).name
        ir = self.transform(self._open(f"{self.ir_dirname}/{filename}"))
        vi = self.transform(self._open(f"{self.vi_dirname}/{filename}"))
        a = self.transform(self._open(a_rel))
        b = self.transform(self._open(b_rel))
        return {"ir": ir, "vi": vi, "a": a, "b": b, "index": index}


@torch.no_grad()
def forward_pairs(
    bundle: InferenceBundle,
    dataset_root: os.PathLike,
    pairs: Sequence[Dict[str, Any]],
    *,
    swap: bool = False,
    batch_size: int = 8,
    num_workers: int = 0,
    desc: str = "infer",
    ir_dirname: str = "IR",
    vi_dirname: str = "VI",
) -> Tuple[List[float], List[int]]:
    """Batched forward; returns (d_cal list, decision list)."""
    if len(pairs) == 0:
        return [], []

    ds = PairImageDataset(
        dataset_root,
        pairs,
        bundle.transform,
        swap=swap,
        ir_dirname=ir_dirname,
        vi_dirname=vi_dirname,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(bundle.device.type == "cuda"),
    )

    d_cals: List[Optional[float]] = [None] * len(pairs)
    decisions: List[Optional[int]] = [None] * len(pairs)

    try:
        from tqdm import tqdm

        it = tqdm(loader, desc=desc, leave=False)
    except Exception:
        it = loader

    bundle.model.eval()
    for batch in it:
        ir = batch["ir"].to(bundle.device, non_blocking=True)
        vi = batch["vi"].to(bundle.device, non_blocking=True)
        a = batch["a"].to(bundle.device, non_blocking=True)
        b = batch["b"].to(bundle.device, non_blocking=True)
        idxs = batch["index"].tolist()
        d = bundle.model(ir, vi, a, b)
        d_cal, preds = decode_gap(d, t=bundle.t, t_cal=bundle.t_cal)
        for i, idx in enumerate(idxs):
            d_cals[idx] = float(d_cal[i].item())
            decisions[idx] = int(preds[i].item())

    assert all(x is not None for x in d_cals) and all(x is not None for x in decisions)
    return [float(x) for x in d_cals], [int(x) for x in decisions]  # type: ignore[arg-type]
