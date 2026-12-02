import argparse
import copy
import hashlib
import json
import os
import random
import time
import zipfile
from pathlib import Path
from typing import Tuple, Dict, Any, List, Iterator, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler, Sampler
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from sklearn.model_selection import GroupShuffleSplit
import torchvision
from tqdm import tqdm
import yaml
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

try:
    from ptflops import get_model_complexity_info
    PTFLOPS_AVAILABLE = True
except ImportError:
    PTFLOPS_AVAILABLE = False

from lpifm.checkpoint import WEIGHT_VARIANTS, select_weights
from lpifm.dataset import FusionPairDataset, build_default_transform, build_joint_transform
from lpifm.model import LPIFM, compute_loss
from lpifm.backbones import build_backbone


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed all random number generators for reproducibility.
    
    Args:
        seed: The seed value to use for all RNGs.
        deterministic: If True, also set PyTorch to use deterministic algorithms.
                       Note: This may significantly reduce performance.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
    
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        # Enable cuDNN auto-tuning for performance (may introduce some non-determinism)
        torch.backends.cudnn.benchmark = True


def _worker_init_fn(worker_id: int) -> None:
    """Initialize each DataLoader worker with a unique seed.
    
    This prevents all workers from having the same random state, which would
    cause duplicate augmentations and reduce effective data diversity.
    """
    # Get the base seed from the main process
    worker_seed = torch.initial_seed() % 2**32
    # Seed worker-local RNGs (torch already incorporates worker_id in initial_seed)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def format_number(num: float) -> str:
    """Format large numbers with appropriate units."""
    if num >= 1e9:
        return f"{num/1e9:.2f}B"
    elif num >= 1e6:
        return f"{num/1e6:.2f}M"
    elif num >= 1e3:
        return f"{num/1e3:.2f}K"
    else:
        return f"{num:.2f}"


def get_model_info(model: LPIFM, input_size: Tuple[int, ...], backbone_name: str) -> Tuple[str, str, str, str]:
    """Get parameter count and FLOPs for model and backbone separately."""

    # Calculate total model parameters
    total_params = sum(p.numel() for p in model.parameters())

    # Create a temporary backbone to get its parameters
    try:
        bb_model, _ = build_backbone(str(backbone_name), pretrained=False)
        backbone = bb_model
    except Exception:
        backbone = model.encoder  # fallback

    # Calculate backbone parameters
    backbone_params = sum(p.numel() for p in backbone.parameters())

    # Calculate FLOPs using ptflops (if available)
    if PTFLOPS_AVAILABLE:
        try:
            # Create a wrapper for multi-input model
            class MultiInputWrapper(nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.model = model

                def forward(self, x):
                    # For FLOPs estimation, create dummy inputs
                    # Input shape is (B, 6, H, W) for IR+VI, but we need to create 4 separate inputs
                    b, c, h, w = x.shape
                    # Create 4 separate inputs: ir, vi, a, b
                    ir = x[:, :3]  # First 3 channels as IR
                    vi = x[:, 3:]  # Last 3 channels as VI
                    a = x[:, :3]   # Same as IR for fusion A
                    b = x[:, 3:]   # Same as VI for fusion B
                    return self.model(ir, vi, a, b)

            wrapped_model = MultiInputWrapper(model)

            # Get FLOPs for full model
            flops, _ = get_model_complexity_info(
                wrapped_model, input_size,
                as_strings=False,
                print_per_layer_stat=False,
                verbose=False
            )

            # Get FLOPs for backbone only (RGB input)
            backbone_flops, _ = get_model_complexity_info(
                backbone, (3, input_size[1], input_size[2]),  # RGB input for backbone
                as_strings=False,
                print_per_layer_stat=False,
                verbose=False
            )

            flops_str = format_number(flops)
            backbone_flops_str = format_number(backbone_flops)

        except Exception as e:
            flops_str = "N/A"
            backbone_flops_str = "N/A"
    else:
        flops_str = "Install ptflops"
        backbone_flops_str = "Install ptflops"

    backbone_params_str = format_number(backbone_params)
    total_params_str = format_number(total_params)

    return total_params_str, backbone_params_str, flops_str, backbone_flops_str


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


class ModelEMA:
    """Exponential Moving Average for model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.ema = copy.deepcopy(model)
        self.ema.eval()
        self.decay = float(decay)
        for p in self.ema.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if k in msd:
                v.copy_(v * d + msd[k] * (1.0 - d))


class _ListBatchSampler(Sampler[List[int]]):
    """Simple batch sampler that yields fixed index batches for a given epoch.

    This lets us fully control batch composition (e.g., curriculum by difficulty).
    """

    def __init__(self, indices: List[int], batch_size: int, drop_last: bool = False) -> None:
        self.indices = list(indices)
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)

    def __iter__(self) -> Iterator[List[int]]:
        bs = self.batch_size
        n = len(self.indices)
        for i in range(0, n, bs):
            batch = self.indices[i:i + bs]
            if len(batch) < bs and self.drop_last:
                break
            yield batch

    def __len__(self) -> int:
        n = len(self.indices)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size


def _extract_method_name(rel_path: str) -> str:
    """Return the top-level method directory from a relative path like 'U2Fusion/foo.jpg'."""
    import os as _os
    d = _os.path.dirname(rel_path)
    return d.split("/")[0].split("\\")[0]


def _bucket_indices_by_rank_diff(
    base_dataset: FusionPairDataset,
    base_indices: List[int],
    method_to_rank: Dict[str, int],
    *,
    large_min: int,
    medium_min: int,
) -> Dict[str, List[int]]:
    """Group base indices into difficulty buckets by method rank difference.

    - large: |Δrank| >= large_min
    - medium: medium_min <= |Δrank| < large_min
    - small: |Δrank| < medium_min
    """
    large, medium, small = [], [], []
    for idx in base_indices:
        s = base_dataset.samples[idx]
        a_m = _extract_method_name(s.a_path)
        b_m = _extract_method_name(s.b_path)
        ra = method_to_rank.get(a_m, None)
        rb = method_to_rank.get(b_m, None)
        if ra is None or rb is None:
            # Unknown method: treat as small gap to avoid over-trusting
            small.append(idx)
            continue
        gap = abs(ra - rb)
        if gap >= int(large_min):
            large.append(idx)
        elif gap >= int(medium_min):
            medium.append(idx)
        else:
            small.append(idx)
    return {"large": large, "medium": medium, "small": small}


def _build_epoch_indices_from_buckets(
    *,
    buckets_subset: Dict[str, List[int]],
    batch_size: int,
    mix: Dict[str, float],
    epoch_seed: int,
) -> List[int]:
    """Construct a list of subset indices for the epoch honoring per-batch mix.

    We compute per-batch counts from mix, fill each batch by sampling (with replacement if needed)
    from the corresponding bucket pools, and shuffle batches.
    """
    import math as _math
    import random as _random

    # Flatten bucket pools (subset indices) and set up RNG
    pools = {
        k: list(v) if v else []
        for k, v in buckets_subset.items()
    }
    _random.seed(epoch_seed)
    for v in pools.values():
        _random.shuffle(v)

    n_total = sum(len(v) for v in pools.values())
    if n_total == 0:
        return []

    num_batches = max(1, _math.ceil(n_total / batch_size))

    # Compute per-batch target counts; ensure they sum to batch_size
    raw_counts = {k: max(0.0, float(mix.get(k, 0.0))) for k in ("large", "medium", "small")}
    s = sum(raw_counts.values()) or 1.0
    fracs = {k: (v / s) for k, v in raw_counts.items()}
    base_counts = {k: int(_math.floor(fracs[k] * batch_size)) for k in fracs}
    remainder = batch_size - sum(base_counts.values())
    # Distribute remainder to buckets with largest fractional parts (stable order large, medium, small)
    fr_part = {k: (fracs[k] * batch_size) - base_counts[k] for k in fracs}
    for k, _ in sorted(fr_part.items(), key=lambda kv: (-kv[1], ["large", "medium", "small"].index(kv[0]))):
        if remainder <= 0:
            break
        base_counts[k] += 1
        remainder -= 1

    def _draw_from_pool(name: str, count: int) -> List[int]:
        out: List[int] = []
        pool = pools[name]
        if not pool:
            return out
        # Refill by reshuffling if we run out (sampling with replacement behavior)
        for _ in range(count):
            if not pool:
                # Reinitialize from original bucket
                pool.extend(buckets_subset[name])
                _random.shuffle(pool)
            out.append(pool.pop())
        return out

    # Build batches
    batches: List[List[int]] = []
    for _ in range(num_batches):
        b_idx: List[int] = []
        b_idx.extend(_draw_from_pool("large", base_counts.get("large", 0)))
        b_idx.extend(_draw_from_pool("medium", base_counts.get("medium", 0)))
        b_idx.extend(_draw_from_pool("small", base_counts.get("small", 0)))
        # In case some buckets are empty, top-up from any available pool
        while len(b_idx) < batch_size:
            any_pool = max((pools.get("large", []), pools.get("medium", []), pools.get("small", [])), key=len)
            if not any_pool:
                break
            b_idx.append(any_pool.pop())
        if b_idx:
            _random.shuffle(b_idx)
            batches.append(b_idx)

    # Shuffle batch order and flatten
    _random.shuffle(batches)
    flat = [i for batch in batches for i in batch]
    return flat


def plot_training_curves(
    epochs: List[int],
    train_losses: List[float],
    val_losses: List[float],
    train_accs: List[float],
    val_accs: List[float],
    save_path: str
) -> None:
    """Plot and save training curves for loss and accuracy."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curves
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Accuracy curves
    ax2.plot(epochs, train_accs, 'b-', label='Train Acc', linewidth=2)
    ax2.plot(epochs, val_accs, 'r-', label='Val Acc', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


@torch.no_grad()
def update_bn_lpifm(dataloader: DataLoader, model: nn.Module, device: torch.device, max_batches: int | None = 200) -> None:
    """Update BatchNorm buffers for LPIFM/AveragedModel using dict batches.

    Runs a forward pass in train mode (BN updates) without gradients.
    """
    was_training = model.training
    model.train()
    num_batches = 0
    for batch in dataloader:
        ir = batch["ir"].to(device, non_blocking=True)
        vi = batch["vi"].to(device, non_blocking=True)
        a = batch["a"].to(device, non_blocking=True)
        b = batch["b"].to(device, non_blocking=True)
        # Forward; outputs unused
        if device.type == 'cuda':
            torch.cuda.synchronize()
        _ = model(ir, vi, a, b)
        num_batches += 1
        if max_batches is not None and num_batches >= max_batches:
            break
    if not was_training:
        model.eval()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train comparison model for image fusion quality")
    p.add_argument("--config", type=str, default="configs/lpifm_vifb_baseline_v1.yaml", help="Path to configuration YAML file")
    p.add_argument("--dataset_root", type=str, help="Override dataset root from config")
    p.add_argument("--labels_json", type=str, help="Override labels JSON path from config")
    p.add_argument("--out_dir", type=str, help="Override output directory from config")
    p.add_argument("--timestamp", action="store_true", help="Add timestamp to output directory name")
    p.add_argument("--seed", type=int, help="Override global random seed for training reproducibility")
    p.add_argument("--split_seed", type=int, help="Override dataset split seed (keeps task constant across runs)")
    p.add_argument(
        "--init_from",
        type=str,
        default=None,
        help=(
            "Load model weights only from a checkpoint and start training from epoch 1. "
            "Does not restore optimizer/scheduler/EMA/SWA/epoch. "
            "Use a fresh output directory when explicitly selecting --init_weights."
        ),
    )
    p.add_argument("--init_weights", choices=WEIGHT_VARIANTS,
                   help="Weights to read with --init_from (default: base; EVAFusion transfer: ema).")
    p.add_argument("--stop_after_epoch", type=int,
                   help="Stop after saving this epoch; keep the scheduler's configured training horizon.")
    args = p.parse_args()
    if args.init_weights and not args.init_from:
        p.error("--init_weights requires --init_from")
    return args


@torch.no_grad()
def evaluate(
    model: LPIFM,
    loader: DataLoader,
    device: torch.device,
    *,
    margin_m: float,
    tie_band_tau: float,
    pref_temperature_T: float,
    margin_weight: float,
    tie_weight: float,
    class_weights: tuple[float, float, float] | None,
    tie_threshold_t: float,
    calibration_temperature_Tcal: float,
) -> Tuple[float, float, Tuple[float, float, float]]:
    model.eval()
    total = 0
    correct = 0
    per_class_total = [0, 0, 0]
    per_class_correct = [0, 0, 0]
    loss_sum = 0.0

    pbar = tqdm(loader, desc="Evaluating", leave=False)
    for batch in pbar:
        ir = batch["ir"].to(device, non_blocking=True)
        vi = batch["vi"].to(device, non_blocking=True)
        a = batch["a"].to(device, non_blocking=True)
        b = batch["b"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        if device.type == 'cuda':
            torch.cuda.synchronize()
        d = model(ir, vi, a, b)  # (B,1)
        loss = compute_loss(
            d,
            labels,
            margin_m=margin_m,
            tie_band_tau=tie_band_tau,
            pref_temperature_T=pref_temperature_T,
            margin_weight=margin_weight,
            tie_weight=tie_weight,
            class_weights=class_weights,
        )

        # Predictions via threshold on calibrated gap
        if d.dim() == 2 and d.size(1) == 1:
            d_flat = d.squeeze(1)
        else:
            d_flat = d.view(d.size(0), -1)[:, 0]
        d_cal = d_flat / max(1e-8, float(calibration_temperature_Tcal))
        t = float(tie_threshold_t)
        preds = torch.full_like(labels, 2)  # default tie
        preds = torch.where(d_cal > t, torch.tensor(0, device=labels.device, dtype=labels.dtype), preds)
        preds = torch.where(d_cal < -t, torch.tensor(1, device=labels.device, dtype=labels.dtype), preds)

        bs = labels.size(0)
        total += bs
        correct += (preds == labels).sum().item()
        loss_sum += loss.item() * bs

        for c in (0, 1, 2):
            mask = labels == c
            per_class_total[c] += mask.sum().item()
            per_class_correct[c] += ((preds == c) & mask).sum().item()

    acc = correct / max(1, total)
    per_class_acc = tuple(
        (per_class_correct[c] / max(1, per_class_total[c])) for c in (0, 1, 2)
    )
    avg_loss = loss_sum / max(1, total)
    return avg_loss, acc, per_class_acc


def build_training_dataset(dataset_config):
    root = dataset_config["root"]
    labels = dataset_config["labels_json"]
    size = dataset_config["image_size"]
    augment = dataset_config.get("augment") or {}
    if augment and augment.get("enabled", True):
        return FusionPairDataset(root, labels, joint_transform=build_joint_transform(size, aug_cfg=augment))
    return FusionPairDataset(root, labels, transform=build_default_transform(size))


def scene_split_indices(filenames, labels, val_filenames, *, split_mode, val_ratio, seed):
    """Return train/val indices in their respective files for explicit validation."""
    if split_mode == "all_scenes":
        if val_filenames is not None or val_ratio != 0:
            raise ValueError("All-scenes training requires no validation labels or holdout ratio")
        return np.arange(len(labels)), np.empty(0, dtype=int)
    if val_filenames is not None:
        if not labels or not val_filenames or val_ratio != 0:
            raise ValueError("Explicit validation requires nonempty label files and val_ratio=0")
        train_scenes = {Path(name).stem for name in filenames}
        val_scenes = {Path(name).stem for name in val_filenames}
        overlap = train_scenes & val_scenes
        if overlap:
            raise ValueError(f"Train/validation scene overlap: {sorted(overlap)}")
        return np.arange(len(labels)), np.arange(len(val_filenames))
    split = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    return next(split.split(labels, labels, groups=filenames))


def validate_full_inputs(config, init_from):
    """Bind a fixed 60-epoch run to the full labels and historical VIFB pixels."""
    ds = config["dataset"]
    training = config["training"]
    if (float(ds["val_ratio"]) != 0 or init_from or training["epochs"] != 60
            or training["scheduler"]["type"] != "cosine_warmup"
            or training.get("early_stopping", {}).get("enabled", False)):
        raise ValueError("Full VIFB uses 60 epochs, pretrained-backbone initialization, "
                         "cosine warmup and no held-out validation/early stopping")
    labels_text = Path(ds["labels_json"]).read_text(encoding="utf-8").rstrip("\n")
    if hashlib.sha256(labels_text.encode("utf-8")).hexdigest() != ds["labels_text_sha256"]:
        raise ValueError("Full VIFB training labels differ from the prepared configuration")
    root = Path(ds["root"])
    manifest = root / "verification" / "files.json"
    if not manifest.exists():
        from scripts.prepare_vifb_reference import verify_reference_pixels
        verify_reference_pixels(root)
        return
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != config["input_pixels"]["manifest_sha256"]:
        raise ValueError("Historical VIFB manifest differs from the R1 pixel binding")
    images = [entry for entry in json.loads(raw)["files"] if entry["kind"] == "image"]
    if len({entry["relative"] for entry in images}) != 567 or len(images) != 567:
        raise ValueError("Expected exactly 567 historical VIFB image entries")
    for image in images:
        path = root / image["relative"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != image["cache_sha256"]:
            raise ValueError(f"Historical VIFB image differs: {path}")


def _atomic_save(state, path):
    pending = path.with_suffix(".pt.pending")
    try:
        torch.save(state, pending)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def _best_path(directory, strategy, epoch, accuracy):
    if strategy == "single":
        return directory / "best_checkpoint.pt"
    return directory / f"best_epoch{epoch}_acc{accuracy:.4f}.pt"


def restore_best_accuracy(state, directory, strategy):
    previous = state.get("best_val_acc", 0.0)
    accuracy = state.get("val_acc")
    pattern = "best_checkpoint.pt" if strategy == "single" else "best_epoch*_acc*.pt"
    best_on_disk = 0.0
    for path in directory.glob(pattern):
        saved = torch.load(path, map_location="meta", weights_only=False, mmap=zipfile.is_zipfile(path))
        best_on_disk = max(best_on_disk, saved["val_acc"])
    if accuracy is not None and accuracy >= previous and accuracy > best_on_disk:
        _atomic_save(dict(state, best_val_acc=accuracy), _best_path(directory, strategy, state["epoch"], accuracy))
        best_on_disk = accuracy
    return max(previous, best_on_disk)


def save_epoch_checkpoints(state, directory, strategy, log):
    accuracy = state["val_acc"]
    if accuracy is not None and accuracy > state["best_val_acc"]:
        state["best_val_acc"] = accuracy
        path = _best_path(directory, strategy, state["epoch"], accuracy)
        _atomic_save(state, path)
        log(f"💾 Saved best model: {path.name}")
    _atomic_save(state, directory / "latest_checkpoint.pt")
    return state["best_val_acc"]


def main() -> None:
    args = parse_args()

    # Load configuration
    config = load_config(args.config)

    planned_epochs = int(config['training']['epochs'])
    stop_epoch = planned_epochs if args.stop_after_epoch is None else args.stop_after_epoch
    if not 1 <= stop_epoch <= planned_epochs:
        raise ValueError(f"--stop_after_epoch must be between 1 and {planned_epochs}")

    # Override config with command line arguments if provided
    if args.dataset_root:
        config['dataset']['root'] = args.dataset_root
    if args.labels_json:
        config['dataset']['labels_json'] = args.labels_json
    if args.out_dir:
        config['output']['directory'] = args.out_dir
    if args.split_seed is not None:
        config['dataset']['split_seed'] = args.split_seed
    
    # Handle global training seed (separate from split_seed to keep task constant)
    if args.seed is not None:
        config['system']['seed'] = args.seed
    global_seed: Optional[int] = config.get('system', {}).get('seed')
    if global_seed is not None:
        global_seed = int(global_seed)
        seed_everything(global_seed, deterministic=False)

    split_mode = config['dataset'].get('split_mode', 'scene_holdout')
    if split_mode not in ('scene_holdout', 'all_scenes'):
        raise ValueError(f"Unknown scene split mode: {split_mode!r}")
    full_run = split_mode == 'all_scenes'
    if full_run:
        validate_full_inputs(config, args.init_from)

    # Create timestamped output directory if requested
    out_dir = config['output']['directory']
    if args.timestamp or config['output']['use_timestamp']:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(out_dir, f"train_{timestamp}")

    config['output']['directory'] = out_dir
    os.makedirs(out_dir, exist_ok=True)

    # Check if resuming from checkpoint to determine log mode
    latest_ckpt_path = os.path.join(out_dir, "latest_checkpoint.pt")
    is_resuming = os.path.exists(latest_ckpt_path)
    if is_resuming and args.init_weights is not None:
        raise ValueError(
            "Explicit --init_weights requires a fresh output directory. "
            "Use a new --out_dir for transfer initialization, or omit --init_from "
            "and --init_weights to resume the existing run."
        )

    # Setup logging - append if resuming, write if starting fresh
    log_path = os.path.join(out_dir, "log.txt")
    log_mode = "a" if is_resuming else "w"
    log_file = open(log_path, log_mode, encoding="utf-8")

    def log(message: str, print_to_console: bool = True):
        """Write message to log file and optionally print to console"""
        log_file.write(message + "\n")
        log_file.flush()
        if print_to_console:
            print(message)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Log system information
    log(f"🖥️  System Information:")
    log(f"   ├── Device: {device}")
    if torch.cuda.is_available():
        log(f"   ├── CUDA available: True")
        log(f"   ├── CUDA version: {torch.version.cuda}")
        log(f"   └── GPU: {torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else 'Unknown'}")
    else:
        log(f"   └── CUDA available: False")

    # Base dataset for indexing/groups

    base_dataset = FusionPairDataset(
        dataset_root=config['dataset']['root'],
        labels_json_path=config['dataset']['labels_json'],
        transform=None,
    )

    # Group-aware split by scene (use basename to group samples from the same image)
    val_ratio = float(config['dataset']['val_ratio'])
    split_seed = int(config['dataset'].get('split_seed', 42))
    filenames = [os.path.basename(s.ir_path) for s in base_dataset.samples]
    labels = [s.label for s in base_dataset.samples]

    # Train and validation each use their intended transforms. EVAFusion's
    # explicit train/val manifests have their own independent row numbering.
    val_labels = config['dataset'].get('val_labels_json')
    if full_run and val_labels:
        raise ValueError("All-scenes VIFB training does not use a separate validation file")
    train_dataset = build_training_dataset(config['dataset'])
    val_dataset = None if full_run else FusionPairDataset(
        dataset_root=config['dataset']['root'],
        labels_json_path=val_labels or config['dataset']['labels_json'],
        transform=build_default_transform(config['dataset']['image_size']),
    )
    val_filenames = [os.path.basename(s.ir_path) for s in val_dataset.samples] if val_labels else None
    train_idx, val_idx = scene_split_indices(
        filenames, labels, val_filenames, split_mode=split_mode, val_ratio=val_ratio, seed=split_seed,
    )
    train_set = Subset(train_dataset, train_idx.tolist())
    val_set = None if full_run else Subset(val_dataset, val_idx.tolist())

    train_size = len(train_idx)
    val_size = len(val_idx)
    val_names = val_filenames if val_filenames is not None else filenames
    train_scene_names = sorted({Path(filenames[i]).stem for i in train_idx})
    val_scene_names = sorted({Path(val_names[i]).stem for i in val_idx})
    train_scenes = len(train_scene_names)
    val_scenes = len(val_scene_names)

    # Persist split information for reproducibility verification
    split_info = {
        "split_seed": split_seed,
        "global_seed": global_seed,
        "val_ratio": val_ratio,
        "train_size": train_size,
        "val_size": val_size,
        "train_scenes": train_scenes,
        "val_scenes": val_scenes,
        "train_scene_names": train_scene_names,
        "val_scene_names": val_scene_names,
        "train_indices": train_idx.tolist() if hasattr(train_idx, 'tolist') else list(train_idx),
        "val_indices": val_idx.tolist() if hasattr(val_idx, 'tolist') else list(val_idx),
    }
    if val_labels:
        split_info["train_labels_json"] = config["dataset"]["labels_json"]
        split_info["val_labels_json"] = val_labels
    split_info_path = os.path.join(out_dir, "split_info.json")
    if not is_resuming:
        with open(split_info_path, 'w', encoding='utf-8') as f:
            json.dump(split_info, f, indent=2)

    # DataLoader performance settings
    _num_workers = int(config['training']['num_workers'])
    _pin_memory = bool(config['training'].get('pin_memory', True))
    _prefetch_factor = int(config['training'].get('prefetch_factor', 4)) if _num_workers else None
    _persistent_workers = bool(config['training'].get('persistent_workers', True)) and _num_workers > 0
    
    # Helper to create a fresh generator for reproducible data loading
    def _make_generator(offset: int = 0) -> Optional[torch.Generator]:
        if global_seed is not None:
            g = torch.Generator()
            g.manual_seed(global_seed + offset)
            return g
        return None

    # Placeholder train_loader (may be overridden by weighted sampler or curriculum sampler)
    train_loader = DataLoader(
        train_set,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=_num_workers,
        pin_memory=_pin_memory,
        persistent_workers=_persistent_workers,
        prefetch_factor=_prefetch_factor,
        worker_init_fn=_worker_init_fn,
        generator=_make_generator(0),
    )
    val_loader = None if full_run else DataLoader(
        val_set,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=_num_workers,
        pin_memory=_pin_memory,
        persistent_workers=_persistent_workers,
        prefetch_factor=_prefetch_factor,
        worker_init_fn=_worker_init_fn,
    )

    # Check if require_pretrained is set (default: True for safety in research)
    bb_cfg = config['model'].get('backbone')
    require_pretrained = True  # Default to strict mode
    if isinstance(bb_cfg, dict):
        require_pretrained = bool(bb_cfg.get('require_pretrained', True))
        pretrained_requested = bool(bb_cfg.get('pretrained', config['model'].get('pretrained', True)))
    else:
        pretrained_requested = bool(config['model'].get('pretrained', True))
    
    try:
        model = LPIFM(config)
    except Exception as e:
        error_msg = f"Failed to create model: {str(e)}"
        
        if pretrained_requested and require_pretrained:
            # Strict mode: raise error instead of silently falling back
            log(f"❌ ERROR: {error_msg}")
            log("💡 Pretrained weights were requested but failed to load.")
            log("   Options:")
            log("   1. Check network connectivity if downloading from remote")
            log("   2. Verify the model name is correct in config")
            log("   3. Set model.backbone.require_pretrained: false to allow fallback to random init")
            log("   4. Set model.backbone.pretrained: false to explicitly use random initialization")
            raise RuntimeError(
                f"{error_msg}\n"
                "Pretrained weights were requested (model.backbone.pretrained: true) but failed to load.\n"
                "Set model.backbone.require_pretrained: false to allow fallback to random initialization, "
                "or set model.backbone.pretrained: false to explicitly use random init."
            ) from e
        else:
            # Lenient mode: warn and fallback to random init
            log(f"⚠️  WARNING: {error_msg}")
            log("🔄 Falling back to random initialization (require_pretrained: false)")
            fallback_config = copy.deepcopy(config)
            try:
                fallback_config['model']['pretrained'] = False
            except Exception:
                pass
            try:
                if isinstance(fallback_config['model'].get('backbone'), dict):
                    fallback_config['model']['backbone']['pretrained'] = False
            except Exception:
                pass
            model = LPIFM(fallback_config)

    # Calculate and display model information
    input_size = (6, config['dataset']['image_size'], config['dataset']['image_size'])  # IR+VI concatenated
    bb_cfg = config['model'].get('backbone')
    bb_name_for_info = bb_cfg.get('name') if isinstance(bb_cfg, dict) else bb_cfg
    total_params, backbone_params, flops, backbone_flops = get_model_info(model, input_size, bb_name_for_info)

    model.to(device)

    # EMA setup
    ema_cfg = config['training'].get('ema', {})
    ema_enabled = bool(ema_cfg.get('enabled', False))
    ema_decay = float(ema_cfg.get('decay', 0.999))
    ema = ModelEMA(model, decay=ema_decay) if ema_enabled else None

    # Optimizer (create param groups upfront to avoid resetting scheduler during unfreeze)
    base_lr = float(config['training']['learning_rate'])
    weight_decay = float(config['training']['weight_decay'])

    # Freeze backbone initially if requested
    freeze_epochs = int(config['training'].get('freeze_backbone_epochs', 0))
    backbone_lr_factor = float(config['training'].get('backbone_lr_factor', 1.0))
    encoder_params = list(model.encoder.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith('encoder.')]
    if freeze_epochs > 0:
        for p in encoder_params:
            p.requires_grad = False
    # Build parameter groups with optional layer-wise LR decay (LLRD)
    llrd_cfg = config['training'].get('llrd', {})
    llrd_enabled = bool(llrd_cfg.get('enabled', False))
    llrd_gamma = float(llrd_cfg.get('gamma', 0.75))

    def is_no_decay_param(name: str, p: torch.nn.Parameter) -> bool:
        if p.ndim < 2:
            return True
        lname = name.lower()
        return ('bn' in lname) or ('norm' in lname) or lname.endswith('.bias')

    param_groups = []
    if llrd_enabled:
        # ResNet-style groups, deeper layers get higher LR
        layer_order = ['conv1', 'bn1', 'layer1', 'layer2', 'layer3', 'layer4']
        depth_map = {ln: i for i, ln in enumerate(layer_order, start=1)}  # conv1:1 ... layer4:6
        # Collect encoder params by layer bucket
        enc_buckets = {ln: {"decay": [], "no_decay": []} for ln in layer_order}
        for n, p in model.named_parameters():
            if not n.startswith('encoder.'):
                continue
            for ln in layer_order:
                if f'encoder.{ln}.' in n or n == f'encoder.{ln}.weight' or n == f'encoder.{ln}.bias':
                    (enc_buckets[ln]["no_decay"] if is_no_decay_param(n, p) else enc_buckets[ln]["decay"]).append(p)
                    break
        any_enc_params = any(enc_buckets[ln]["decay"] or enc_buckets[ln]["no_decay"] for ln in layer_order)
        if any_enc_params:
            # Create encoder groups from buckets
            for ln in layer_order:
                depth = depth_map[ln]
                lr_mult = backbone_lr_factor * (llrd_gamma ** (len(layer_order) - depth))
                if enc_buckets[ln]["decay"]:
                    param_groups.append({
                        "params": enc_buckets[ln]["decay"],
                        "lr": base_lr * lr_mult,
                        "weight_decay": weight_decay,
                        "group_name": f"enc_{ln}_decay"
                    })
                if enc_buckets[ln]["no_decay"]:
                    param_groups.append({
                        "params": enc_buckets[ln]["no_decay"],
                        "lr": base_lr * lr_mult,
                        "weight_decay": 0.0,
                        "group_name": f"enc_{ln}_no_decay"
                    })
        else:
            # Fallback for non-ResNet encoders: simple encoder groups
            enc_decay, enc_no_decay = [], []
            for n, p in model.named_parameters():
                if n.startswith('encoder.'):
                    (enc_no_decay if is_no_decay_param(n, p) else enc_decay).append(p)
            if enc_decay:
                param_groups.append({"params": enc_decay, "lr": base_lr * backbone_lr_factor, "weight_decay": weight_decay, "group_name": "enc_decay"})
            if enc_no_decay:
                param_groups.append({"params": enc_no_decay, "lr": base_lr * backbone_lr_factor, "weight_decay": 0.0, "group_name": "enc_no_decay"})
        # Head groups
        head_decay = []
        head_no_decay = []
        for n, p in model.named_parameters():
            if n.startswith('encoder.'):
                continue
            (head_no_decay if is_no_decay_param(n, p) else head_decay).append(p)
        if head_decay:
            param_groups.append({
                "params": head_decay,
                "lr": base_lr,
                "weight_decay": weight_decay,
                "group_name": "head_decay"
            })
        if head_no_decay:
            param_groups.append({
                "params": head_no_decay,
                "lr": base_lr,
                "weight_decay": 0.0,
                "group_name": "head_no_decay"
            })
    else:
        # Simpler two-group setup (encoder/head) with no-decay split
        enc_decay, enc_no_decay = [], []
        for n, p in model.named_parameters():
            if n.startswith('encoder.'):
                (enc_no_decay if is_no_decay_param(n, p) else enc_decay).append(p)
        head_decay, head_no_decay = [], []
        for n, p in model.named_parameters():
            if not n.startswith('encoder.'):
                (head_no_decay if is_no_decay_param(n, p) else head_decay).append(p)
        if enc_decay:
            param_groups.append({"params": enc_decay, "lr": base_lr * backbone_lr_factor, "weight_decay": weight_decay, "group_name": "enc_decay"})
        if enc_no_decay:
            param_groups.append({"params": enc_no_decay, "lr": base_lr * backbone_lr_factor, "weight_decay": 0.0, "group_name": "enc_no_decay"})
        if head_decay:
            param_groups.append({"params": head_decay, "lr": base_lr, "weight_decay": weight_decay, "group_name": "head_decay"})
        if head_no_decay:
            param_groups.append({"params": head_no_decay, "lr": base_lr, "weight_decay": 0.0, "group_name": "head_no_decay"})

    optimizer = torch.optim.AdamW(param_groups)

    # Scheduler: support plateau on val_loss
    sched_cfg = config['training'].get('scheduler', {"type": "plateau"})
    sched_type = str(sched_cfg.get('type', 'plateau')).lower()
    scheduler_summary = sched_type
    if sched_type == 'plateau':
        monitor = str(sched_cfg.get('monitor', 'val_loss')).lower()
        factor = float(sched_cfg.get('factor', 0.5))
        patience_val = int(sched_cfg.get('patience', 3))
        threshold_val = float(sched_cfg.get('threshold', 1e-3))
        cooldown_val = int(sched_cfg.get('cooldown', 1))
        min_lr_val = float(sched_cfg.get('min_lr', 1e-6))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min' if monitor == 'val_loss' else 'max',
            factor=factor,
            patience=patience_val,
            threshold=threshold_val,
            cooldown=cooldown_val,
            min_lr=min_lr_val,
            verbose=False,
        )
        scheduler_is_step = False
        scheduler_requires_metric = True
        scheduler_summary = (
            f"plateau monitor={monitor} factor={factor} patience={patience_val} "
            f"threshold={threshold_val} cooldown={cooldown_val} min_lr={min_lr_val}"
        )
    elif sched_type == 'onecycle':
        steps_per_epoch = max(1, len(train_loader))
        # Preserve LLRD/backbone factors by using each group's current LR as its max_lr
        max_lrs = [pg['lr'] for pg in optimizer.param_groups]
        pct_start = float(sched_cfg.get('pct_start', 0.1))
        div_factor = float(sched_cfg.get('div_factor', 25.0))
        final_div_factor = float(sched_cfg.get('final_div_factor', 100.0))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lrs,
            epochs=config['training']['epochs'],
            steps_per_epoch=steps_per_epoch,
            pct_start=pct_start,
            div_factor=div_factor,
            final_div_factor=final_div_factor,
            anneal_strategy=str(sched_cfg.get('anneal_strategy', 'cos')),
            three_phase=bool(sched_cfg.get('three_phase', False)),
        )
        scheduler_is_step = True
        scheduler_requires_metric = False
        scheduler_summary = (
            f"onecycle pct_start={pct_start} div_factor={div_factor} "
            f"final_div_factor={final_div_factor}"
        )
    elif sched_type in ('cosine', 'cosine_warmup'):
        # Smooth cosine decay with configurable warmup
        total_epochs = int(config['training']['epochs'])
        warmup_epochs = int(sched_cfg.get('warmup_epochs', max(1, int(0.05 * total_epochs))))
        cosine_epochs = max(1, total_epochs - warmup_epochs)
        min_lr = float(sched_cfg.get('min_lr', 1e-6))
        start_factor = float(sched_cfg.get('warmup_start_factor', 0.1))

        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=start_factor,
            total_iters=warmup_epochs,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cosine_epochs,
            eta_min=min_lr,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )
        scheduler_is_step = False
        scheduler_requires_metric = False
        scheduler_summary = (
            f"{sched_type} warmup_epochs={warmup_epochs} start_factor={start_factor} min_lr={min_lr}"
        )
    else:
        # Default to OneCycle with per-group max_lr if an unknown type is provided
        steps_per_epoch = max(1, len(train_loader))
        max_lrs = [pg['lr'] for pg in optimizer.param_groups]
        pct_start = float(sched_cfg.get('pct_start', 0.1))
        div_factor = float(sched_cfg.get('div_factor', 25.0))
        final_div_factor = float(sched_cfg.get('final_div_factor', 100.0))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lrs,
            epochs=config['training']['epochs'],
            steps_per_epoch=steps_per_epoch,
            pct_start=pct_start,
            div_factor=div_factor,
            final_div_factor=final_div_factor,
            anneal_strategy=str(sched_cfg.get('anneal_strategy', 'cos')),
            three_phase=bool(sched_cfg.get('three_phase', False)),
        )
        scheduler_is_step = True
        scheduler_requires_metric = False
        scheduler_summary = (
            f"default-onecycle pct_start={pct_start} div_factor={div_factor} "
            f"final_div_factor={final_div_factor}"
        )

    # Try to load checkpoint if it exists
    # Precedence: {out_dir}/latest_checkpoint.pt resume wins over --init_from.
    # --init_from is used only for a fresh out_dir (no latest checkpoint).
    start_epoch = 1
    completed_updates = 0
    best_checkpoint_strategy = str(config['output'].get('best_checkpoint_strategy', 'multiple')).lower()
    if best_checkpoint_strategy not in ('single', 'multiple'):
        log(f"⚠️  WARNING: Invalid best_checkpoint_strategy '{best_checkpoint_strategy}', defaulting to 'multiple'")
        best_checkpoint_strategy = 'multiple'
    if is_resuming:
        if getattr(args, "init_from", None):
            log(
                f"ℹ️  --init_from={args.init_from} ignored because resume checkpoint exists: "
                f"{latest_ckpt_path}"
            )
        log(f"🔄 Found existing checkpoint: {latest_ckpt_path}")
        try:
            # Full training checkpoints include optimizer, scheduler and RNG state.
            checkpoint = torch.load(latest_ckpt_path, map_location="cpu", weights_only=False)
            if full_run:
                if checkpoint.get("config") != config:
                    raise ValueError("Resume checkpoint has a different full-run configuration")
                completed_updates = int(checkpoint["completed_updates"])
                if not (1 <= checkpoint["epoch"] <= config["training"]["epochs"] and completed_updates > 0):
                    raise ValueError("Invalid full-run checkpoint progress")
                if "optimizer_state_dict" not in checkpoint or "scheduler_state_dict" not in checkpoint:
                    raise ValueError("Incomplete optimizer/scheduler state in full-run checkpoint")
                if ema_enabled:
                    ema.ema.load_state_dict(checkpoint["ema_state_dict"])

            # Load model state
            model.load_state_dict(checkpoint["model_state_dict"])

            # Load optimizer and scheduler states if available
            if "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if "scheduler_state_dict" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            # Load EMA if available and enabled
            if not full_run and ema_enabled:
                ema_state = checkpoint.get("ema_state_dict")
                ema.ema.load_state_dict(model.state_dict() if ema_state is None else ema_state)

            # Restore training state
            start_epoch = checkpoint.get("epoch", 0) + 1
            best_val_acc = checkpoint.get("best_val_acc", 0.0)

            # Load config from checkpoint if available, otherwise use current config
            if "config" in checkpoint:
                # Update output directory to match checkpoint location
                checkpoint_config = checkpoint["config"]
                config['output']['directory'] = out_dir

            log(f"🔄 Loaded model, optimizer, and scheduler states")

        except Exception as e:
            if full_run:
                raise RuntimeError(f"Could not resume full VIFB training from {latest_ckpt_path}") from e
            log(f"⚠️  Failed to load checkpoint: {str(e)}")
            log("🆕 Starting fresh training due to checkpoint loading error")
            start_epoch = 1
            best_val_acc = 0.0
        else:
            if not full_run:
                best_val_acc = restore_best_accuracy(checkpoint, Path(out_dir), best_checkpoint_strategy)
            log(f"📊 Resuming from epoch {checkpoint.get('epoch', 0)} (best val acc: {best_val_acc:.4f})")
    elif getattr(args, "init_from", None):
        init_path = args.init_from
        log(f"📥 Initializing model weights from --init_from: {init_path}")
        checkpoint = torch.load(init_path, map_location="cpu", weights_only=False)
        state, variant = select_weights(checkpoint, args.init_weights or "base")
        model.load_state_dict(state, strict=True)
        if ema is not None:
            ema.ema.load_state_dict(model.state_dict())
        del state, checkpoint
        start_epoch = 1
        best_val_acc = 0.0
        log(f"Loaded {variant} weights from {init_path} for a fresh optimizer and scheduler.")
    else:
        log("🆕 Starting fresh training (no checkpoint found)")
        best_val_acc = 0.0

    # Compute class weights if requested and optionally prepare weighted sampler
    train_labels = [base_dataset.samples[i].label for i in train_idx]
    from collections import Counter
    counts = Counter(train_labels)
    total = sum(counts.values()) or 1
    freq = [counts.get(c, 0) / total for c in (0, 1, 2)]
    auto_class = [1.0 / max(f, 1e-8) for f in freq]
    # normalize
    s = sum(auto_class)
    auto_class = [w * 3.0 / s for w in auto_class]

    if bool(config['training'].get('auto_class_weights', True)):
        class_weights = tuple(float(x) for x in auto_class)
    else:
        class_weights = tuple(config['training']['class_weights'])
    assert len(class_weights) == 3
    label_smoothing = float(config['training'].get('label_smoothing', 0.0))

    # Pairwise training configuration
    pw_cfg = config['training'].get('pairwise', {})
    margin_m = float(pw_cfg.get('margin_m', 1.0))
    tie_band_tau = float(pw_cfg.get('tie_band_tau', 0.3))
    pref_temperature_T = float(pw_cfg.get('pref_temperature_T', 1.0))
    margin_weight = float(pw_cfg.get('margin_weight', 0.5))
    tie_weight = float(pw_cfg.get('tie_weight', 1.0))

    # Inference configuration
    inf_cfg = config.get('inference', {})
    tie_threshold_t = float(inf_cfg.get('tie_threshold_t', tie_band_tau))
    calibration_temperature_Tcal = float(inf_cfg.get('calibration_temperature_Tcal', 1.0))

    # Output configuration - checkpoint saving strategy

    # Sampler selection (unified): shuffle | weighted | curriculum
    sampler_cfg = config['training'].get('sampler', {})
    sampler_type = str(sampler_cfg.get('type', '')).lower()
    # Backward-compat fallback to old flags if sampler.type is absent
    if not sampler_type:
        old_cur = bool(config['training'].get('curriculum', {}).get('enabled', False))
        old_w = bool(config['training'].get('use_weighted_sampler', False))
        sampler_type = 'curriculum' if old_cur else ('weighted' if old_w else 'shuffle')

    sampler_summary = f"type={sampler_type}"
    weighted_warmup_epochs = int(sampler_cfg.get('weighted', {}).get('warmup_epochs', config['training'].get('sampler_warmup_epochs', 20)))

    # Weighted sampler
    if sampler_type == 'weighted':
        class_counts = [counts.get(c, 0) for c in (0, 1, 2)]
        class_weights_sampler = [total / c if c > 0 else 0.0 for c in class_counts]
        sample_weights = [class_weights_sampler[label] for label in train_labels]
        sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(
            train_set,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            sampler=sampler,
            num_workers=_num_workers,
            pin_memory=_pin_memory,
            persistent_workers=_persistent_workers,
            prefetch_factor=_prefetch_factor,
            worker_init_fn=_worker_init_fn,
            generator=_make_generator(1),
        )
        # When using a balanced sampler, avoid additional class weighting; keep smoothing per config
        class_weights = (1.0, 1.0, 1.0)
        sampler_summary += f", warmup_epochs={weighted_warmup_epochs}"

    # Curriculum sampler
    buckets_subset = None  # type: ignore
    _mix_for_epoch = None  # type: ignore
    if sampler_type == 'curriculum':
        cur_cfg = sampler_cfg.get('curriculum', config['training'].get('curriculum', {}))
        # Read method ranking and thresholds
        method_ranking = list(config.get('dataset', {}).get('method_ranking', []))
        method_to_rank = {m: i for i, m in enumerate(method_ranking)}
        if full_run:
            observed = {_extract_method_name(s.a_path) for s in base_dataset.samples}
            if (len(base_dataset) != 13125 or train_scenes != 21 or len(method_ranking) != 25
                    or len(observed) != 25 or set(method_to_rank) != observed):
                raise ValueError("Full VIFB requires 21 scenes, 25 ranked methods and 13,125 training rows")
        bin_cfg = cur_cfg.get('binning', {})
        large_min = int(bin_cfg.get('large_min_rank_diff', 8))
        medium_min = int(bin_cfg.get('medium_min_rank_diff', 4))

        # Validate thresholds to prevent misconfiguration
        if large_min < medium_min:
            raise ValueError(
                f"Invalid curriculum binning thresholds: large_min_rank_diff ({large_min}) must be >= medium_min_rank_diff ({medium_min})."
            )

        # Bucket BASE indices by difficulty
        train_base_indices = train_idx.tolist() if hasattr(train_idx, 'tolist') else list(train_idx)
        buckets_base = _bucket_indices_by_rank_diff(
            base_dataset,
            train_base_indices,
            method_to_rank,
            large_min=large_min,
            medium_min=medium_min,
        )

        # Map BASE indices to SUBSET positions for the current train_set
        base_to_subset = {bi: si for si, bi in enumerate(train_base_indices)}
        buckets_subset = {k: [base_to_subset[i] for i in v if i in base_to_subset] for k, v in buckets_base.items()}

        # Curriculum schedule helper
        def _mix_for_epoch(ep: int) -> Dict[str, float]:
            sched = cur_cfg.get('schedule', {}).get('phases', [])
            for phase in sched:
                ep_range = phase.get('epochs', [1, -1])
                start, end = int(ep_range[0]), int(ep_range[1])
                if (start <= ep) and (end == -1 or ep <= end):
                    mix = phase.get('mix', {})
                    return {
                        'large': float(mix.get('large', 0.0)),
                        'medium': float(mix.get('medium', 0.0)),
                        'small': float(mix.get('small', 0.0)),
                    }
            # Fallback: keep balanced
            return {'large': 0.34, 'medium': 0.33, 'small': 0.33}

        # Build initial epoch sampler/loader
        init_mix = _mix_for_epoch(start_epoch)
        # Use global seed if available for reproducibility, otherwise use a fixed offset
        _base_seed = global_seed if global_seed is not None else 0
        epoch_indices = _build_epoch_indices_from_buckets(
            buckets_subset=buckets_subset,
            batch_size=config['training']['batch_size'],
            mix=init_mix,
            epoch_seed=_base_seed + start_epoch,
        )
        train_loader = DataLoader(
            train_set,
            batch_sampler=_ListBatchSampler(epoch_indices, config['training']['batch_size'], drop_last=False),
            num_workers=_num_workers,
            pin_memory=_pin_memory,
            persistent_workers=_persistent_workers,
            prefetch_factor=_prefetch_factor,
            worker_init_fn=_worker_init_fn,
            generator=_make_generator(2),
        )
        sampler_summary += f", bins(large≥{large_min}, medium≥{medium_min})"

    es_cfg = config['training'].get('early_stopping', {})
    swa_cfg = config['training'].get('swa', {})
    swa_enabled = bool(swa_cfg.get('enabled', False))
    swa_start = int(swa_cfg.get('start_epoch', max(1, int(0.9 * config['training']['epochs']))))
    swa_anneal_epochs = int(swa_cfg.get('anneal_epochs', 10))

    start_time = time.time()

    # Log initial setup information
    log("=" * 70)
    if is_resuming:
        log("🔄 LPIFM Training Session Resumed")
        log(f"📅 Resume time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")
    else:
        log("🚀 LPIFM Training Session Started")
        log(f"📅 Start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")
    log("=" * 70)
    log(f"📊 Dataset: {len(base_dataset)} samples ({train_size} train, {val_size} val)")
    log(f"   ├── Root: {config['dataset']['root']}")
    log(f"   ├── Labels: {config['dataset']['labels_json']}")
    log(f"   ├── Image size: {config['dataset']['image_size']}x{config['dataset']['image_size']}")
    log(f"   ├── Validation ratio: {config['dataset']['val_ratio']}")
    log(f"   ├── Split seed: {split_seed}")
    log(f"   ├── Training seed: {global_seed if global_seed is not None else 'None (non-deterministic)'}")
    if train_dataset.joint_transform is not None:
        aug_section = config['dataset']['augment']
        rrc_cfg = aug_section.get('random_resized_crop', {}) if aug_section else {}
        affine_cfg = aug_section.get('affine', {}) if aug_section else {}
        blur_cfg = aug_section.get('blur', {}) if aug_section else {}
        bc_cfg = aug_section.get('brightness_contrast', {}) if aug_section else {}
        noise_cfg = aug_section.get('noise', {}) if aug_section else {}
        log("   └── Augmentations:")
        log(f"       ├── Random resized crop scale: {rrc_cfg.get('scale')} ratio: {rrc_cfg.get('ratio')}")
        log(f"       ├── Horizontal flip prob: {aug_section.get('hflip_prob')}")
        log(f"       ├── Affine degrees: {affine_cfg.get('degrees')} translate: {affine_cfg.get('translate_frac')} scale: {affine_cfg.get('scale')} shear: {affine_cfg.get('shear')}")
        log(f"       ├── Blur prob: {blur_cfg.get('prob')} sigma: {blur_cfg.get('sigma')}")
        log(f"       ├── Brightness/contrast prob: {bc_cfg.get('prob')} brightness: {bc_cfg.get('brightness')} contrast: {bc_cfg.get('contrast')}")
        log(f"       ├── Gray prob: {aug_section.get('gray_prob')}")
        log(f"       └── Noise prob: {noise_cfg.get('prob')} std: {noise_cfg.get('std')}")
    else:
        log(f"   └── Augmentations: disabled")
    log(f"📁 Scenes: {train_scenes} train, {val_scenes} val")
    log(f"🧪 Val scenes: {', '.join(val_scene_names)}")

    log(f"🔧 Model Architecture:")
    bb_cfg = config['model'].get('backbone')
    bb_name = bb_cfg.get('name') if isinstance(bb_cfg, dict) else bb_cfg
    bb_pretrained = (bb_cfg.get('pretrained') if isinstance(bb_cfg, dict) else config['model'].get('pretrained', True))
    bb_params = bb_cfg.get('params', {}) if isinstance(bb_cfg, dict) else {}
    bb_model_name = bb_params.get('model_name', None) if bb_name == 'timm' else None
    tp_cfg = config['model'].get('triple_perception', {})
    embed_dim_log = tp_cfg.get('embed_dim', config['model'].get('embed_dim'))
    # Display backbone name: for timm, show model_name; otherwise show backbone name
    bb_require_pretrained = bb_cfg.get('require_pretrained', True) if isinstance(bb_cfg, dict) else True
    if bb_model_name:
        log(f"   ├── Backbone: {bb_model_name} ({'pretrained' if bb_pretrained else 'random'}, require_pretrained={bb_require_pretrained})")
    else:
        log(f"   ├── Backbone: {bb_name} ({'pretrained' if bb_pretrained else 'random'}, require_pretrained={bb_require_pretrained})")
    log(f"   ├── Embedding dimension: {embed_dim_log}")
    log(f"   ├── Triple perception depth: {tp_cfg.get('depth')}")
    log(f"   └── Triple perception dropout: {tp_cfg.get('dropout')}")

    log(f"⚙️  Training Configuration:")
    log(f"   ├── Batch size: {config['training']['batch_size']}")
    log(f"   ├── Epochs: {config['training']['epochs']}")
    log(f"   ├── Learning rate: {config['training']['learning_rate']}")
    log(f"   ├── Weight decay: {config['training']['weight_decay']}")
    log(f"   ├── Workers: {config['training']['num_workers']}")
    log(f"   ├── Auto class weights: {bool(config['training'].get('auto_class_weights', False))}")
    log(f"   ├── Class weights: {class_weights}")
    log(f"   ├── Label smoothing: {label_smoothing}")
    log(f"   ├── Grad clip norm: {config['training'].get('grad_clip_norm', 0.0)}")
    log(f"   ├── Freeze backbone epochs: {freeze_epochs}")
    log(f"   ├── Backbone LR factor: {backbone_lr_factor}")
    log(f"   ├── LLRD: enabled={llrd_enabled}, gamma={llrd_gamma}")
    log(f"   ├── Sampler: {sampler_summary}")
    log(f"   ├── EMA: enabled={ema_enabled}, decay={ema_decay}")
    log(f"   ├── SWA: enabled={swa_enabled}, start={swa_start}, anneal={swa_anneal_epochs}")
    log(f"   ├── Pairwise:")
    log(f"   │   ├── Margin m: {margin_m}")
    log(f"   │   ├── Tie band τ: {tie_band_tau}")
    log(f"   │   ├── Preference temperature T: {pref_temperature_T}")
    log(f"   │   ├── Margin weight: {margin_weight}")
    log(f"   │   └── Tie weight: {tie_weight}")
    log(f"   ├── Early stopping: enabled={bool(es_cfg.get('enabled', False))}, monitor={es_cfg.get('monitor', 'val_loss')}, patience={es_cfg.get('patience', 10)}, min_delta={es_cfg.get('min_delta', 0.0)}")
    log(f"   └── Scheduler: {scheduler_summary}")

    log(f"🧮 Inference Configuration:")
    log(f"   ├── Tie threshold t: {tie_threshold_t}")
    log(f"   └── Calibration temperature Tcal: {calibration_temperature_Tcal}")

    log(f"🎯 Model Components:")
    bb_section = config['model'].get('backbone')
    if isinstance(bb_section, dict):
        conv_cfg = config['model'].get('conv_project', bb_section.get('conv_project', {}))
    else:
        conv_cfg = config['model'].get('conv_project', {})
    
    # ConvProject details
    conv_layers = conv_cfg.get('num_layers', 2)
    conv_hidden = conv_cfg.get('hidden_channels', 16)
    conv_act = conv_cfg.get('activation', 'relu')
    conv_bn = conv_cfg.get('use_bn', True)
    conv_drop = conv_cfg.get('dropout', 0.0)
    conv_dw = conv_cfg.get('depthwise', False)
    log(f"   ├── Conv Projector: {conv_cfg.get('in_channels')}→{conv_cfg.get('out_channels')} k={conv_cfg.get('kernel_size', 'N/A')} s={conv_cfg.get('stride', 'N/A')} p={conv_cfg.get('padding', 'N/A')}")
    log(f"   │   └── Complexity: layers={conv_layers}, hidden={conv_hidden}, act={conv_act}, bn={conv_bn}, dropout={conv_drop}, depthwise={conv_dw}")
    
    # Heads details
    heads_cfg = config['model'].get('heads', {})
    if heads_cfg:
        default_head = heads_cfg.get('default', heads_cfg)
        head_layers = default_head.get('num_layers', 1)
        head_ratio = default_head.get('hidden_ratio', 1.0)
        head_drop = default_head.get('dropout', 0.0)
        head_act = default_head.get('activation', 'relu')
        head_bn = default_head.get('use_bn', False)
        log(f"   ├── Heads: layers={head_layers}, hidden_ratio={head_ratio}, dropout={head_drop}, act={head_act}, bn={head_bn}")
    
    # Score Head details
    score_cfg = config['model'].get('score_head', {})
    if score_cfg:
        score_layers = score_cfg.get('num_layers', 2)
        score_ratio = score_cfg.get('hidden_ratio', 1.0)
        score_drop = score_cfg.get('dropout', 0.0)
        score_act = score_cfg.get('activation', 'relu')
        score_bn = score_cfg.get('use_bn', False)
        score_final_act = score_cfg.get('final_activation', False)
        log(f"   ├── Score Head: layers={score_layers}, hidden_ratio={score_ratio}, dropout={score_drop}, act={score_act}, bn={score_bn}, final_act={score_final_act}")
    
    log(f"   └── Triple Perception: heads={tp_cfg.get('num_heads')}, tokens={tp_cfg.get('num_tokens')}, mlp_ratio={tp_cfg.get('mlp_ratio')}, dropout={tp_cfg.get('dropout')}")

    log(f"💾 Output Configuration:")
    log(f"   ├── Directory: {os.path.abspath(out_dir)}")
    log(f"   ├── Use timestamp: {config['output']['use_timestamp']}")
    if full_run:
        log("   └── Fixed terminal checkpoint (epoch 60)")
    else:
        log(f"   └── Best checkpoint strategy: {best_checkpoint_strategy}")

    log(f"📈 Model Statistics:")
    log(f"   ├── Total Parameters: {total_params}")
    log(f"   ├── Backbone Parameters: {backbone_params}")
    log(f"   ├── Total FLOPs: {flops}")
    log(f"   └── Backbone FLOPs: {backbone_flops}")
    log("-" * 70)

    # Write CSV header for epoch logs (only if starting fresh, not resuming)
    if not is_resuming:
        log("Epoch,Train_Loss,Train_Acc,Val_Loss,Val_Acc,A_Better,B_Better,Tie,LR,Time_m,ETA_m", print_to_console=False)

    # Initialize tracking lists for plotting
    train_losses: List[float] = []
    train_accs: List[float] = []
    val_losses: List[float] = []
    val_accs: List[float] = []
    epochs_list: List[int] = []
    plot_path = os.path.join(out_dir, "training_curves.png")

    # Load previous metrics if resuming
    if is_resuming:
        try:
            # Try to parse previous CSV logs to restore metrics
            csv_lines = []
            with open(log_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if ',' in line and not line.startswith('Epoch') and line.strip():
                        csv_lines.append(line.strip())
            
            for line in csv_lines:
                parts = line.split(',')
                if len(parts) >= 4:
                    try:
                        ep = int(parts[0])
                        tr_loss = float(parts[1])
                        if len(parts) >= 11:  # New format with Train_Acc
                            tr_acc = float(parts[2])
                            vl_loss = float(parts[3])
                            vl_acc = float(parts[4])
                        else:  # Old format without Train_Acc
                            tr_acc = 0.0  # Unknown for previous epochs
                            vl_loss = float(parts[2])
                            vl_acc = float(parts[3])
                        
                        if ep < start_epoch:
                            epochs_list.append(ep)
                            train_losses.append(tr_loss)
                            train_accs.append(tr_acc)
                            val_losses.append(vl_loss)
                            val_accs.append(vl_acc)
                    except (ValueError, IndexError):
                        continue
        except Exception:
            pass

    if start_epoch - 1 > stop_epoch:
        raise ValueError(f"Existing checkpoint is past requested endpoint {stop_epoch}; choose a fresh run directory")
    epoch_pbar = tqdm(range(start_epoch, stop_epoch + 1), desc="Epochs", position=0)

    # SWA setup
    swa_model = None
    swa_scheduler = None
    if freeze_epochs and start_epoch > freeze_epochs:
        for param in encoder_params:
            param.requires_grad = True
    if is_resuming and start_epoch > 1 and swa_enabled:
        previous_epoch = start_epoch - 1
        if full_run and previous_epoch >= swa_start and not checkpoint.get("swa_state_dict"):
            raise ValueError("Missing SWA weights for the resumed full run")
        if checkpoint.get("swa_state_dict") is not None:
            # Older holdout checkpoints stored SWA weights without the sample count.
            old_swa = checkpoint.get("config", {}).get("training", {}).get("swa", {})
            first_epoch = int(old_swa.get("start_epoch", swa_start))
            count = int(checkpoint.get("swa_n_averaged", max(0, previous_epoch - first_epoch + 1)))
            if count:
                swa_model = AveragedModel(model)
                swa_model.module.load_state_dict(checkpoint["swa_state_dict"])
                swa_model.n_averaged.fill_(count)
    if full_run and is_resuming:
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        del checkpoint
    for epoch in epoch_pbar:
        # If curriculum sampler is selected, rebuild the train loader for this epoch according to schedule
        if sampler_type == 'curriculum' and buckets_subset is not None and _mix_for_epoch is not None:
            mix = _mix_for_epoch(epoch)
            # Use global seed for reproducible per-epoch shuffling
            _base_seed = global_seed if global_seed is not None else 0
            epoch_indices = _build_epoch_indices_from_buckets(
                buckets_subset=buckets_subset,
                batch_size=config['training']['batch_size'],
                mix=mix,
                epoch_seed=_base_seed + epoch,
            )
            train_loader = DataLoader(
                train_set,
                batch_sampler=_ListBatchSampler(epoch_indices, config['training']['batch_size'], drop_last=False),
                num_workers=_num_workers,
                pin_memory=_pin_memory,
                persistent_workers=_persistent_workers,
                prefetch_factor=_prefetch_factor,
                worker_init_fn=_worker_init_fn,
                generator=_make_generator(epoch),
            )
        model.train()
        epoch_loss = 0.0
        seen = 0
        # Inline train accuracy accumulators
        train_total = 0
        train_correct = 0
        train_per_total = [0, 0, 0]
        train_per_correct = [0, 0, 0]

        updates_before_epoch = completed_updates
        # Training loop with progress bar
        train_pbar = tqdm(train_loader, desc=f"Train Epoch {epoch}", leave=False, position=1)
        for batch in train_pbar:
            ir = batch["ir"].to(device, non_blocking=True)
            vi = batch["vi"].to(device, non_blocking=True)
            a = batch["a"].to(device, non_blocking=True)
            b = batch["b"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            d = model(ir, vi, a, b)
            loss = compute_loss(
                d,
                labels,
                margin_m=margin_m,
                tie_band_tau=tie_band_tau,
                pref_temperature_T=pref_temperature_T,
                margin_weight=margin_weight,
                tie_weight=tie_weight,
                class_weights=class_weights,
            )
            # Backward then gradient clipping
            loss.backward()
            clip_norm = float(config['training'].get('grad_clip_norm', 0.0))
            if clip_norm and clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            optimizer.step()
            completed_updates += 1
            if ema_enabled:
                ema.update(model)
            if scheduler_is_step:
                scheduler.step()

            bs = labels.size(0)
            epoch_loss += loss.item() * bs
            seen += bs

            # Inline train accuracy using current batch predictions
            if d.dim() == 2 and d.size(1) == 1:
                d_flat = d.detach().squeeze(1)
            else:
                d_flat = d.detach().view(d.size(0), -1)[:, 0]
            d_cal = d_flat / max(1e-8, float(calibration_temperature_Tcal))
            t = float(tie_threshold_t)
            preds = torch.full_like(labels, 2)
            preds = torch.where(d_cal > t, torch.tensor(0, device=labels.device, dtype=labels.dtype), preds)
            preds = torch.where(d_cal < -t, torch.tensor(1, device=labels.device, dtype=labels.dtype), preds)

            train_total += labels.size(0)
            train_correct += (preds == labels).sum().item()
            for c in (0, 1, 2):
                mask = labels == c
                train_per_total[c] += mask.sum().item()
                train_per_correct[c] += ((preds == c) & mask).sum().item()

            # Update progress bar with current loss
            train_pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # For non-step-per-batch schedulers that don't need a metric, step after each epoch
        # (Plateau will be stepped below with the validation metric.)
        train_loss = epoch_loss / max(1, seen)
        train_acc = train_correct / max(1, train_total)
        train_acc_a = train_per_correct[0] / max(1, train_per_total[0]) if train_per_total[0] > 0 else 0.0
        train_acc_b = train_per_correct[1] / max(1, train_per_total[1]) if train_per_total[1] > 0 else 0.0
        train_acc_tie = train_per_correct[2] / max(1, train_per_total[2]) if train_per_total[2] > 0 else 0.0

        # Validation (use EMA weights if enabled)
        val_loss = val_acc = acc_a = acc_b = acc_tie = None
        if val_loader is not None:
            model_for_eval = ema.ema if ema_enabled else model
            val_loss, val_acc, (acc_a, acc_b, acc_tie) = evaluate(
                model_for_eval,
                val_loader,
                device,
                margin_m=margin_m,
                tie_band_tau=tie_band_tau,
                pref_temperature_T=pref_temperature_T,
                margin_weight=margin_weight,
                tie_weight=tie_weight,
                class_weights=class_weights,
                tie_threshold_t=tie_threshold_t,
                calibration_temperature_Tcal=calibration_temperature_Tcal,
            )

        # Calculate elapsed time and ETA
        elapsed = time.time() - start_time
        epochs_done = epoch
        epochs_left = stop_epoch - epoch
        time_per_epoch = elapsed / epochs_done
        eta = time_per_epoch * epochs_left

        # Log epoch results
        log(f"\n📈 Epoch {epoch:2d}/{config['training']['epochs']} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        if full_run:
            log(f"   ├── Updates: {completed_updates - updates_before_epoch} this epoch, {completed_updates} total")
        else:
            log(f"   ├── Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            log(f"   ├── Val   - A better: {acc_a:.4f} | B better: {acc_b:.4f} | Tie: {acc_tie:.4f}")
        log(f"   ├── Train - A better: {train_acc_a:.4f} | B better: {train_acc_b:.4f} | Tie: {train_acc_tie:.4f}")
        # Derive LR info from optimizer param groups by group_name
        enc_lrs = [pg['lr'] for pg in optimizer.param_groups if str(pg.get('group_name', '')).startswith('enc_')]
        head_lrs = [pg['lr'] for pg in optimizer.param_groups if str(pg.get('group_name', '')).startswith('head_')]

        def _format_lr_list(lrs: list[float]) -> str:
            if not lrs:
                return "N/A"
            lr_min = min(lrs)
            lr_max = max(lrs)
            return f"{lr_min:.6f}" if abs(lr_max - lr_min) < 1e-12 else f"[{lr_min:.6f}…{lr_max:.6f}]"

        log(f"   ├── LR: enc={_format_lr_list(enc_lrs)} | head={_format_lr_list(head_lrs)}")
        log(f"   └── Time: {elapsed/60:.1f}m | ETA: {eta/60:.1f}m")

        # Scheduler step
        if not scheduler_is_step:
            if scheduler_requires_metric:
                scheduler.step(val_loss if monitor == 'val_loss' else val_acc)
            else:
                scheduler.step()

        # Track metrics for plotting
        epochs_list.append(epoch)
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        if not full_run:
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            plot_training_curves(epochs_list, train_losses, val_losses, train_accs, val_accs, plot_path)

        # Log to CSV format (no console output)
        # CSV uses a single LR value; prefer head LR if available, otherwise max encoder LR
        if head_lrs:
            lr_csv = max(head_lrs)
        elif enc_lrs:
            lr_csv = max(enc_lrs)
        else:
            lr_csv = optimizer.param_groups[0]['lr']
        validation_csv = ",".join("" if value is None else f"{value:.6f}" for value in
                                  (val_loss, val_acc, acc_a, acc_b, acc_tie))
        log(f"{epoch},{train_loss:.6f},{train_acc:.6f},{validation_csv},{lr_csv:.8f},{elapsed/60:.2f},{eta/60:.2f}",
            print_to_console=False)

        if full_run:
            epoch_pbar.set_postfix({"train_acc": f"{train_acc:.4f}", "updates": completed_updates})
        else:
            epoch_pbar.set_postfix({"val_acc": f"{val_acc:.4f}", "best": f"{best_val_acc:.4f}"})

        # Unfreeze encoder after freeze_epochs without resetting optimizer/scheduler
        if freeze_epochs > 0 and epoch == freeze_epochs:
            for p in encoder_params:
                p.requires_grad = True

        # Switch off weighted sampler after warmup epochs
        if sampler_type == 'weighted' and epoch == weighted_warmup_epochs:
            train_loader = DataLoader(
                train_set,
                batch_size=config['training']['batch_size'],
                shuffle=True,
                num_workers=_num_workers,
                pin_memory=_pin_memory,
                persistent_workers=_persistent_workers,
                prefetch_factor=_prefetch_factor,
                worker_init_fn=_worker_init_fn,
                generator=_make_generator(epoch),
            )

        # Early stopping logic
        es_enabled = bool(es_cfg.get('enabled', False))
        es_monitor = str(es_cfg.get('monitor', 'val_loss'))
        es_patience = int(es_cfg.get('patience', 10))
        es_min_delta = float(es_cfg.get('min_delta', 0.0))

        if es_enabled:
            # Initialize on first use
            if 'es_best' not in locals():
                es_best = float('inf') if es_monitor == 'val_loss' else -float('inf')
                es_wait = 0

            metric = val_loss if es_monitor == 'val_loss' else val_acc
            improved = (metric < es_best - es_min_delta) if es_monitor == 'val_loss' else (metric > es_best + es_min_delta)
            if improved:
                es_best = metric
                es_wait = 0
            else:
                es_wait += 1
            if es_wait >= es_patience:
                log("⏹️  Early stopping triggered")
                break

        # SWA updates
        if swa_enabled and epoch >= swa_start:
            if swa_model is None:
                swa_model = AveragedModel(model)
            swa_model.update_parameters(model)
            if swa_scheduler is None and scheduler_is_step:
                # Switch to SWA LR scheduler once at start
                swa_scheduler = SWALR(optimizer, swa_lr=float(base_lr * 0.1), anneal_epochs=swa_anneal_epochs)
            if swa_scheduler is not None:
                swa_scheduler.step()

        # Save latest checkpoint
        weight_states = {"model_state_dict": model.state_dict()}
        if ema is not None:
            weight_states["ema_state_dict"] = ema.ema.state_dict()
        if swa_model is not None:
            weight_states["swa_state_dict"] = swa_model.module.state_dict()
            weight_states["swa_n_averaged"] = int(swa_model.n_averaged.item())
        full_state = {}
        if full_run:
            # Keep the private resume checkpoint readable by the weights-only release exporter.
            rng_name, rng_keys, rng_position, has_gauss, cached_gaussian = np.random.get_state()
            full_state = {
                "completed_updates": completed_updates,
                "python_rng": random.getstate(),
                "numpy_rng": (rng_name, rng_keys.tolist(), rng_position, has_gauss, cached_gaussian),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            }
        state = {
            **full_state,
            "epoch": epoch,
            **weight_states,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_acc": val_acc,
            "best_val_acc": best_val_acc,
            "config": config
        }
        best_val_acc = save_epoch_checkpoints(state, Path(out_dir), best_checkpoint_strategy, log)
        del state

    # Final summary
    total_time = time.time() - start_time
    log("\n" + "="*70)
    log("🎉 Training completed!")
    log(f"⏱️  Total time: {total_time/60:.1f}m")
    if not full_run:
        log(f"🏆 Best validation accuracy: {best_val_acc:.4f}")
        if best_checkpoint_strategy == 'single':
            log(f"🏆 Best checkpoint: best_checkpoint.pt")
        else:
            log(f"🏆 Best checkpoint: best_epoch*_acc{best_val_acc:.4f}.pt")
    log(f"💾 Latest checkpoint: latest_checkpoint.pt")
    log(f"📝 Training log: log.txt")
    log(f"⚙️  Config file: {args.config}")
    log("="*70)

    # If SWA used, update BN stats and evaluate final SWA model
    if swa_model is not None and val_loader is not None and stop_epoch == planned_epochs:
        log("🔁 Updating BatchNorm statistics for SWA model...")
        # Use our custom BN updater that handles dict batches
        model_for_bn = swa_model if hasattr(swa_model, 'module') else swa_model
        update_bn_lpifm(train_loader, model_for_bn, device=device)
        final_loss, final_acc, _ = evaluate(
            model_for_bn,
            val_loader,
            device,
            margin_m=margin_m,
            tie_band_tau=tie_band_tau,
            pref_temperature_T=pref_temperature_T,
            margin_weight=margin_weight,
            tie_weight=tie_weight,
            class_weights=class_weights,
            tie_threshold_t=tie_threshold_t,
            calibration_temperature_Tcal=calibration_temperature_Tcal,
        )
        log(f"🏁 SWA Validation - Loss: {final_loss:.4f} | Acc: {final_acc:.4f}")

    # Close log file
    log_file.close()


if __name__ == "__main__":
    main()


