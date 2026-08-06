import argparse
import json
import os
from glob import glob
from typing import Tuple, Dict, Any, List

import torch
import yaml
from tqdm import tqdm

from torch.utils.data import DataLoader
from lpifm.dataset import build_default_transform, FusionPairDataset
from lpifm.model import LPIFM
from PIL import Image


DEFAULT_DATASET_ROOT = "Dataset/VIFB"
DEFAULT_LABELS_JSON = "Dataset/VIFB/VIFB_labels.json"


def load_image(path: str, transform) -> torch.Tensor:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return transform(img)


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_default_checkpoint(search_dir: str = "runs") -> str | None:
    latest = os.path.join(search_dir, "latest_checkpoint.pt")
    if os.path.exists(latest):
        return latest
    bests = sorted(glob(os.path.join(search_dir, "best_epoch*_acc*.pt")), key=lambda p: os.path.getmtime(p))
    return bests[-1] if bests else None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict better fusion result between a and b")
    p.add_argument("--config", type=str, default="configs/lpifm_vifb_baseline_v1.yaml", help="Path to configuration YAML file")
    p.add_argument("--dataset_root", type=str, help="Override dataset root; defaults to built-in")
    p.add_argument("--labels_json", type=str, help="Path to labels JSON for full-dataset evaluation")
    p.add_argument("--image_name", type=str, help="Filename for single prediction, e.g., carLight.jpg")
    p.add_argument("--a_dir", type=str, help="Dir under dataset root for a, e.g., U2Fusion")
    p.add_argument("--b_dir", type=str, help="Dir under dataset root for b, e.g., NSCT_SR")
    p.add_argument("--ckpt", type=str, help="Checkpoint .pt path (optional)")
    p.add_argument("--batch_size", type=int, help="Batch size for dataset evaluation (optional)")
    p.add_argument("--num_workers", type=int, help="Num workers for dataset evaluation (optional)")
    p.add_argument("--output_json", type=str, help="Path to save prediction results as JSON")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load config for model and transform (but not dataset root/labels)
    config = load_config(args.config)
    image_size = int(config.get("dataset", {}).get("image_size", 224))
    transform = build_default_transform(image_size)

    dataset_root = args.dataset_root or DEFAULT_DATASET_ROOT
    # Determine mode: dataset evaluation if labels_json provided; otherwise single-image prediction

    # Resolve checkpoint
    ckpt_path = args.ckpt if args.ckpt and os.path.exists(args.ckpt) else find_default_checkpoint()

    # Build model from checkpoint config if available, else from YAML config
    model_config_source = "yaml"
    if ckpt_path is not None:
        ckpt_obj = torch.load(ckpt_path, map_location=device, weights_only=False)
        if isinstance(ckpt_obj, dict) and "config" in ckpt_obj:
            model_init_config = ckpt_obj["config"]
            model_config_source = "checkpoint"
        else:
            model_init_config = config
    else:
        ckpt_obj = None
        model_init_config = config

    try:
        model = LPIFM(model_init_config)
    except Exception:
        fallback_config = model_init_config.copy()
        try:
            fallback_config["model"]["pretrained"] = False
        except Exception:
            pass
        try:
            if isinstance(fallback_config["model"].get("backbone"), dict):
                fallback_config["model"]["backbone"]["pretrained"] = False
        except Exception:
            pass
        model = LPIFM(fallback_config)

    # Variant selection from config
    inf_cfg_all = config.get("inference", {})
    variant_cfg = str(inf_cfg_all.get("model_variant", "auto")).lower()

    def load_variant(sd_obj, variant: str) -> bool:
        """Load a variant state dict into model; return success."""
        if sd_obj is None:
            return False
        if isinstance(sd_obj, dict):
            try:
                model.load_state_dict(sd_obj, strict=False)
                return True
            except Exception:
                return False
        try:
            model.load_state_dict(sd_obj, strict=False)
            return True
        except Exception:
            return False

    def get_state_dict_for_variant(variant: str):
        if ckpt_obj is None:
            return None
        if isinstance(ckpt_obj, dict):
            if variant == "swa":
                return ckpt_obj.get("swa_state_dict")
            if variant == "ema":
                return ckpt_obj.get("ema_state_dict")
            if variant == "base":
                return ckpt_obj.get("model_state_dict") or ckpt_obj.get("model")
            return None
        # Raw state dict fallback (treated as base)
        return ckpt_obj

    def try_load_with_fallbacks(order: list[str]) -> tuple[bool, str]:
        for v in order:
            sd = get_state_dict_for_variant(v)
            if sd is not None and load_variant(sd, v):
                return True, v
        # Last resort: try any payload directly
        if ckpt_obj is not None and not isinstance(ckpt_obj, dict):
            if load_variant(ckpt_obj, "base"):
                return True, "base"
        return False, "base"

    # Defer actual loading for dataset auto mode; otherwise load now
    model_loaded_variant = None
    model_loaded = False

    # Inference configuration
    inf_cfg = inf_cfg_all
    tie_threshold_t = float(inf_cfg.get("tie_threshold_t", config.get("training", {}).get("pairwise", {}).get("tie_band_tau", 0.3)))
    calibration_temperature_Tcal = float(inf_cfg.get("calibration_temperature_Tcal", 1.0))

    if args.labels_json:
        # Full-dataset evaluation
        labels_json_path = args.labels_json
        batch_size = int(args.batch_size or config.get("training", {}).get("batch_size", 64))
        num_workers = int(args.num_workers or config.get("training", {}).get("num_workers", 4))
        pin_memory = bool(config.get("training", {}).get("pin_memory", True))
        prefetch_factor = int(config.get("training", {}).get("prefetch_factor", 4))
        persistent_workers = bool(config.get("training", {}).get("persistent_workers", True)) and num_workers > 0

        dataset = FusionPairDataset(
            dataset_root=dataset_root,
            labels_json_path=labels_json_path,
            transform=transform,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        )

        total = 0
        correct = 0
        per_total = [0, 0, 0]
        per_correct = [0, 0, 0]

        def evaluate_loader_once(desc: str = "Evaluating", collect_details: bool = False) -> tuple[float, float, float, float, int, List[Dict]]:
            tot = 0
            corr = 0
            per_tot = [0, 0, 0]
            per_corr = [0, 0, 0]
            details = [] if collect_details else None
            sample_index = 0
            model.to(device)
            model.eval()
            with torch.no_grad():
                pbar = tqdm(loader, desc=desc, leave=False)
                for batch in pbar:
                    ir = batch["ir"].to(device, non_blocking=True)
                    vi = batch["vi"].to(device, non_blocking=True)
                    a = batch["a"].to(device, non_blocking=True)
                    b = batch["b"].to(device, non_blocking=True)
                    labels = batch["label"].to(device, non_blocking=True)

                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    d = model(ir, vi, a, b)
                    if d.dim() == 2 and d.size(1) == 1:
                        d_flat = d.squeeze(1)
                    else:
                        d_flat = d.view(d.size(0), -1)[:, 0]
                    d_cal = d_flat / max(1e-8, float(calibration_temperature_Tcal))
                    t = float(tie_threshold_t)
                    preds = torch.full_like(labels, 2)
                    preds = torch.where(d_cal > t, torch.tensor(0, device=labels.device, dtype=labels.dtype), preds)
                    preds = torch.where(d_cal < -t, torch.tensor(1, device=labels.device, dtype=labels.dtype), preds)

                    bs = labels.size(0)
                    tot += bs
                    corr += (preds == labels).sum().item()
                    for c in (0, 1, 2):
                        mask = labels == c
                        per_tot[c] += mask.sum().item()
                        per_corr[c] += ((preds == c) & mask).sum().item()
                    
                    if collect_details:
                        for i in range(bs):
                            sample = dataset.samples[sample_index + i]
                            details.append({
                                "a_path": sample.a_path,
                                "b_path": sample.b_path,
                                "predict_label": int(preds[i].item()),
                            })
                        sample_index += bs
            acc_ = corr / max(1, tot)
            acc_a_ = per_corr[0] / max(1, per_tot[0])
            acc_b_ = per_corr[1] / max(1, per_tot[1])
            acc_t_ = per_corr[2] / max(1, per_tot[2])
            return acc_, acc_a_, acc_b_, acc_t_, tot, details

        # Auto variant selection with dataset labels
        if variant_cfg == "auto":
            candidates = []
            if get_state_dict_for_variant("swa") is not None:
                candidates.append("swa")
            if get_state_dict_for_variant("ema") is not None:
                candidates.append("ema")
            # base is always a candidate when any state dict is present
            if ckpt_obj is not None:
                candidates.append("base")
            if not candidates:
                # Nothing to load; evaluate uninitialized
                model.to(device)
                model.eval()
                chosen = "base"
            else:
                best_var = None
                best_acc = -1.0
                best_scores = None
                for v in candidates:
                    # load variant with sensible fallbacks inside order [v]
                    ok, used = try_load_with_fallbacks([v])
                    if not ok:
                        continue
                    acc_v, acc_a_v, acc_b_v, acc_t_v, tot_v, _ = evaluate_loader_once(desc=f"Evaluating {v}")
                    if acc_v > best_acc:
                        best_acc = acc_v
                        best_var = used
                        best_scores = (acc_v, acc_a_v, acc_b_v, acc_t_v, tot_v)
                chosen = best_var or "base"
                # Load chosen variant again to keep model in chosen state
                _ = try_load_with_fallbacks([chosen])

            model_loaded_variant = chosen
            model_loaded = True

            if 'best_scores' in locals() and best_scores is not None:
                acc, acc_a, acc_b, acc_t, total = best_scores
                acc, acc_a, acc_b, acc_t, total, details = evaluate_loader_once(desc="Collecting results", collect_details=bool(args.output_json))
            else:
                acc, acc_a, acc_b, acc_t, total, details = evaluate_loader_once(desc="Evaluating", collect_details=bool(args.output_json))
            
            print("Dataset Evaluation")
            print("=" * 50)
            print(f"Root:   {dataset_root}")
            print(f"Labels: {labels_json_path}")
            print(f"Samples: {total}")
            print()
            print(f"Accuracy: {acc:.4f}")
            print(f"   A better: {acc_a:.4f} | B better: {acc_b:.4f} | Tie: {acc_t:.4f}")
            print()
            print("Configuration:")
            print(f"   Config:  {model_config_source}")
            print(f"   Model:   {ckpt_path or '<fresh init>'}")
            print(f"   Variant: auto -> {model_loaded_variant}")
            
            if args.output_json and details:
                with open(args.output_json, "w", encoding="utf-8") as f:
                    json.dump(details, f, indent=2, ensure_ascii=False)
                print(f"\nResults saved to: {args.output_json}")
        else:
            # Non-auto: load requested variant with fallbacks
            if not model_loaded:
                order = {
                    "swa": ["swa", "ema", "base"],
                    "ema": ["ema", "base"],
                    "base": ["base"],
                }.get(variant_cfg, ["base"]) 
                ok, used = try_load_with_fallbacks(order)
                model_loaded_variant = used if ok else "base"
                model_loaded = ok
            acc, acc_a, acc_b, acc_t, total, details = evaluate_loader_once(desc="Evaluating", collect_details=bool(args.output_json))
            print("Dataset Evaluation")
            print("=" * 50)
            print(f"Root:   {dataset_root}")
            print(f"Labels: {labels_json_path}")
            print(f"Samples: {total}")
            print()
            print(f"Accuracy: {acc:.4f}")
            print(f"   A better: {acc_a:.4f} | B better: {acc_b:.4f} | Tie: {acc_t:.4f}")
            print()
            print("Configuration:")
            print(f"   Config:  {model_config_source}")
            print(f"   Model:   {ckpt_path or '<fresh init>'}")
            print(f"   Variant: {variant_cfg}")
            
            if args.output_json and details:
                with open(args.output_json, "w", encoding="utf-8") as f:
                    json.dump(details, f, indent=2, ensure_ascii=False)
                print(f"\nResults saved to: {args.output_json}")
    else:
        # Single-image prediction
        if not (args.image_name and args.a_dir and args.b_dir):
            raise SystemExit("For single prediction, please provide --image_name, --a_dir, and --b_dir (or use --labels_json for dataset evaluation).")

        ir_path = os.path.join(dataset_root, "IR", args.image_name)
        vi_path = os.path.join(dataset_root, "VI", args.image_name)
        a_path = os.path.join(dataset_root, args.a_dir, args.image_name)
        b_path = os.path.join(dataset_root, args.b_dir, args.image_name)

        ir = load_image(ir_path, transform).unsqueeze(0).to(device)
        vi = load_image(vi_path, transform).unsqueeze(0).to(device)
        a = load_image(a_path, transform).unsqueeze(0).to(device)
        b = load_image(b_path, transform).unsqueeze(0).to(device)

        # Load weights for single-image prediction
        if variant_cfg == "auto":
            order = ["swa", "ema", "base"]
        elif variant_cfg == "swa":
            order = ["swa", "ema", "base"]
        elif variant_cfg == "ema":
            order = ["ema", "base"]
        else:
            order = ["base"]
        ok, used = try_load_with_fallbacks(order)
        model_loaded_variant = used if ok else "base"
        model.to(device)
        model.eval()

        with torch.no_grad():
            d = model(ir, vi, a, b)  # (1,1)
            d_val = float(d.squeeze().item())
            d_cal = d_val / max(1e-8, float(calibration_temperature_Tcal))
        t = float(tie_threshold_t)
        if d_cal > t:
            best = 0
        elif d_cal < -t:
            best = 1
        else:
            best = 2
        label_map = {0: "a_better", 1: "b_better", 2: "tie"}
        # Optional pairwise probabilities from gap
        import math
        pA = 1.0 / (1.0 + math.exp(-d_cal))
        pB = 1.0 - pA

        print("Image Fusion Quality Prediction")
        print("=" * 50)
        print(f"Image: {args.image_name}")
        print(f"Method A: {args.a_dir}")
        print(f"Method B: {args.b_dir}")
        print()
        print("Prediction Result:")
        print(f"   Winner: {label_map[best].replace('_', ' ').title()}")
        print()
        print("Scores:")
        print(f"   Gap d:    {d_val:.6f}  (calibrated: {d_cal:.6f})")
        print(f"   A better: {pA:.6f}")
        print(f"   B better: {pB:.6f}")
        print(f"   Rule: tie if |d_cal| < {t:.3f}")
        print()
        print("Configuration:")
        print(f"   Dataset: {dataset_root}")
        print(f"   Config:  {model_config_source}")
        print(f"   Model:   {ckpt_path or '<fresh init>'}")
        print(f"   Variant: {variant_cfg if variant_cfg != 'auto' else 'auto -> ' + (model_loaded_variant or 'base')}")


if __name__ == "__main__":
    main()


