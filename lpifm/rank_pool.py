"""Dense pairwise LPIFM ranking over a method pool (Scenario A/B).

Usage:
  python -m lpifm.rank_pool \\
    --dataset_root Dataset/VIFB \\
    --ckpt checkpoints/lpifm_vifb_baseline_v1.pt \\
    --config configs/release_inference.yaml \\
    --methods all \\
    --extra_method_dirs MyNewFusion \\
    --output_dir outputs/rank_my_method
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import yaml

from lpifm.checkpoint import WEIGHT_VARIANTS
from lpifm.insertion import IMAGE_EXTS, REFERENCE_DIGEST, insert_rank, insertion_pairs, load_reference
from lpifm.ranking import t_bt_vector
from lpifm.release_assets import resolve_insertion_checkpoint, resolve_model_checkpoint

RESERVED_DIRS = {"IR", "VI", "ir", "vi"}

DECISION_NAME = {0: "A_better", 1: "B_better", 2: "Tie"}

ONLY_NEW_CAVEAT = (
    "Caveat (--only_new_vs_all): comparisons are restricted to each new method "
    "versus every baseline method. Baseline–baseline pairs are omitted, so "
    "T-BT strengths are not a full dense tournament among all methods. Treat "
    "ranks as approximate relative placement of the new method(s) against the "
    "pool, not as a substitute for dense pairwise ranking."
)


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def _list_image_names(folder: Path) -> Set[str]:
    if not folder.is_dir():
        return set()
    return {
        p.name
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }


def discover_method_dirs(dataset_root: Path, ir_dirname: str = "IR", vi_dirname: str = "VI") -> List[str]:
    """Return method folder names under dataset_root (excludes IR/VI)."""
    sources = {(dataset_root / name).resolve() for name in (ir_dirname, vi_dirname)}
    names: List[str] = []
    for p in sorted(dataset_root.iterdir(), key=lambda x: x.name.lower()):
        if not p.is_dir():
            continue
        if p.name in RESERVED_DIRS or p.resolve() in sources:
            continue
        if _list_image_names(p):
            names.append(p.name)
    return names


def resolve_extra_method_dirs(
    dataset_root: Path,
    extra: Sequence[str],
) -> List[str]:
    """Resolve --extra_method_dirs into method names under dataset_root.

    Accepts either a folder name already under dataset_root, or an external
    path that is copied/symlinked into dataset_root under its basename.
    """
    resolved: List[str] = []
    for raw in extra:
        raw = str(raw).strip()
        if not raw:
            continue
        candidate = Path(raw)
        if not candidate.is_absolute():
            under_root = dataset_root / candidate
            if under_root.is_dir():
                candidate = under_root
            elif not candidate.is_dir():
                raise FileNotFoundError(
                    f"extra method dir not found under dataset_root or cwd: {raw}"
                )
        if not candidate.is_dir():
            raise FileNotFoundError(f"extra method dir not found: {raw}")
        dest = dataset_root / candidate.name
        if dest.exists() or dest.is_symlink():
            if not dest.is_dir() or not dest.samefile(candidate):
                raise ValueError(f"Method name '{dest.name}' is already in use at {dest}. Choose a unique folder name for {candidate}.")
            resolved.append(dest.name)
            continue
        try:
            dest.symlink_to(candidate.resolve(), target_is_directory=True)
        except OSError:
            shutil.copytree(candidate, dest)
        resolved.append(dest.name)
    # Preserve order, unique
    seen: Set[str] = set()
    out: List[str] = []
    for m in resolved:
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out


def parse_methods_arg(raw: str, available: Sequence[str]) -> List[str]:
    raw = (raw or "all").strip()
    if raw.lower() == "all":
        return list(available)
    requested = [x.strip() for x in raw.split(",") if x.strip()]
    missing = [m for m in requested if m not in available]
    if missing:
        raise ValueError(
            f"Unknown method(s): {missing}. Available: {list(available)}"
        )
    return requested


def common_scenes(
    dataset_root: Path,
    methods: Sequence[str],
    *,
    ir_dirname: str = "IR",
    vi_dirname: str = "VI",
) -> List[str]:
    ir_names = _list_image_names(dataset_root / ir_dirname)
    vi_names = _list_image_names(dataset_root / vi_dirname)
    if not ir_names:
        raise FileNotFoundError(f"No images in {dataset_root / ir_dirname}")
    if not vi_names:
        raise FileNotFoundError(f"No images in {dataset_root / vi_dirname}")
    common = ir_names & vi_names
    for m in methods:
        common &= _list_image_names(dataset_root / m)
    if not common:
        raise RuntimeError(
            "No common scene filenames across IR/, VI/, and selected methods."
        )
    return sorted(common)


def build_dense_pairs(
    methods: Sequence[str],
    scenes: Sequence[str],
) -> List[dict]:
    pairs: List[dict] = []
    for scene in scenes:
        for a, b in combinations(methods, 2):
            pairs.append(
                {
                    "a_path": f"{a}/{scene}",
                    "b_path": f"{b}/{scene}",
                    "scene": Path(scene).stem,
                }
            )
    return pairs


def build_new_vs_all_pairs(
    baseline_methods: Sequence[str],
    new_methods: Sequence[str],
    scenes: Sequence[str],
) -> List[dict]:
    pairs: List[dict] = []
    for scene in scenes:
        for new in new_methods:
            for base in baseline_methods:
                if new == base:
                    continue
                pairs.append(
                    {
                        "a_path": f"{new}/{scene}",
                        "b_path": f"{base}/{scene}",
                        "scene": Path(scene).stem,
                    }
                )
    return pairs


def write_ranked_table(
    strengths: Dict[str, float],
    out_csv: Path,
    out_md: Path,
) -> List[Tuple[str, float, int]]:
    ranked = sorted(strengths.items(), key=lambda kv: (-kv[1], kv[0]))
    rows = [(m, s, i + 1) for i, (m, s) in enumerate(ranked)]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "method", "t_bt_strength"])
        for method, strength, rank in rows:
            w.writerow([rank, method, f"{strength:.8f}"])

    lines = [
        "| Rank | Method | T-BT strength π |",
        "| ---: | --- | ---: |",
    ]
    for method, strength, rank in rows:
        lines.append(f"| {rank} | {method} | {strength:.6f} |")
    if len(set(strengths.values())) < len(strengths):
        lines.extend(["", "Methods with identical fitted strengths are listed alphabetically."])
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m lpifm.rank_pool",
        description=(
            "Run dense pairwise LPIFM comparisons over a fusion-method pool "
            "and aggregate with ternary Bradley-Terry (T-BT)."
    ),
    )
    p.add_argument(
        "--dataset_root",
        type=str,
        required=True,
        help="Dataset root with IR/, VI/, and method folders (VIFB layout).",
    )
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--ckpt", help="Path to a local LPIFM checkpoint (.pt).")
    selection.add_argument("--model", choices=("paper", "full"), help="Select a released VIFB model.")
    p.add_argument(
        "--insert_vifb", metavar="NEW_METHOD_DIR",
        help="Insert one new method into the official 25-method, 21-scene human reference pool.",
    )
    p.add_argument(
        "--config",
        type=str,
        default="configs/release_inference.yaml",
        help="Inference YAML (image_size, decode t/T_cal, optional model backup).",
    )
    p.add_argument(
        "--methods",
        type=str,
        default="all",
        help="Comma-separated method folder names, or 'all' (default).",
    )
    p.add_argument(
        "--extra_method_dirs",
        type=str,
        nargs="*",
        default=[],
        help=(
            "Additional method folders (names under dataset_root, or external "
            "paths copied/linked under dataset_root by basename)."
        ),
    )
    p.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory for pairwise JSON, T-BT strengths, and ranked tables.",
    )
    p.add_argument(
        "--only_new_vs_all",
        action="store_true",
        help=(
            "Only compare --extra_method_dirs against other selected methods "
            "(skips baseline-baseline pairs). See caveats in outputs."
        ),
    )
    p.add_argument("--weights", choices=WEIGHT_VARIANTS, help="Checkpoint weights; overrides inference.model_variant (default: base).")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", type=str, default=None, help="cuda / cpu (auto if omitted)")
    p.add_argument("--seed", type=int, default=200)
    p.add_argument("--ir_dirname", type=str, default="IR")
    p.add_argument("--vi_dirname", type=str, default="VI")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    from lpifm.inference import DEFAULT_T, DEFAULT_TCAL, forward_pairs, load_frozen_model

    dataset_root = Path(args.dataset_root).resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"dataset_root not found: {dataset_root}")

    config_path = Path(args.config)
    cfg = _load_yaml(config_path) if config_path.is_file() else {}
    inf_cfg = cfg.get("inference", {}) if isinstance(cfg, dict) else {}
    t = float(inf_cfg.get("tie_threshold_t", DEFAULT_T))
    t_cal = float(inf_cfg.get("calibration_temperature_Tcal", DEFAULT_TCAL))

    insertion = args.insert_vifb is not None
    variant = args.weights or inf_cfg.get("model_variant", "base")
    if insertion:
        ckpt = resolve_insertion_checkpoint(model=args.model, ckpt=args.ckpt)
        if args.only_new_vs_all or args.methods != "all" or args.extra_method_dirs:
            raise ValueError("--insert_vifb specifies its own fixed reference pool and one new folder")
        if (t, t_cal) != (DEFAULT_T, DEFAULT_TCAL) or variant not in ("base", "auto"):
            raise ValueError("Official insertion requires t=0.30, T_cal=1.0 and base weights")
        from scripts.prepare_vifb_reference import verify_benchmark_images

        human, baseline, scenes = load_reference()
        candidate, pairs = insertion_pairs(
            dataset_root, args.insert_vifb, baseline, scenes, args.ir_dirname, args.vi_dirname
        )
        reference_pixels = verify_benchmark_images(dataset_root, args.ir_dirname, args.vi_dirname)
        methods = [*baseline, candidate]
        extra_names = [candidate]
        mode = "vifb_human_insertion"
    else:
        ckpt = resolve_model_checkpoint(model=args.model, ckpt=args.ckpt, weights=variant)
        extra_names = resolve_extra_method_dirs(dataset_root, args.extra_method_dirs or [])
        available = discover_method_dirs(dataset_root, args.ir_dirname, args.vi_dirname)
        for m in extra_names:
            if m not in available:
                raise ValueError(f"Expected a fusion method folder containing images: {m}")

        methods = parse_methods_arg(args.methods, available)
        for m in extra_names:
            if m not in methods:
                methods.append(m)

        if len(methods) < 2:
            raise RuntimeError("Need at least two methods to rank.")

        scenes = common_scenes(
            dataset_root,
            methods,
            ir_dirname=args.ir_dirname,
            vi_dirname=args.vi_dirname,
        )

        if args.only_new_vs_all:
            if not extra_names:
                raise ValueError("--only_new_vs_all requires --extra_method_dirs")
            baseline = [m for m in methods if m not in set(extra_names)]
            if not baseline:
                raise ValueError("--only_new_vs_all needs baseline methods besides extras")
            pairs = build_new_vs_all_pairs(baseline, extra_names, scenes)
            mode = "only_new_vs_all"
        else:
            pairs = build_dense_pairs(methods, scenes)
            mode = "dense_pairwise"

    device = None
    if args.device:
        import torch

        device = torch.device(args.device)

    bundle = load_frozen_model(
        ckpt,
        yaml_backup=config_path if config_path.is_file() else None,
        device=device,
        t=t,
        t_cal=t_cal,
        seed=args.seed,
        weights=variant,
    )

    d_cals, decisions = forward_pairs(
        bundle,
        dataset_root,
        pairs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        desc="rank_pool",
        ir_dirname=args.ir_dirname,
        vi_dirname=args.vi_dirname,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(pairs) != len(decisions) or len(pairs) != len(d_cals):
        raise RuntimeError("Incomplete model outputs for the requested pairs")
    if not all(math.isfinite(value) for value in d_cals):
        raise ValueError("Non-finite LPIFM scores in predictions")
    pairwise_records = []
    for rec, d_cal, lab in zip(pairs, d_cals, decisions):
        pairwise_records.append(
            {
                "a_path": rec["a_path"],
                "b_path": rec["b_path"],
                "scene": rec["scene"],
                "d_cal": d_cal,
                "label": lab,
                "decision": DECISION_NAME.get(lab, str(lab)),
            }
        )

    if insertion:
        pairwise_records, strengths = insert_rank(human, pairwise_records, baseline, scenes, candidate)
    else:
        strengths = t_bt_vector(pairs, decisions, methods)

    pairwise_path = out_dir / "pairwise_decisions.json"
    with open(pairwise_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "decode": {"t": t, "T_cal": t_cal},
                "mode": mode,
                "methods": methods,
                "extra_methods": extra_names,
                "n_scenes": len(scenes),
                "n_pairs": len(pairwise_records),
                "caveat": ONLY_NEW_CAVEAT if mode == "only_new_vs_all" else None,
                "pairs": pairwise_records,
            },
            f,
            indent=2,
        )

    strengths_path = out_dir / "t_bt_strengths.json"
    with open(strengths_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "methods": methods,
                "t_bt": strengths,
                "mode": mode,
                "caveat": ONLY_NEW_CAVEAT if mode == "only_new_vs_all" else None,
            },
            f,
            indent=2,
        )

    ranked_rows = write_ranked_table(
        strengths,
        out_dir / "ranked_table.csv",
        out_dir / "ranked_table.md",
    )

    meta = {
        "dataset_root": str(dataset_root),
        "ckpt": str(Path(ckpt).resolve()),
        "config": str(config_path),
        "variant": bundle.variant,
        "config_source": bundle.config_source,
        "decode": {"t": t, "T_cal": t_cal},
        "mode": mode,
        "methods": methods,
        "extra_methods": extra_names,
        "n_scenes": len(scenes),
        "n_pairs": len(pairwise_records),
        "outputs": {
            "pairwise_decisions": str(pairwise_path),
            "t_bt_strengths": str(strengths_path),
            "ranked_table_csv": str(out_dir / "ranked_table.csv"),
            "ranked_table_md": str(out_dir / "ranked_table.md"),
        },
    }
    if insertion:
        meta.update(
            reference_label_digest=REFERENCE_DIGEST,
            reference_pixels=reference_pixels,
            model_selection="full",
            n_human=len(human), n_predicted=len(decisions), candidate=candidate,
            candidate_rank=next(rank for m, _, rank in ranked_rows if m == candidate),
        )
        print(f"[rank_pool] {candidate} rank {meta['candidate_rank']}/{len(methods)}")
    if mode == "only_new_vs_all":
        meta["caveat"] = ONLY_NEW_CAVEAT
        (out_dir / "CAVEATS.md").write_text(ONLY_NEW_CAVEAT + "\n", encoding="utf-8")

    with open(out_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[rank_pool] mode={mode} methods={len(methods)} scenes={len(scenes)} pairs={len(pairwise_records)}")
    print(f"[rank_pool] wrote {pairwise_path}")
    print(f"[rank_pool] wrote {strengths_path}")
    print(f"[rank_pool] ranked table: {out_dir / 'ranked_table.csv'}")
    for method, strength, rank in ranked_rows[:10]:
        print(f"  #{rank:02d}  {method:20s}  π={strength:.6f}")
    if len(ranked_rows) > 10:
        print(f"  ... ({len(ranked_rows) - 10} more)")
    if mode == "only_new_vs_all":
        print(f"[rank_pool] WARNING: {ONLY_NEW_CAVEAT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
