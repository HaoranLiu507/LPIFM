#!/usr/bin/env python3
"""Extract one LPIFM branch from a trusted training checkpoint and verify every tensor."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lpifm.release_assets import ASSET_IDS, file_digest, read_manifest, verify_release_source


def verify_compact(path: Path, expected_state, field: str, config: dict) -> None:
    copy = torch.load(path, map_location="cpu", weights_only=True)
    if set(copy) != {field, "config"} or copy["config"] != config:
        raise ValueError("Compact file has unexpected fields or configuration")
    state = copy[field]
    if set(state) != set(expected_state):
        raise ValueError("State dict keys differ from the selected source branch")
    for key, original in expected_state.items():
        actual = state[key]
        if not isinstance(original, torch.Tensor) or actual.shape != original.shape or actual.dtype != original.dtype:
            raise ValueError(f"Wrong tensor shape or dtype at {key}")
        # Compare storage values, including signed zeros, NaN bits and integer buffers.
        a = actual.contiguous().reshape(-1).view(torch.uint8)
        b = original.contiguous().reshape(-1).view(torch.uint8)
        if not torch.equal(a, b):
            raise ValueError(f"Tensor bytes differ at {key}")


def export(name, source, output_dir, expected_sha=None):
    spec = read_manifest()["assets"][name]
    source_hash = file_digest(source)
    verify_release_source(name, source_hash)
    if expected_sha and source_hash != expected_sha.lower():
        raise ValueError(f"Source hash mismatch: {source_hash}")
    ckpt = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("epoch") != spec["epoch"]:
        raise ValueError(f"Expected an original training checkpoint at epoch {spec['epoch']}")
    cfg = ckpt["config"]
    dataset = cfg["dataset"]
    is_full = dataset.get("split_mode") == "all_scenes" and dataset.get("val_ratio") == 0
    if (name == "full") != is_full:
        raise ValueError("Asset name disagrees with the all-scenes training mode in the source")
    if name == "full" and len(set(dataset.get("method_ranking", ()))) != 25:
        raise ValueError("Full checkpoint lacks the 25-method curriculum")
    field = "ema_state_dict" if spec["variant"] == "ema" else "model_state_dict"
    state = ckpt[field]
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Missing {field}")
    config = {
        "model": cfg["model"],
        "dataset": {"image_size": int(dataset["image_size"])},
        "inference": {"model_variant": spec["variant"], "tie_threshold_t": 0.30,
                      "calibration_temperature_Tcal": 1.0},
    }
    del ckpt
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / spec["filename"]
    if source.resolve() == dest.resolve():
        raise ValueError("Source and compact output must be different files")
    if dest.exists():
        verify_compact(dest, state, field, config)
    else:
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=output_dir, delete=False) as f:
                temp = Path(f.name)
                torch.save({field: state, "config": config}, f)
            verify_compact(temp, state, field, config)
            os.replace(temp, dest)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    receipt = {
        "model": name, "filename": dest.name, "epoch": spec["epoch"],
        "weight_field": field, "source_sha256": source_hash,
        "sha256": file_digest(dest), "size_bytes": dest.stat().st_size,
        "tensor_count": len(state),
    }
    sidecar = dest.with_suffix(".pt.json")
    if sidecar.exists() and json.loads(sidecar.read_text(encoding="utf-8")) != receipt:
        raise ValueError(f"Existing {sidecar} records a different source or artifact")
    if not sidecar.exists():
        temp_receipt = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_dir, delete=False) as f:
                temp_receipt = Path(f.name)
                json.dump(receipt, f, indent=2)
                f.write("\n")
            os.replace(temp_receipt, sidecar)
        finally:
            if temp_receipt is not None:
                temp_receipt.unlink(missing_ok=True)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=ASSET_IDS)
    p.add_argument("--source", required=True, type=Path, help="Locally verified original epoch checkpoint")
    p.add_argument("--expected-source-sha256", help="Compare source bytes to an independent archival digest")
    p.add_argument("--output-dir", required=True, type=Path)
    args = p.parse_args()
    result = export(args.model, args.source, args.output_dir, args.expected_source_sha256)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
