#!/usr/bin/env python3
"""Prepare a local release manifest from verified compact files and immutable publication IDs."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lpifm.release_assets import ASSET_IDS, MANIFEST, file_digest, read_manifest, verify_release_source


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", choices=ASSET_IDS, nargs="+", required=True)
    p.add_argument("--asset-dir", type=Path, required=True, help="Contains exports and .pt.json receipts")
    destination = p.add_mutually_exclusive_group(required=True)
    destination.add_argument("--zenodo-record", help="Actual numeric version record (not the concept DOI)")
    destination.add_argument("--stage-only", action="store_true",
                             help="Record verified local file identities before publication")
    p.add_argument("--hf-revision", help="Full HF commit containing the uploaded VIFB files")
    p.add_argument("--manifest", type=Path, default=MANIFEST, help="Input manifest (retains all unselected entries)")
    p.add_argument("--output", type=Path, required=True, help="Local candidate manifest to inspect and publish")
    args = p.parse_args(argv)
    data = read_manifest(args.manifest)
    if args.stage_only and args.hf_revision:
        p.error("--hf-revision applies to a published release")
    if not args.stage_only and (not args.zenodo_record.isdecimal() or args.zenodo_record == "21823281"):
        p.error("Use the actual new version record ID for the uploaded files")
    for name in args.models:
        item = data["assets"][name]
        path = args.asset_dir / item["filename"]
        receipt = json.loads(path.with_suffix(".pt.json").read_text(encoding="utf-8"))
        field = "ema_state_dict" if item["variant"] == "ema" else "model_state_dict"
        if (receipt["model"] != name or receipt["filename"] != path.name
                or receipt["epoch"] != item["epoch"] or receipt["weight_field"] != field
                or receipt["sha256"] != file_digest(path) or receipt["size_bytes"] != path.stat().st_size
                or not re.fullmatch(r"[0-9a-f]{64}", receipt["source_sha256"])):
            p.error(f"File or receipt mismatch for {name}")
        identity = {
            "source_sha256": receipt["source_sha256"], "sha256": receipt["sha256"],
            "size_bytes": receipt["size_bytes"],
        }
        try:
            verify_release_source(name, receipt["source_sha256"])
        except ValueError as exc:
            p.error(str(exc))
        if "local" in item and item["local"] != identity:
            p.error(f"{name} no longer matches the verified local export")
        if args.stage_only:
            if item["status"] == "published":
                p.error(f"{name} already has a pinned publication; refusing to downgrade it")
            item.update(status="verified_local", local=identity)
            continue
        publication = {**identity, "zenodo_record": args.zenodo_record}
        if "hf" in item["hosts"]:
            if not args.hf_revision or not re.fullmatch(r"[0-9a-f]{40}", args.hf_revision):
                p.error(f"{name} requires an immutable 40-character HF commit SHA")
            publication["hf_revision"] = args.hf_revision
        item.pop("local", None)
        item.update(status="published", published=publication)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=args.output.parent, delete=False) as f:
            temp = Path(f.name)
            json.dump(data, f, indent=2)
            f.write("\n")
        os.replace(temp, args.output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(f"Wrote local manifest: {args.output}")
    if not args.stage_only:
        print("Check anonymous downloads from each host before committing this publication manifest")


if __name__ == "__main__":
    main()
