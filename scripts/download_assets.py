#!/usr/bin/env python3
"""Download LPIFM release assets (checkpoints / optional datasets).

Replace TODO_* placeholders with real Zenodo / Hugging Face URLs after publish.
Does not invent DOIs or repo IDs.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

# Placeholders — fill after Zenodo / HF publish.
ZENODO_DOI = "TODO_ZENODO_DOI"
HF_REPO = "FengShaner/LPIFM"

# Direct file URLs (replace with real links; leave TODO to force a clear error).
ASSETS = {
    "checkpoints/lpifm_vifb_baseline_v1.pt": {
        "zenodo": f"https://zenodo.org/records/{ZENODO_DOI}/files/lpifm_vifb_baseline_v1.pt",
        "hf": f"https://huggingface.co/{HF_REPO}/resolve/main/lpifm_vifb_baseline_v1.pt",
        "description": "VIFB baseline LPIFM checkpoint (CC BY-NC-SA 4.0)",
    },
    # Optional FT weight (paper-reported: best@epoch3 = lpifm_evafusion_ft_v1.pt).
    "checkpoints/lpifm_evafusion_ft_v1.pt": {
        "zenodo": f"https://zenodo.org/records/{ZENODO_DOI}/files/lpifm_evafusion_ft_v1.pt",
        "hf": f"https://huggingface.co/{HF_REPO}/resolve/main/lpifm_evafusion_ft_v1.pt",
        "description": "EVAFusion preference FT v1 (paper best@epoch3; optional)",
        "optional": True,
    },
}


def _is_placeholder(url: str) -> bool:
    return "TODO_" in url


def download(url: str, dest: Path, *, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and not force:
        print(f"[skip] exists: {dest}")
        return
    print(f"[get]  {url}")
    print(f"       -> {dest}")
    urllib.request.urlretrieve(url, dest)  # noqa: S310 — user-configured release URLs
    print(f"[ok]   {dest} ({dest.stat().st_size} bytes)")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Download LPIFM release assets")
    p.add_argument(
        "--source",
        choices=("zenodo", "hf", "auto"),
        default="auto",
        help="Preferred host (auto tries zenodo then hf)",
    )
    p.add_argument(
        "--include-optional",
        action="store_true",
        help="Also download optional FT checkpoints",
    )
    p.add_argument("--force", action="store_true", help="Overwrite existing files")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned downloads without fetching",
    )
    args = p.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    pending_placeholders = []

    for rel, meta in ASSETS.items():
        if meta.get("optional") and not args.include_optional:
            continue
        dest = root / rel
        urls = []
        if args.source in ("auto", "zenodo"):
            urls.append(meta["zenodo"])
        if args.source in ("auto", "hf"):
            urls.append(meta["hf"])
        # Deduplicate while preserving order
        seen = set()
        ordered = []
        for u in urls:
            if u not in seen:
                seen.add(u)
                ordered.append(u)

        usable = [u for u in ordered if not _is_placeholder(u)]
        if not usable:
            pending_placeholders.append((rel, meta.get("description", ""), ordered))
            continue

        if args.dry_run:
            print(f"[dry] {rel} <- {usable[0]}")
            continue

        last_err: Exception | None = None
        for url in usable:
            try:
                download(url, dest, force=args.force)
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001 — surface download errors clearly
                last_err = exc
                print(f"[warn] failed {url}: {exc}")
        if last_err is not None:
            print(f"[error] could not download {rel}", file=sys.stderr)
            return 1

    if pending_placeholders:
        print()
        print("No real download URLs configured yet. Replace placeholders:")
        print(f"  ZENODO_DOI = {ZENODO_DOI}")
        print(f"  HF_REPO    = {HF_REPO}")
        print("Assets waiting on publish:")
        for rel, desc, urls in pending_placeholders:
            print(f"  - {rel}")
            print(f"      {desc}")
            for u in urls:
                print(f"      URL: {u}")
        print()
        print("VIFB images must be obtained from the original Zhang et al.")
        print("source (not via this script). See Dataset/VIFB/README.md.")
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
