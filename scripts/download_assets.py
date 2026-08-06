#!/usr/bin/env python3
"""Download LPIFM release assets (checkpoints / optional datasets).

Individual checkpoints are hosted on Hugging Face (`FengShaner/LPIFM`).
The Zenodo record (DOI 10.5281/zenodo.21823281) ships a single companion
archive `LPIFM_Zenodo_v1.zip` (weights/, labels, configs, …).
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ZENODO_DOI = "10.5281/zenodo.21823281"
ZENODO_RECORD_ID = "21823281"
HF_REPO = "FengShaner/LPIFM"
ZENODO_ZIP_URL = (
    f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/LPIFM_Zenodo_v1.zip"
)

# Direct file URLs. Zenodo does not host loose .pt files — only the zip archive.
ASSETS = {
    "checkpoints/lpifm_vifb_baseline_v1.pt": {
        "zenodo": None,
        "hf": f"https://huggingface.co/{HF_REPO}/resolve/main/lpifm_vifb_baseline_v1.pt",
        "description": "VIFB baseline LPIFM checkpoint (CC BY-NC-SA 4.0)",
    },
    # Optional FT weight (paper-reported: best@epoch3 = lpifm_evafusion_ft_v1.pt).
    "checkpoints/lpifm_evafusion_ft_v1.pt": {
        "zenodo": None,
        "hf": f"https://huggingface.co/{HF_REPO}/resolve/main/lpifm_evafusion_ft_v1.pt",
        "description": "EVAFusion preference FT v1 (paper best@epoch3; optional)",
        "optional": True,
    },
    "release/LPIFM_Zenodo_v1.zip": {
        "zenodo": ZENODO_ZIP_URL,
        "hf": None,
        "description": (
            f"Full Zenodo companion archive ({ZENODO_DOI}; ~3.4 GB; "
            "weights + LPIFM labels + configs)"
        ),
        "optional": True,
    },
}


def _is_placeholder(url: str | None) -> bool:
    if not url:
        return True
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
        help=(
            "Preferred host (auto tries zenodo then hf). "
            "Single checkpoints are on HF; use --include-optional for the Zenodo zip."
        ),
    )
    p.add_argument(
        "--include-optional",
        action="store_true",
        help="Also download optional FT checkpoints and/or the Zenodo zip archive",
    )
    p.add_argument("--force", action="store_true", help="Overwrite existing files")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned downloads without fetching",
    )
    args = p.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    pending: list[tuple[str, str, list[str]]] = []
    attempted = 0

    for rel, meta in ASSETS.items():
        if meta.get("optional") and not args.include_optional:
            continue
        dest = root / rel
        urls: list[str] = []
        if args.source in ("auto", "zenodo") and meta.get("zenodo"):
            urls.append(meta["zenodo"])
        if args.source in ("auto", "hf") and meta.get("hf"):
            urls.append(meta["hf"])
        # Deduplicate while preserving order
        seen: set[str] = set()
        ordered: list[str] = []
        for u in urls:
            if u not in seen:
                seen.add(u)
                ordered.append(u)

        usable = [u for u in ordered if not _is_placeholder(u)]
        if not usable:
            pending.append((rel, meta.get("description", ""), ordered))
            continue

        attempted += 1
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

    if pending and attempted == 0:
        print()
        print("No downloadable URLs for the selected --source.")
        print(f"  Zenodo DOI / record : {ZENODO_DOI} / {ZENODO_RECORD_ID}")
        print(f"  Zenodo zip          : {ZENODO_ZIP_URL}")
        print(f"  Hugging Face repo   : {HF_REPO}")
        print("Hints:")
        print("  - Checkpoints: python scripts/download_assets.py --source hf")
        print(
            "  - Full archive: python scripts/download_assets.py "
            "--source zenodo --include-optional"
        )
        for rel, desc, urls in pending:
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
