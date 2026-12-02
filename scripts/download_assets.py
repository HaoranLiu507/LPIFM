#!/usr/bin/env python3
"""Download one release asset and verify its bytes before replacing the local file."""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lpifm.release_assets import ASSET_IDS, ROOT, V1_FILENAME, V1_HF_REVISION, V1_VIFB_SHA256, file_digest, read_manifest


def fetch(url: str, dest: Path, algorithm: str, digest: str, size, force: bool) -> None:
    if dest.is_file() and not force:
        if (size is None or dest.stat().st_size == size) and file_digest(dest, algorithm) == digest:
            print(f"Verified existing {dest}")
            return
        raise FileExistsError(f"Existing {dest} differs; use --force to replace after verification")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        h = hashlib.new(algorithm)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            temp_path = Path(out.name)
            request = urllib.request.Request(url, headers={"User-Agent": "LPIFM-release-downloader/2"})
            with urllib.request.urlopen(request, timeout=90) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    out.write(block)
                    h.update(block)
        if (size is not None and temp_path.stat().st_size != size) or h.hexdigest() != digest:
            raise ValueError(f"Size or {algorithm} mismatch for {url}")
        os.replace(temp_path, dest)
        print(f"Verified and saved {dest}")
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def sources(asset, source):
    filename = asset["filename"]
    location = asset["published"]
    if not re.fullmatch(r"[0-9a-f]{64}", location["sha256"]) or location["size_bytes"] <= 0:
        raise ValueError("Incomplete published checksum or size")
    for host in asset["hosts"]:
        if source not in ("auto", host):
            continue
        if host == "hf":
            ref = location["hf_revision"]
            if not re.fullmatch(r"[0-9a-f]{40}", ref):
                raise ValueError("Expected an immutable HF commit")
            yield f"https://huggingface.co/FengShaner/LPIFM/resolve/{ref}/{filename}"
        elif host == "zenodo":
            record = str(location["zenodo_record"])
            if not record.isdigit():
                raise ValueError("Expected a version-specific numeric Zenodo record")
            yield f"https://zenodo.org/records/{record}/files/{filename}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--model", choices=ASSET_IDS, help="One weight file; default: paper")
    mode.add_argument("--legacy-v1", "--include-optional", dest="legacy", action="store_true",
                      help="Download archived v1. Zenodo: complete zip; HF: original VIFB checkpoint.")
    p.add_argument("--source", choices=("auto", "hf", "zenodo"), default="auto")
    p.add_argument("--output-dir", type=Path, help="Override download directory")
    p.add_argument("--manifest", type=Path, help="Use a local release manifest, e.g. for a publication check")
    p.add_argument("--force", action="store_true", help="Replace a different local file after verification")
    p.add_argument("--dry-run", action="store_true", help="Print URLs for available files without fetching")
    args = p.parse_args(argv)
    if args.legacy:
        if args.source == "hf":
            name = V1_FILENAME
            directory = ROOT / "checkpoints"
            urls = [f"https://huggingface.co/FengShaner/LPIFM/resolve/{V1_HF_REVISION}/{name}"]
            size = 2105942627
            algorithm, digest = "sha256", V1_VIFB_SHA256
        else:
            name = "LPIFM_Zenodo_v1.zip"
            directory = ROOT / "release"
            urls = [f"https://zenodo.org/records/21823281/files/{name}"]
            size = 3442086551
            algorithm, digest = "md5", "3b6eb748cfebb9ca801c6b5ea120781d"
    else:
        key = args.model or "paper"
        manifest = read_manifest(args.manifest) if args.manifest else read_manifest()
        asset = manifest["assets"][key]
        if args.source != "auto" and args.source not in asset["hosts"]:
            p.exit(2, f"{key} is distributed via {', '.join(asset['hosts'])}.\n")
        if asset["status"] != "published":
            p.exit(2, f"{key}: {asset['status']}. No published compact file yet. "
                      "For the original R1 endpoints use an explicitly verified source checkpoint.\n")
        name, directory = asset["filename"], ROOT / "checkpoints"
        urls = list(sources(asset, args.source))
        algorithm, digest = "sha256", asset["published"]["sha256"]
        size = asset["published"]["size_bytes"]
    dest = (args.output_dir or directory) / name
    for url in urls:
        if args.dry_run:
            print(f"{url} -> {dest} ({algorithm}: {digest})")
            continue
        try:
            fetch(url, dest, algorithm, digest, size, args.force)
            return 0
        except FileExistsError as exc:
            p.exit(1, f"{exc}\n")
        except (OSError, ValueError, urllib.error.URLError) as exc:
            print(f"Download failed for {url}: {exc}", file=sys.stderr)
    return 0 if args.dry_run and urls else 1


if __name__ == "__main__":
    raise SystemExit(main())
