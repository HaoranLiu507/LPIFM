"""Prepare the 25-method VIFB reference pool and bind it to historical decoded RGB."""
import argparse
import hashlib
import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

MANIFEST = Path(__file__).resolve().parents[1] / 'configs/vifb_reference_pixels.json'
HISTORICAL_SHA = 'bbcc923a5a80b8398a46a51c622cc15aa455595d54b6e9d48b21a1aaeedca353'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rgb_info(source):
    with Image.open(source) as im:
        converted = im.convert('RGB')
        return converted.width, converted.height, digest(converted.tobytes())


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', newline='\n', dir=path.parent, delete=False) as out:
        json.dump(data, out, indent=2, ensure_ascii=False)
        out.write('\n')
    Path(out.name).replace(path)


def _match_scenes(root, data, ir_dir, vi_dir, rgb_field):
    sources = {'IR': ir_dir, 'VI': vi_dir}
    folders = {}
    for entry in data['files']:
        folder, name = entry['path'].split('/')
        if folder not in folders:
            full = root / sources.get(folder, folder)
            index = {}
            for image_path in full.iterdir():
                if image_path.is_file() and image_path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}:
                    index.setdefault(image_path.stem, []).append(image_path)
            folders[folder] = index
        paths = folders[folder].get(Path(name).stem, [])
        if len(paths) != 1:
            raise ValueError(f"Missing or ambiguous reference image: {entry['path']}")
        expected = (entry['width'], entry['height'], entry[rgb_field])
        if rgb_info(paths[0]) != expected:
            raise ValueError(f"Reference RGB differs: {entry['path']}")


def _historical_reference(root, data):
    lock_file = root / 'verification' / 'files.json'
    if not lock_file.is_file():
        return False
    raw = lock_file.read_bytes()
    if digest(raw) != HISTORICAL_SHA:
        raise ValueError('R1 historical manifest SHA-256 mismatch')
    images = {e['relative'].replace(chr(92), '/'): e for e in json.loads(raw)['files'] if e['kind'] == 'image'}
    if set(images) != {e['path'] for e in data['files']} or len(images) != 567:
        raise ValueError('R1 image membership mismatch')
    for rel, entry in images.items():
        if digest((root / rel).read_bytes()) != entry['cache_sha256']:
            raise ValueError(f'Historical cache differs: {rel}')
    return True


def _verify(root, manifest, require_historical, ir_dir='IR', vi_dir='VI'):
    root = Path(root)
    data = json.loads(Path(manifest).read_text(encoding='utf-8'))
    if ir_dir == 'IR' and vi_dir == 'VI' and _historical_reference(root, data):
        return {'basis': 'R1 frozen files', 'images': 567, 'historical_manifest_sha256': HISTORICAL_SHA}
    certified = data.get('certified_historical_manifest_sha256') == HISTORICAL_SHA
    if require_historical and not certified:
        raise ValueError('Historical RGB is awaiting certification. Run certify with the R1 frozen cache or use that cache directly.')
    _match_scenes(root, data, ir_dir, vi_dir, 'historical_rgb_sha256' if certified else 'rgb_sha256')
    if certified:
        return {'basis': 'R1 certified decoded RGB', 'images': len(data['files']), 'historical_manifest_sha256': HISTORICAL_SHA}
    return {'basis': 'published reference RGB; historical comparison pending', 'images': len(data['files']), 'archive_sha256': data['archive_sha256']}


def verify_reference_pixels(root, manifest=MANIFEST):
    return _verify(root, manifest, require_historical=True)


def verify_benchmark_images(root, ir_dir='IR', vi_dir='VI'):
    return _verify(root, MANIFEST, False, ir_dir, vi_dir)


def reference_image(raw, entry):
    """Decode a pinned archive member to its certified RGB pixels."""
    expected = (entry['width'], entry['height'])
    rgb_hash = entry.get('historical_rgb_sha256', entry['rgb_sha256'])
    with Image.open(io.BytesIO(raw)) as source:
        image = source.convert('RGB')
    if image.size == expected and digest(image.tobytes()) == rgb_hash:
        return image
    # Some Pillow builds use a different JPEG implementation. Torchvision is
    # already a runtime dependency and provides a second CPU JPEG decoder.
    try:
        import torch
        from torchvision.io import ImageReadMode, decode_jpeg

        encoded = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        decoded = decode_jpeg(encoded, mode=ImageReadMode.RGB)
        image = Image.fromarray(decoded.permute(1, 2, 0).contiguous().numpy())
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        raise ValueError(f"Cannot reproduce the reference pixels for {entry['path']}. Install a libjpeg-turbo build of Pillow or torchvision.") from exc
    if image.size != expected or digest(image.tobytes()) != rgb_hash:
        raise ValueError(f"JPEG decoders did not reproduce the certified RGB at {entry['path']}. Install a libjpeg-turbo build of Pillow.")
    return image


def prepare(archive, destination, data):
    if digest(archive.read_bytes()) != data['archive_sha256']:
        raise ValueError('Unexpected archive SHA-256 (use Zenodo record 14921833).')
    if destination.exists():
        raise FileExistsError(f'Specify a new output folder: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='vifb-', dir=destination.parent))
    try:
        with zipfile.ZipFile(archive) as z:
            for e in data['files']:
                raw = z.read(e['member'])
                if digest(raw) != e['sha256']:
                    raise ValueError(f"Image differs: {e['member']}")
                path = staging / e['path']
                path.parent.mkdir(parents=True, exist_ok=True)
                # The original filenames are keys in the published label JSON.
                # Lossless storage makes those pixels independent of the JPEG
                # decoder later used by the training or inference environment.
                reference_image(raw, e).save(path, format='PNG', compress_level=1)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f"Prepared {len(data['files'])} images in {destination}")


def certify(historical, candidate, output, data):
    raw = (historical / 'verification/files.json').read_bytes()
    if digest(raw) != HISTORICAL_SHA:
        raise ValueError('Historical manifest SHA-256 differs from the pinned VIFB reference manifest.')
    images = {e['relative'].replace('\\', '/'): e for e in json.loads(raw)['files'] if e['kind']=='image'}
    if set(images) != {e['path'] for e in data['files']} or len(images) != 567:
        raise ValueError('Historical manifest and expected 567 image paths differ.')
    mismatch = []
    for e in data['files']:
        official = historical / e['path']
        if digest(official.read_bytes()) != images[e['path']]['cache_sha256']:
            raise ValueError(f"Damaged historical file: {e['path']}")
        gold = rgb_info(official)
        actual = rgb_info(candidate / e['path'])
        if gold != actual:
            mismatch.append(e['path'])
        e['width'], e['height'], e['historical_rgb_sha256'] = gold
    if mismatch:
        raise ValueError(f'{len(mismatch)}/567 decoded images differ; use verified historical cache for replication. First: {mismatch[:10]}')
    data['certified_historical_manifest_sha256'] = HISTORICAL_SHA
    write_json(output, data)
    print(f'Certified all 567 historical RGB arrays. Wrote {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    fetch = sub.add_parser('prepare'); fetch.add_argument('--archive', type=Path, required=True); fetch.add_argument('--output', type=Path, required=True)
    bind = sub.add_parser('certify'); bind.add_argument('--historical-root', type=Path, required=True); bind.add_argument('--root', type=Path, required=True); bind.add_argument('--output-manifest', type=Path, required=True)
    verify = sub.add_parser('verify'); verify.add_argument('--root', type=Path, required=True); verify.add_argument('--manifest', type=Path, default=MANIFEST)
    args = parser.parse_args()
    data = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if args.mode == 'prepare':
        prepare(args.archive, args.output, data)
    elif args.mode == 'certify':
        certify(args.historical_root, args.root, args.output_manifest, data)
    else:
        print(json.dumps(verify_reference_pixels(args.root,args.manifest)))


if __name__ == '__main__':
    main()
