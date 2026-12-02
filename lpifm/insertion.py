"""Insert one method into the adjudicated VIFB reference pool."""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path
from typing import Sequence

from lpifm.ranking import t_bt_vector

REFERENCE_JSON = (
    Path(__file__).resolve().parents[1] / "Dataset" / "VIFB"
    / "VIFB_labels_all_images_all_methods_pairwise.json"
)
# Digest of sorted, oriented (scene, method A, method B, label) rows. This
# authenticates the scientific content independent of JSON format or CRLF.
REFERENCE_DIGEST = "24423b3247387f1f4086db1b1027374c3826273f91795368bd7226643cfbc17a"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def comparison_id(row: dict, field: str = "label") -> tuple[tuple[str, str, str], int]:
    """Canonical comparison identity and ternary label, including swapped rows."""
    methods = []
    scenes = []
    for key in ("a_path", "b_path"):
        parts = row[key].replace("\\", "/").split("/")
        if len(parts) != 2 or not all(parts) or parts[0] in {".", ".."}:
            raise ValueError(f"Expected Method/scene.ext, got {row[key]!r}")
        methods.append(parts[0])
        scenes.append(Path(parts[1]).stem)
    if scenes[0] != scenes[1] or not scenes[0] or methods[0] == methods[1]:
        raise ValueError(f"Expected distinct methods on one scene: {row}")
    if row.get("scene", scenes[0]) != scenes[0]:
        raise ValueError(f"Conflicting scene ID: {row}")
    label = row[field]
    if type(label) is not int or label not in (0, 1, 2):
        raise ValueError(f"Expected an integer A/B/Tie label (0/1/2), got {label!r}")
    a, b = methods
    if a > b:
        a, b = b, a
        label = (1, 0, 2)[label]
    return (scenes[0], a, b), label


def load_reference(path: Path = REFERENCE_JSON) -> tuple[list[dict], list[str], list[str]]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or len(rows) != 6300:
        raise ValueError("Expected exactly 6,300 unordered VIFB human comparisons")
    canonical = {}
    for row in rows:
        key, label = comparison_id(row)
        if key in canonical:
            raise ValueError(f"Duplicate human comparison: {key}")
        canonical[key] = label
    content = "".join(
        f"{scene}\t{a}\t{b}\t{canonical[scene, a, b]}\n"
        for scene, a, b in sorted(canonical)
    )
    if hashlib.sha256(content.encode()).hexdigest() != REFERENCE_DIGEST:
        raise ValueError(f"Human labels differ from the official VIFB reference: {path}")
    methods = sorted({m for _, a, b in canonical for m in (a, b)})
    scenes = sorted({scene for scene, _, _ in canonical})
    return rows, methods, scenes


def _images_by_scene(folder: Path, scenes: Sequence[str]) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing image directory: {folder}")
    images = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS and path.stem in scenes:
            if path.stem in images:
                raise ValueError(f"Ambiguous scene {path.stem}: {images[path.stem]} and {path}")
            images[path.stem] = path
    missing = sorted(set(scenes) - images.keys())
    if missing:
        raise FileNotFoundError(f"Missing scene(s) in {folder}: {', '.join(missing)}")
    return images


def insertion_pairs(root: Path, candidate: str, methods: list[str], scenes: list[str],
                    ir_dir: str = "IR", vi_dir: str = "VI") -> tuple[str, list[dict]]:
    """Resolve images by exact scene stem; the candidate can be outside the root."""
    candidate_path = Path(candidate)
    if not candidate_path.is_absolute() and (root / candidate_path).is_dir():
        candidate_path = root / candidate_path
    candidate_path = candidate_path.resolve()
    name = candidate_path.name
    reserved = [*methods, "IR", "VI", Path(ir_dir).name, Path(vi_dir).name]
    if not name or name.casefold() in {method.casefold() for method in reserved}:
        raise ValueError(f"Choose a unique new method folder name: {name!r}")
    new = _images_by_scene(candidate_path, scenes)
    ir = _images_by_scene(root / ir_dir, scenes)
    vi = _images_by_scene(root / vi_dir, scenes)
    baseline = {m: _images_by_scene(root / m, scenes) for m in methods}
    pairs = []
    for scene in scenes:
        for method in methods:
            pairs.append({
                "a_path": f"{name}/{new[scene].name}",
                "b_path": f"{method}/{baseline[method][scene].name}",
                "scene": scene,
                "a_image_path": str(new[scene]),
                "ir_image_path": str(ir[scene]),
                "vi_image_path": str(vi[scene]),
            })
    return name, pairs


def insert_rank(reference: Sequence[dict], predictions: Sequence[dict], methods: Sequence[str],
                scenes: Sequence[str], candidate: str) -> tuple[list[dict], dict[str, float]]:
    """Fit a complete graph from reference-only human labels and candidate-only predictions."""
    refs = set(methods)
    if candidate in refs or len(refs) != len(methods):
        raise ValueError("Candidate and reference method names must be unique")
    human_keys = {(s, a, b) for s in scenes for a, b in combinations(sorted(refs), 2)}
    model_keys = {(s, *sorted((candidate, m))) for s in scenes for m in refs}
    records = []
    for rows, expected, origin in ((reference, human_keys, "human"), (predictions, model_keys, "lpifm")):
        for row in rows:
            key, _ = comparison_id(row)
            if key not in expected:
                raise ValueError(f"Duplicate or unexpected {origin} comparison: {key}")
            expected.remove(key)
            record = {k: row[k] for k in ("a_path", "b_path", "label")}
            record.update(scene=key[0], source=origin)
            if origin == "lpifm" and "d_cal" in row:
                record["d_cal"] = row["d_cal"]
            records.append(record)
        if expected:
            raise ValueError(f"Missing {len(expected)} {origin} comparison(s), first: {min(expected)}")
    strengths = t_bt_vector(records, [r["label"] for r in records], [*methods, candidate])
    return records, strengths
