"""Prepare the full VIFB configuration, validating both public label files.

Run from the repository root. The curriculum orders methods by full-pool human
tie-aware Bradley–Terry strength.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lpifm.ranking import t_bt_vector


def load_comparisons(path):
    records = json.loads(path.read_text(encoding="utf-8"))
    labels = {}
    for record in records:
        a, b, label = record["a_path"], record["b_path"], record["label"]
        if type(label) is not int or label not in (0, 1, 2):
            raise ValueError(f"Invalid ternary label in {path}: {record!r}")
        if (a, b) in labels:
            raise ValueError(f"Duplicate comparison in {path}: {a}, {b}")
        parts_a = a.split("/")
        parts_b = b.split("/")
        if len(parts_a) != 2 or len(parts_b) != 2 or parts_a[1] != parts_b[1]:
            raise ValueError(f"Invalid or inconsistent scene paths: {a}, {b}")
        labels[a, b] = label
    return records, labels


def prepare(args):
    recipe = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    records, human = load_comparisons(args.canonical_labels)
    _, expanded = load_comparisons(args.training_labels)
    methods = sorted({p.split("/")[0] for pair in human for p in pair})
    scenes = sorted({p.split("/")[1] for pair in human for p in pair})
    if (len(human), len(methods), len(scenes)) != (6300, 25, 21):
        raise ValueError("Expected 6,300 adjudicated comparisons, 25 methods and 21 scenes")
    expected = {}
    for (a, b), label in human.items():
        if a == b or (b, a) in human:
            raise ValueError(f"Expected one orientation of each distinct-method human pair: {a}, {b}")
        expected[a, b] = label
        expected[b, a] = (1, 0, 2)[label]
    for method in methods:
        for scene in scenes:
            path = f"{method}/{scene}"
            expected[path, path] = 2
    if expanded != expected or len(expected) != 13125:
        raise ValueError("Full training rows must be the exact bidirectional human pairs and 525 self ties")

    strengths = t_bt_vector(records, [r["label"] for r in records], methods)
    order = sorted(methods, key=lambda m: (-strengths[m], m))

    ds = recipe["dataset"]
    ds.update(root="Dataset/VIFB", labels_json=args.training_labels.as_posix(),
              method_ranking=order, split_mode="all_scenes", val_ratio=0.0)
    # Compare normalized text so Git CRLF conversion on Windows preserves identity.
    ds["labels_text_sha256"] = hashlib.sha256(
        args.training_labels.read_text(encoding="utf-8").rstrip("\n").encode("utf-8")
    ).hexdigest()
    ds.pop("test_labels_json", None)
    recipe["system"]["seed"] = 200
    recipe["input_pixels"] = {
        "dataset": "reference/vifb_pixels",
        "encoding": "historical RGB in lossless PNG",
        "manifest_sha256": "bbcc923a5a80b8398a46a51c622cc15aa455595d54b6e9d48b21a1aaeedca353",
    }
    recipe["training"]["epochs"] = 60
    recipe["training"].setdefault("early_stopping", {})["enabled"] = False
    recipe.setdefault("inference", {}).update(
        tie_threshold_t=0.30, calibration_temperature_Tcal=1.0, model_variant="base"
    )
    recipe["output"].update(directory="outputs/lpifm_vifb_full_e60", use_timestamp=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(recipe, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"{args.output}: 21 scenes, 25 methods, 6,300 human comparisons, 13,125 training rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=Path("configs/lpifm_vifb_baseline_v1.yaml"),
                        help="Baseline training configuration to adapt for the full VIFB pool")
    parser.add_argument("--canonical-labels", type=Path, default=Path("Dataset/VIFB/VIFB_labels_all_images_all_methods_pairwise.json"))
    parser.add_argument("--training-labels", type=Path, default=Path("Dataset/VIFB/VIFB_labels_full_labels.json"))
    parser.add_argument("--output", type=Path, default=Path("configs/lpifm_vifb_full_e60.yaml"))
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
