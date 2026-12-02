"""CPU-only checks for VIFB insertion and reference validation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from lpifm.insertion import comparison_id, insert_rank, insertion_pairs, load_reference
from lpifm.release_assets import resolve_insertion_checkpoint


class VifbInsertionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.human, cls.methods, cls.scenes = load_reference()

    def test_reference_integrity(self):
        self.assertEqual((len(self.human), len(self.methods), len(self.scenes)), (6300, 25, 21))
        altered = [dict(r) for r in self.human]
        altered[0]["label"] = (altered[0]["label"] + 1) % 3
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "changed.json"
            path.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "differ"):
                load_reference(path)
            path.write_text(json.dumps([*altered[1:], altered[-1]]))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_reference(path)

    def test_complete_insert(self):
        preds = [dict(a_path=f"Candidate/{s}.png", b_path=f"{m}/{s}.jpg", label=2, d_cal=0.0)
                 for s in self.scenes for m in self.methods]
        rows, strengths = insert_rank(self.human, preds, self.methods, self.scenes, "Candidate")
        self.assertEqual(len(rows), 6825)
        self.assertEqual([r["source"] for r in rows].count("lpifm"), 525)
        self.assertEqual(len(strengths), 26)
        self.assertAlmostEqual(sum(strengths.values()), 1.0)
        with self.assertRaisesRegex(ValueError, "Missing"):
            insert_rank(self.human, preds[1:], self.methods, self.scenes, "Candidate")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            insert_rank(self.human, [*preds[1:], preds[-1]], self.methods, self.scenes, "Candidate")
        with self.assertRaisesRegex(ValueError, "integer"):
            insert_rank(self.human, [dict(preds[0], label=True), *preds[1:]], self.methods, self.scenes, "Candidate")

    def test_resolve_images(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            candidate = Path(tmp) / "New"
            candidate.mkdir()
            for m in ["A", "B", "IR", "VI"]:
                (root / m).mkdir(parents=True)
                (root / m / "scene.jpg").touch()
            self.assertRaisesRegex(FileNotFoundError, "scene", insertion_pairs, root, str(candidate), ["A", "B"], ["scene"])
            (candidate / "scene.PNG").touch()
            name, pairs = insertion_pairs(root, str(candidate), ["A", "B"], ["scene"])
            self.assertEqual(name, "New")
            self.assertEqual(pairs[0]["a_path"], "New/scene.PNG")
            self.assertEqual(Path(pairs[0]["ir_image_path"]).name, "scene.jpg")
            self.assertEqual(Path(pairs[0]["a_image_path"]), (candidate / "scene.PNG").resolve())
            self.assertEqual(len(pairs), 2)
            (candidate / "scene.tif").touch()
            self.assertRaisesRegex(ValueError, "Ambiguous", insertion_pairs, root, str(candidate), ["A", "B"], ["scene"])
            self.assertRaisesRegex(ValueError, "unique", insertion_pairs, root, "IR", ["A", "B"], ["scene"])

    def test_official_checkpoint_identity(self):
        with self.assertRaisesRegex(ValueError, "full checkpoint"):
            resolve_insertion_checkpoint(model="paper")
        with TemporaryDirectory() as tmp:
            renamed = Path(tmp) / "lpifm_vifb_full_e60_base.pt"
            renamed.write_bytes(b"other model")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                resolve_insertion_checkpoint(ckpt=renamed)

    def test_comparison_orientation(self):
        for label, swapped in ((0, 1), (1, 0), (2, 2)):
            direct = dict(a_path="A/scene.jpg", b_path="B/scene.png", label=label)
            reverse = dict(a_path="B/scene.png", b_path="A/scene.jpg", label=swapped)
            self.assertEqual(comparison_id(direct), (("scene", "A", "B"), label))
            self.assertEqual(comparison_id(reverse), comparison_id(direct))


if __name__ == "__main__":
    unittest.main()
