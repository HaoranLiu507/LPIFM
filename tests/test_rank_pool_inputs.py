import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from lpifm.rank_pool import main, resolve_extra_method_dirs


class RankPoolInputTests(unittest.TestCase):
    def test_all_methods_excludes_selected_source_directories(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            for name in ("infrared", "visible", "A", "B"):
                folder = root / name
                folder.mkdir(parents=True)
                (folder / "scene.png").touch()
            output = Path(tmp) / "results"
            model = SimpleNamespace(variant="base", config_source="checkpoint")
            with patch("lpifm.inference.load_frozen_model", return_value=model), \
                 patch("lpifm.inference.forward_pairs", return_value=([0.0], [2])), \
                 redirect_stdout(io.StringIO()):
                main(["--dataset_root", str(root), "--ir_dirname", "infrared",
                      "--vi_dirname", "visible", "--methods", "all", "--ckpt", "paper.pt",
                      "--output_dir", str(output)])
            result = json.loads((output / "pairwise_decisions.json").read_text())
            self.assertEqual(result["methods"], ["A", "B"])
            self.assertEqual(result["n_pairs"], 1)

    def test_extra_method_name_collision_preserves_both_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "pool"
            existing = root / "Fusion"
            external = Path(tmp) / "other" / "Fusion"
            for folder, image in [(existing, b"old"), (external, b"new")]:
                folder.mkdir(parents=True)
                (folder / "scene.png").write_bytes(image)
            self.assertEqual(resolve_extra_method_dirs(root, [str(existing), "Fusion"]), ["Fusion"])
            with self.assertRaisesRegex(ValueError, "already in use"):
                resolve_extra_method_dirs(root, [str(external)])
            self.assertEqual((existing / "scene.png").read_bytes(), b"old")
            self.assertEqual((external / "scene.png").read_bytes(), b"new")
