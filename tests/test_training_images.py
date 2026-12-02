import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from lpifm.dataset import build_default_transform
from train import build_training_dataset


class TrainingImageTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.expected = {}
        transform = build_default_transform(32)
        folders = {"ir": "IR", "vi": "VI", "a": "A", "b": "B"}
        for i, (key, folder) in enumerate(folders.items()):
            (root / folder).mkdir()
            image = Image.new("RGB", (48, 40), (32 * i, 20 + i, 210 - i))
            image.save(root / folder / "scene.png")
            self.expected[key] = transform(image)
        labels = root / "labels.json"
        labels.write_text(json.dumps([dict(a_path="A/scene.png", b_path="B/scene.png", label=1)]))
        self.config = {"root": str(root), "labels_json": str(labels), "image_size": 32}

    def test_disabled_or_omitted_augmentation_transforms_each_image(self):
        for options in ({"augment": {"enabled": False}}, {}):
            with self.subTest(options=options):
                dataset = build_training_dataset({**self.config, **options})
                sample = dataset[0]
                self.assertIsNone(dataset.joint_transform)
                self.assertEqual(sample["label"].item(), 1)
                for key, expected in self.expected.items():
                    torch.testing.assert_close(sample[key], expected, rtol=0, atol=0)

    def test_enabled_augmentation_loads_four_images_together(self):
        dataset = build_training_dataset({**self.config, "augment": {"enabled": True}})
        self.assertIsNotNone(dataset.joint_transform)
        sample = dataset[0]
        self.assertEqual(sample["label"].item(), 1)
        for key in self.expected:
            self.assertEqual(tuple(sample[key].shape), (3, 32, 32))
