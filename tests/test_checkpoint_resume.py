import unittest
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from train import restore_best_accuracy, save_epoch_checkpoints


class CheckpointResumeTests(unittest.TestCase):
    def test_resume_keeps_peak_after_lower_validation_score(self):
        for strategy in ("single", "multiple"):
            with self.subTest(strategy=strategy), TemporaryDirectory() as tmp:
                directory = Path(tmp)
                state = dict(epoch=1, val_acc=0.90, best_val_acc=0.80, model_state_dict={"w": torch.tensor(1)})
                save_epoch_checkpoints(state, directory, strategy, lambda _: None)
                latest = directory / "latest_checkpoint.pt"
                previous = torch.load(latest, weights_only=True)
                self.assertEqual(previous["best_val_acc"], 0.90)
                best, = directory.glob("best*.pt")

                previous["best_val_acc"] = 0.80
                previous["val_acc"] = 0.80
                best_score = restore_best_accuracy(previous, directory, strategy)
                next_state = dict(epoch=2, val_acc=0.85, best_val_acc=best_score,
                                  model_state_dict={"w": torch.tensor(2)})
                save_epoch_checkpoints(next_state, directory, strategy, lambda _: None)
                self.assertEqual(torch.load(latest, weights_only=True)["best_val_acc"], 0.90)
                self.assertEqual(list(directory.glob("best*.pt")), [best])
                self.assertEqual(torch.load(best, weights_only=True)["model_state_dict"]["w"].item(), 1)

    def test_peak_in_latest_restores_missing_best_file(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            state = dict(epoch=1, val_acc=0.90, best_val_acc=0.80)
            self.assertEqual(restore_best_accuracy(state, directory, "single"), 0.90)
            self.assertEqual(torch.load(directory / "best_checkpoint.pt", weights_only=True)["best_val_acc"], 0.90)

    def test_interruption_between_best_and_latest(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            latest = directory / "latest_checkpoint.pt"
            save_epoch_checkpoints(dict(epoch=1, val_acc=0.80, best_val_acc=0.0),
                                   directory, "single", lambda _: None)
            replace = os.replace

            def interrupt_latest(source, destination):
                if destination == latest:
                    raise OSError("interrupted")
                replace(source, destination)

            with patch("train.os.replace", side_effect=interrupt_latest), self.assertRaises(OSError):
                save_epoch_checkpoints(dict(epoch=2, val_acc=0.90, best_val_acc=0.80),
                                       directory, "single", lambda _: None)
            previous = torch.load(latest, weights_only=True)
            self.assertEqual(previous["epoch"], 1)
            self.assertEqual(restore_best_accuracy(previous, directory, "single"), 0.90)
            self.assertFalse(list(directory.glob("*.pending")))
