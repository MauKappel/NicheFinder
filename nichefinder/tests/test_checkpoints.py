import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn

from nichefinder.checkpoints import load_fold_checkpoint


class TrainerWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model


class FoldCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name) / "model.pt"
        torch.manual_seed(7)
        self.source = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 1))
        self.source(torch.randn(8, 3))  # Include non-default running-stat buffers.
        self.source.eval()
        self.target = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 1))

    def assert_restores_predictions(self, state):
        inputs = torch.randn(8, 3)
        torch.save(state, self.path)
        load_fold_checkpoint(self.target, self.path, "cpu")
        self.assertFalse(self.target.training)
        for key, value in self.source.state_dict().items():
            self.assertTrue(torch.equal(value, self.target.state_dict()[key]), key)
        torch.testing.assert_close(self.source(inputs), self.target(inputs), rtol=0, atol=0)

    def test_legacy_trainer_wrapped_checkpoint_restores_weights_and_buffers(self):
        self.assert_restores_predictions(TrainerWrapper(self.source).state_dict())

    def test_unwrapped_checkpoint_restores_weights_and_buffers(self):
        self.assert_restores_predictions(self.source.state_dict())

    def test_parallel_trainer_wrapped_checkpoint(self):
        wrapper = nn.Module()
        wrapper.module = TrainerWrapper(self.source)
        self.assert_restores_predictions(wrapper.state_dict())

    def test_incompatible_checkpoints_fail_instead_of_evaluating(self):
        original = self.source.state_dict()
        missing = OrderedDict(original)
        missing.pop("0.weight")
        unexpected = OrderedDict(original, extra=torch.ones(1))
        wrong_shape = OrderedDict(original)
        wrong_shape["0.weight"] = torch.zeros(1, 1)
        no_matching_keys = OrderedDict(("unrelated." + k, v) for k, v in original.items())
        for state in (missing, unexpected, wrong_shape, no_matching_keys, OrderedDict()):
            with self.subTest(keys=list(state)):
                torch.save(state, self.path)
                with self.assertRaisesRegex(RuntimeError, "Incompatible fold checkpoint.*model.pt"):
                    load_fold_checkpoint(self.target, self.path, "cpu")

    def test_missing_checkpoint_fails(self):
        with self.assertRaisesRegex(FileNotFoundError, "Fold checkpoint missing"):
            load_fold_checkpoint(self.target, self.path, "cpu")

    def test_legitimate_model_prefix_is_preserved(self):
        source = TrainerWrapper(self.source)
        target = TrainerWrapper(self.target)
        torch.save(source.state_dict(), self.path)
        load_fold_checkpoint(target, self.path, "cpu")
        for key, value in source.state_dict().items():
            self.assertTrue(torch.equal(value, target.state_dict()[key]), key)


if __name__ == "__main__":
    unittest.main()
