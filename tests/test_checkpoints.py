import contextlib
import io
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checkpoint_utils import atomic_save, capture_rng_state, load_latest, restore_rng_state


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def state(self, epoch):
        return dict(epoch=epoch, model_state={}, optimizer_state={},
                    scheduler_state={}, scaler_state={})

    def test_rotation_and_corrupt_latest_recovery(self):
        path = self.folder / 'last.pth'
        atomic_save(self.state(0), path, backup=True)
        atomic_save(self.state(1), path, backup=True)
        self.assertEqual(load_latest(self.folder)[0]['epoch'], 1)
        path.write_bytes(b'interrupted or corrupt file')
        with contextlib.redirect_stdout(io.StringIO()):
            state, loaded_path = load_latest(self.folder)
        self.assertEqual(state['epoch'], 0)
        self.assertEqual(loaded_path.name, 'last_previous.pth')

    def test_failed_write_preserves_latest(self):
        path = self.folder / 'last.pth'
        atomic_save(self.state(2), path, backup=True)
        def fail(state, stream):
            stream.write(b'incomplete')
            raise OSError('simulated disk write failure')
        with patch('checkpoint_utils.torch.save', side_effect=fail):
            with self.assertRaises(OSError):
                atomic_save(self.state(3), path, backup=True)
        self.assertEqual(load_latest(self.folder)[0]['epoch'], 2)
        self.assertFalse(path.with_name('last.pth.tmp').exists())

    def test_periodic_recovery_ignores_unfinished_file(self):
        atomic_save(self.state(5), self.folder / 'checkpoint_epoch_5.pth')
        atomic_save(self.state(10), self.folder / 'checkpoint_epoch_10.pth')
        (self.folder / 'last.pth.tmp').write_bytes(b'not complete')
        state, _ = load_latest(self.folder)
        self.assertEqual(state['epoch'], 10)

    def test_no_checkpoint_and_all_corrupt(self):
        self.assertEqual(load_latest(self.folder), (None, None))
        (self.folder / 'last.pth').write_bytes(b'broken')
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
            load_latest(self.folder)

    def test_random_states_restore(self):
        state = capture_rng_state()
        expected = (random.random(), np.random.rand(), torch.rand(3))
        restore_rng_state(state)
        self.assertEqual(random.random(), expected[0])
        self.assertEqual(np.random.rand(), expected[1])
        torch.testing.assert_close(torch.rand(3), expected[2], rtol=0, atol=0)

    def test_trainer_checkpoints_include_optimizer_and_resume_next_update(self):
        from main import Trainer
        trainer = Trainer.__new__(Trainer)
        trainer.model = torch.nn.Linear(2, 1)
        trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=0.01)
        trainer.scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, 2)
        trainer.scaler = torch.amp.GradScaler('cuda', enabled=False)
        trainer.work_dir = self.folder
        trainer.args = {'num_epoch': 100}
        trainer.best_acc, trainer.best_epoch, trainer.current_exact = 12.5, 0, 1.0
        trainer.steps_per_epoch = 1
        x = torch.ones(2, 2)
        def step(model, optimizer):
            optimizer.zero_grad()
            model(x).square().mean().backward()
            optimizer.step()
        step(trainer.model, trainer.optimizer)
        trainer.scheduler.step()
        trainer.save_checkpoint(0, is_best=True, periodic=True)
        for name in ('last.pth', 'best_model.pth', 'checkpoint_epoch_0.pth'):
            state = torch.load(self.folder / name, weights_only=False)
            self.assertTrue({'config', 'rng_state', 'optimizer_state', 'scheduler_state',
                             'scaler_state', 'current_exact'}.issubset(state))
        restored = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(restored.parameters(), lr=0.01)
        restored.load_state_dict(state['model_state'])
        optimizer.load_state_dict(state['optimizer_state'])
        step(trainer.model, trainer.optimizer)
        step(restored, optimizer)
        for expected, actual in zip(trainer.model.parameters(), restored.parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
