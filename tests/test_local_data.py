"""Regression checks for local datasets, without downloading any model/data."""
import argparse
import contextlib
import io
import pickle
from pathlib import Path
import tempfile
import unittest

import numpy as np

from feeders.feeder_ntu import Feeder, custom_collate_fn
from run_ntu120 import ROOT, build_config, check_dataset, main


class LocalDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.x = np.arange(4 * 8 * 150, dtype=np.float32).reshape(4, 8, 150)
        self.y = np.eye(120, dtype=np.float32)[:4]

    def write_data(self, path, compressed=False, x=None):
        writer = np.savez_compressed if compressed else np.savez
        writer(path, x_train=self.x if x is None else x, y_train=self.y,
               x_test=self.x[:2], y_test=self.y[:2])

    def feeder(self, path, **kwargs):
        return Feeder(str(path), use_mmap=True, mmap_dir=str(self.folder / 'cache'),
                      concepts_csv=str(ROOT / 'concepts' / 'ntu_rgbd_60_120.csv'),
                      remove_null_concept=False, window_size=4, p_interval=[1], **kwargs)

    def close_map(self, feeder):
        # Windows cannot remove files that still have open memory maps.
        self.addCleanup(feeder.data._mmap.close)

    def test_stored_npz_maps_source_without_copy(self):
        path = self.folder / 'NTU120_CSet.npz'
        self.write_data(path)
        feeder = self.feeder(path)
        self.close_map(feeder)
        self.assertIsInstance(feeder.data, np.memmap)
        self.assertEqual(Path(feeder.data.filename), path)
        self.assertFalse(feeder.data.flags.writeable)
        np.testing.assert_array_equal(feeder.data.transpose(0, 2, 4, 3, 1).reshape(4, 8, 150), self.x)
        self.assertFalse((self.folder / 'cache').exists())
        batch = custom_collate_fn([feeder[0], feeder[1]])
        self.assertEqual(tuple(batch[0].shape), (2, 3, 4, 25, 2))
        self.assertEqual(tuple(batch[2]['full_body'].shape), (2, 53))
        self.assertEqual(tuple(batch[2]['temporal'].shape), (2, 21))

    def test_fortran_order_is_preserved(self):
        path = self.folder / 'fortran.npz'
        self.write_data(path, x=np.asfortranarray(self.x))
        feeder = self.feeder(path)
        self.close_map(feeder)
        np.testing.assert_array_equal(feeder.data.transpose(0, 2, 4, 3, 1).reshape(4, 8, 150), self.x)

    def test_windows_pickle_reopens_map_without_serializing_skeletons(self):
        path = self.folder / 'workers.npz'
        self.write_data(path)
        feeder = self.feeder(path)
        self.close_map(feeder)
        self.assertIsNone(feeder.__getstate__()['data'])
        restored = pickle.loads(pickle.dumps(feeder))
        self.close_map(restored)
        self.assertIsInstance(restored.data, np.memmap)
        np.testing.assert_array_equal(restored.data, feeder.data)
        self.assertEqual(restored.prompts_by_part, feeder.prompts_by_part)

    def test_compressed_cache_distinguishes_same_filenames(self):
        paths = [self.folder / name / 'NTU120_CSet.npz' for name in ('first', 'second')]
        for index, path in enumerate(paths):
            path.parent.mkdir()
            self.write_data(path, compressed=True, x=self.x + index)
        feeders = [self.feeder(path) for path in paths]
        for feeder in feeders:
            self.close_map(feeder)
        self.assertNotEqual(feeders[0].data.filename, feeders[1].data.filename)
        self.assertEqual(feeders[1].data[0, 0, 0, 0, 0], self.x[0, 0, 0] + 1)
        cached = self.feeder(paths[0])
        self.close_map(cached)
        self.assertEqual(cached.data.filename, feeders[0].data.filename)

    def test_selected_split_only_needs_one_npz_and_no_raw_data(self):
        path = self.folder / 'NTU120_CSet.npz'
        self.write_data(path)
        with contextlib.redirect_stdout(io.StringIO()):
            status = main(['--data-dir', str(self.folder), '--batch-size', '2', '--check-only'])
        self.assertEqual(status, 0)
        self.assertEqual(list(self.folder.iterdir()), [path])

    def test_bad_label_shape_is_rejected(self):
        path = self.folder / 'bad.npz'
        np.savez(path, x_train=self.x, y_train=self.y[:, :60],
                 x_test=self.x[:2], y_test=self.y[:2])
        with self.assertRaisesRegex(ValueError, 'y_train'):
            check_dataset(path)

    def test_missing_data_fails_without_creating_outputs(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            main(['--data-dir', str(self.folder), '--check-only'])
        self.assertEqual(raised.exception.code, 1)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_config_overrides_both_feeders(self):
        args = argparse.Namespace(split='xsub', stream='bone_vel', batch_size=2,
                                  epochs=10, gcn_lr=1e-3, save_interval=0,
                                  work_dir=str(self.folder / 'run'), mmap_dir=str(self.folder / 'cache'))
        path = self.folder / 'NTU120_CSub.npz'
        cfg = build_config(args, path)
        self.assertEqual(cfg['num_epoch'], 10)
        self.assertEqual(cfg['gcn_lr'], 1e-3)
        self.assertEqual(cfg['num_worker'], 4)
        for key in ('train_feeder_args', 'test_feeder_args'):
            self.assertEqual(cfg[key]['data_path'], str(path))
            self.assertTrue(cfg[key]['use_mmap'])
            self.assertTrue(cfg[key]['bone'])
            self.assertTrue(cfg[key]['vel'])


if __name__ == '__main__':
    unittest.main()
