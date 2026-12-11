import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import run_all_ntu120 as queue


class RunAllTests(unittest.TestCase):
    def run_queue(self, latest, exit_code=0):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('NTU120_CSet.npz', 'NTU120_CSub.npz'):
                (root / name).touch()
            process = MagicMock()
            process.__enter__.return_value = process
            process.pid = 42
            process.wait.return_value = exit_code
            with patch.object(queue, 'ROOT', root), \
                 patch('sys.argv', ['run_all_ntu120.py', '--data-dir', folder]), \
                 patch('checkpoint_utils.load_latest', side_effect=latest), \
                 patch.object(queue.subprocess, 'Popen', return_value=process) as launch, \
                 contextlib.redirect_stdout(io.StringIO()):
                result = queue.main()
            return result, json.loads((root/'work_dir/ntu120/all_runs_status.json').read_text()), launch.call_count

    def test_completed_runs_are_skipped(self):
        result, status, launches = self.run_queue([({'epoch': 99}, None)] * 8)
        self.assertEqual((result, status['status'], launches), (0, 'complete', 0))

    def test_all_eight_run_and_verify_completed_checkpoints(self):
        states = [(None, None), ({'epoch': 99}, None)] * 8
        result, status, launches = self.run_queue(states)
        self.assertEqual((result, status['status'], launches), (0, 'complete', 8))
        self.assertTrue(all(job['status']=='complete' for job in status['jobs']))

    def test_first_failure_stops_queue(self):
        result, status, launches = self.run_queue([(None, None)], exit_code=1)
        self.assertEqual((result, status['status'], launches), (1, 'failed', 1))
        self.assertEqual(status['jobs'][1]['status'], 'pending')


if __name__ == '__main__':
    unittest.main()
