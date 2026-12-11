import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from progress_utils import save_progress


class ProgressTests(unittest.TestCase):
    def test_measured_accuracy_is_distinct_from_training_completion(self):
        with tempfile.TemporaryDirectory() as folder:
            metrics = dict(action_top1_pct=50.0, spatial_accuracy_pct=80.0,
                           temporal_accuracy_pct=60.0, concept_exact_match_pct=12.0)
            with contextlib.redirect_stdout(io.StringIO()):
                report = save_progress(folder, 10, 100, metrics, 53, 21)
            self.assertEqual(report['progress_pct'], 10)
            self.assertAlmostEqual(report['concept_accuracy_pct'], (80*53+60*21)/74)
            self.assertEqual(report['concept_exact_match_pct'], 12)
            self.assertEqual(json.loads((Path(folder)/'progress_epoch_010.json').read_text()), report)
            save_progress(folder, 11, 100, metrics, 53, 21)
            self.assertFalse((Path(folder)/'progress_epoch_011.json').exists())
            self.assertEqual(json.loads((Path(folder)/'progress_latest.json').read_text())['completed_epochs'], 11)


if __name__ == '__main__':
    unittest.main()
