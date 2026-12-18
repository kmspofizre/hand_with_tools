"""Entry-point checks without starting MuJoCo or accessing hardware."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FinalCLI(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run([sys.executable, '-B', str(ROOT/'repeat.py'), *args],
                              capture_output=True, text=True, timeout=15)

    def test_fresh_run_wont_overwrite_previous_report(self):
        with tempfile.TemporaryDirectory() as output:
            report = Path(output)/'report.json'
            report.write_text('existing evidence')
            result = self.invoke('--out', output, 'nominal')
            self.assertEqual(result.returncode, 2)
            self.assertEqual(report.read_text(), 'existing evidence')

    def test_missing_data_does_not_pass_an_audit(self):
        with tempfile.TemporaryDirectory() as output:
            result = self.invoke('--out', output, '--audit-only')
            self.assertEqual(result.returncode, 2)
            report = json.loads((Path(output)/'report.json').read_text())
            self.assertFalse(report['ok'])
            self.assertEqual(report['layout'], [290, 140, 106, -106, -66, -8, 125])
            self.assertEqual(set(report['trials']), {'nominal','resistance'})
            for trial in report['trials'].values():
                self.assertFalse(trial['ok'])
                self.assertIn('failure', trial)

    def test_legacy_or_duplicate_trials_are_not_release_profiles(self):
        for trials in [('stock',), ('nominal','nominal')]:
            with self.subTest(trials=trials):
                result = self.invoke(*trials)
                self.assertEqual(result.returncode, 2)
                self.assertIn('expected nominal and/or resistance', result.stderr)
