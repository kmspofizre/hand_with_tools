# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression checks on the two packaged recordings. No robot or simulation."""
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'reference'
spec = spec_from_file_location('final_audit', ROOT / 'code' / 'audit.py')
audit = module_from_spec(spec)
spec.loader.exec_module(audit)


def read(suffix=''):
    return json.loads((REF / ('nominal' + suffix + '.json')).read_text())


def check(key):
    log = StringIO()
    with redirect_stdout(log):
        success = audit.run(key, geo=True)
    record = json.loads(log.getvalue())
    return success, record['failed']


class FinalAudit(unittest.TestCase):
    def test_complete_references(self):
        for profile in ('nominal', 'resistance'):
            with self.subTest(profile=profile):
                self.assertEqual(check(REF / profile), (True, []))

    def test_missing_stops_cannot_pass_on_verified_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            for path in REF.glob('nominal*'):
                if path.suffix in ('.npz', '.json') and path.name != 'nominal-stops.json':
                    shutil.copyfile(path, Path(folder) / path.name)
            ok, failures = check(Path(folder) / 'nominal')
            self.assertFalse(ok)
            self.assertIn('stops.json', str(failures))

    def test_profile_requires_physical_feedback_and_correct_load(self):
        data = read()
        self.assertTrue(audit.valid_profile('nominal', data))
        self.assertFalse(audit.valid_profile('resistance', data))
        for setting in ('settle_s', 'release_height_mm', 'return_trim_mm'):
            self.assertFalse(audit.valid_profile('nominal', {**data, setting: 0}))
        for part, field, value in (('coupled', 'feedback', False), ('coupled', 'mu', 0),
                                   ('plant', 'rated_only', False), ('plant', 'contact_dt', .001)):
            changed = deepcopy(data)
            changed[part][field] = value
            with self.subTest(field=field):
                self.assertFalse(audit.valid_profile('nominal', changed))

    def test_events_must_agree_with_all_operations(self):
        data = read()
        self.assertTrue(audit.valid_events(data))
        self.assertEqual(len(data['ops']), 30)
        for i in range(30):
            changed = deepcopy(data)
            del changed['ops'][i]
            with self.subTest(missing=i):
                self.assertFalse(audit.valid_events(changed))
        for field in ('results', 'completed'):
            changed = deepcopy(data)
            changed[field].reverse()
            self.assertFalse(audit.valid_events(changed))
        for field, value in (('action', 'drop'), ('tool', 'FR1'), ('crossed', False), ('end', 9999)):
            changed = deepcopy(data)
            changed['coupled']['events'][0][field] = value
            self.assertFalse(audit.valid_events(changed))
        data['results'][0][-1]['slip'] = True
        self.assertFalse(audit.valid_events(data))

    def test_stops_require_both_supports_and_finger_clearance(self):
        with np.load(REF / 'nominal.npz', allow_pickle=False) as recording:
            items = recording['items']
            args = (recording['time'], items[:, 17:35].reshape(-1, 6, 3)*1000,
                    items[:, 35:59].reshape(-1, 6, 4))
        rows = read('-stops')
        self.assertTrue(audit.valid_stops(rows, *args))
        for body in ('bridge0', 'bridge1', 'plus', 'minus'):
            missing = [row for row in rows if row['body'] != body]
            self.assertFalse(audit.valid_stops(missing, *args))
        self.assertFalse(audit.valid_stops(rows + [rows[-1]], *args))
        finger = next(row for row in rows if row['body'] == 'minus')
        finger.update(box_touches=1, min_box_gap_mm=0)
        self.assertFalse(audit.valid_stops(rows, *args))

    def test_stale_geometry_summary_cannot_mask_failed_alignment(self):
        args = (read('-verified'), read('-alignment'), read('-stl'), read('-envelope'))
        self.assertTrue(audit.valid_alignment(*args))
        for i in (1, 2, 3):
            missing = deepcopy(args)
            missing[i].pop()
            self.assertFalse(audit.valid_alignment(*missing))
        last = next(r for r in args[1] if r['t'] == 617.5)
        last['46.8']['axis_error_mm'] = .33
        self.assertFalse(audit.valid_alignment(*args))
