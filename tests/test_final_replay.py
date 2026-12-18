# SPDX-License-Identifier: GPL-3.0-or-later
"""Headless replay checks against the mounting template for board E."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from hand import replay
from hand.scene import Bench


REFERENCE = Path(__file__).resolve().parents[1] / 'reference'
BOARD_OFFSET = np.array([275., 475., 0.])
TRIALS = ('nominal', 'resistance')


class FinalReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Bench(final=True)

    def setUp(self):
        # Developer traces, even a complete local run, must not mask a broken release.
        self.local = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(replay, 'OUT', self.local))
        self.enterContext(patch.dict(os.environ, {'HAND_LEGACY': '0'}))

    def board_mm(self, name):
        return self.scene.d.body(name).xpos * 1000 + BOARD_OFFSET

    def test_board_and_three_docks(self):
        self.scene.apply(replay.Replay('nominal').sample(0))
        data = self.scene.d
        np.testing.assert_allclose(data.geom('board').xpos * 1000 + BOARD_OFFSET, [300, 450, -9])
        np.testing.assert_allclose(self.scene.m.geom('board').size * 2000, [600, 900, 18])
        # Dimensions are independent of the scene's layout constants.
        for tool, cx, cy, angle in (('PH1', 195.24, 723.81, 106),
                                    ('FR1', 194.89, 166.28, -106),
                                    ('HEX', 392.79, 180.00, -66)):
            with self.subTest(tool=tool):
                support = data.geom('riser_' + tool)
                np.testing.assert_allclose(support.xpos * 1000 + BOARD_OFFSET,
                                           [cx, cy, 70], atol=.01)
                axis = support.xmat.reshape(3, 3)[:, 0]
                self.assertAlmostEqual(np.degrees(np.arctan2(axis[1], axis[0])), angle)
                # Compare the real trace's parked tool frame against the scene.
                np.testing.assert_allclose(self.board_mm(tool) + axis * (32 + 70.8444),
                                           [cx, cy, 240], atol=.6)

    def test_timeline_and_physical_placements(self):
        self.assertEqual(tuple(replay.available()), TRIALS)
        for key in TRIALS:
            with self.subTest(key=key):
                run = replay.Replay(key)
                self.assertEqual(run.source, 'reference')
                self.assertAlmostEqual(run.duration, 617.5, delta=.1)
                stages = json.loads((REFERENCE / (key + '.json')).read_text())['stages']
                self.assertEqual(len(run.stages), len(stages))
                for i, stage in enumerate(stages):
                    self.assertEqual(run.index(stage['start']), i)
                    self.assertEqual(run.stages[i]['name'], stage['name'])
                self.assertEqual(run.stages[run.index(309.1)]['name'], 'Вентилятор снят')

                mid = run.sample(309.1)
                self.assertEqual(mid.tool, 'FR1')
                self.scene.apply(mid)
                for i, x in enumerate((371, 386, 401, 416)):
                    np.testing.assert_allclose(self.board_mm('bolt' + str(i)),
                                               [x, 297, 57.4 if i < 2 else 58], atol=.6)
                np.testing.assert_allclose(self.board_mm('cover'), [267, 600, 4.8], atol=.6)
                for part in ('cassette', 'fan_body'):
                    np.testing.assert_allclose(self.board_mm(part), [396, 380, 3.2], atol=.6)

                end = run.sample(run.duration)
                self.assertIsNone(end.tool)
                self.scene.apply(end)
                for part in ('cassette', 'fan_body'):
                    np.testing.assert_allclose(self.board_mm(part), [396, 545, 13.1], atol=.6)
                start = run.sample(0)
                for part in ('bolt0', 'bolt1', 'bolt2', 'bolt3', 'bridge0', 'bridge1', 'beam', 'cover'):
                    np.testing.assert_allclose(self.board_mm(part), start.poses[part][0] + BOARD_OFFSET,
                                               atol=.6, err_msg=part)

    def test_mixed_trial_files_are_rejected(self):
        shutil.copyfile(REFERENCE / 'report.json', self.local / 'report.json')
        for mixed in ('.npz', '.json'):
            with self.subTest(mixed=mixed):
                for ext in ('.npz', '.json'):
                    src = 'resistance' if ext == mixed else 'nominal'
                    shutil.copyfile(REFERENCE / (src + ext), self.local / ('nominal' + ext))
                with self.assertRaisesRegex(ValueError, 'Corrupt or mixed recording'):
                    replay.Replay('nominal')

    def test_legacy_report_cannot_override_reference(self):
        (self.local / 'report.json').write_text('{"ok": false, "stock": {"status": "BLOCKED"}}')
        (self.local / 'nominal.json').write_text('{}')
        (self.local / 'nominal.npz').write_bytes(b'wrong run')
        self.assertEqual(replay.report_folder(), REFERENCE)
        self.assertEqual(replay.verification()['source'], 'reference')
        self.assertEqual(tuple(replay.available()), TRIALS)
        self.assertEqual(replay.Replay('nominal').source, 'reference')

    def test_completed_motion_with_rejected_geometry_is_not_success(self):
        report = json.loads((REFERENCE / 'report.json').read_text())
        trial = report['trials']['resistance']
        trial.update(ok=False, failed=['actual shaft overlap'])
        report.update(ok=False, trials={'resistance': trial})
        (self.local / 'report.json').write_text(json.dumps(report))
        for ext in ('.npz', '.json'):
            shutil.copyfile(REFERENCE / ('resistance'+ext), self.local / ('resistance'+ext))
        self.assertEqual(replay.available(), ['resistance'])
        run = replay.Replay('resistance')
        self.assertFalse(run.result['ok'])
        self.assertEqual(run.source, 'local')
        self.assertNotIn('30/30', run.note)
        self.assertFalse(replay.verification()['ok'])
