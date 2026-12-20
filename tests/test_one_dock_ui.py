# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the browser's commands against the two recorded single-dock runs."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from hand import replay
from hand.player import Player


class OneDockUI(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(replay, 'OUT', self.out))
        self.enterContext(patch.dict(os.environ, HAND_SINGLE_DOCK='1'))
        self.clock = self.enterContext(patch('hand.player.time')).monotonic
        self.clock.return_value = 0.

    def start(self):
        self.player = Player()
        self.addCleanup(self.player.close)
        return self.player.state()

    def send(self, action, value=None):
        state = self.player.command({'action': action, 'value': value})
        json.dumps(state, allow_nan=False)
        return state

    def position(self, name, mm):
        position = self.player.scene.d.body(name).xpos * 1000
        np.testing.assert_allclose(position, mm, atol=.6, err_msg=name)

    def dock(self, tool):
        self.position(tool, [-51.42, 149.95, 240])
        for key, tip in [('FR1', 'plus_finger'), ('PH1', 'PH1_tip')]:
            for name in (tip, f'dock_{key}_4', f'dock_{key}_5'):
                alpha = self.player.scene.m.geom(name).rgba[3]
                self.assertEqual(alpha, float(tool == key), name)

    def installed(self, state):
        self.assertEqual(state['time'], state['duration'])
        self.assertFalse(state['playing'])
        self.assertIsNone(state['tool'])
        self.dock('PH1')
        self.position('cover', [121, 70, 48.8])
        self.position('bolt0', [79.75, 111.25, 52.1])
        self.position('bolt1', [162.25, 28.75, 52.1])

    def test_ph1_runs_without_manual_swap(self):
        state = self.start()
        self.assertEqual(list(state['trials']), ['ph1', 'combo'])
        self.assertEqual(state['trial'], 'ph1')
        self.assertEqual(state['source'], 'reference')
        self.assertIsNone(state['handover_s'])
        self.assertFalse(state['playing'])
        self.dock('PH1')
        self.position('cover', [121, 70, 48.8])
        self.position('bolt0', [96, -178, 57.4])
        self.position('bolt1', [111, -178, 57.4])
        self.send('play')
        self.clock.return_value = 25.
        self.assertEqual(self.player.state()['tool'], 'PH1')
        self.clock.return_value = 200.
        self.installed(self.player.state())

    def test_combo_cannot_skip_handover_even_at_16x(self):
        self.start()
        state = self.send('trial', 'combo')
        gate = state['handover_s']
        self.assertGreater(gate, 0)
        self.dock('FR1')
        self.position('cover', [-8, 125, 4.8])
        self.assertFalse(self.send('confirm_swap')['post_swap'])
        self.assertEqual(self.send('seek', 25.)['tool'], 'FR1')
        self.send('speed', 16)
        self.send('play')
        self.clock.return_value = 100.
        for s in (self.player.state(), self.send('seek', state['duration']), self.send('play')):
            self.assertEqual(s['time'], gate)
            self.assertTrue(s['awaiting_swap'])
            self.assertFalse(s['post_swap'])
            self.assertFalse(s['playing'])
            self.assertIsNone(s['tool'])
        self.dock('FR1')
        self.position('cover', [121, 70, 48.8])
        self.position('bolt0', [96, -178, 57.4])
        self.position('bolt1', [111, -178, 57.4])

        s = self.send('confirm_swap')
        self.assertGreater(s['time'], gate)
        self.assertTrue(s['post_swap'])
        self.assertFalse(s['awaiting_swap'])
        self.assertTrue(s['playing'])
        self.dock('PH1')
        self.assertEqual(self.send('seek', gate + 26.)['tool'], 'PH1')
        self.clock.return_value += 100.
        self.installed(self.player.state())

        for action, value in [('play', None), ('reset', None), ('seek', gate - 1), ('trial', 'combo')]:
            self.send(action, value)
            self.assertTrue(self.send('seek', state['duration'])['awaiting_swap'])
            self.dock('FR1')
            self.send('confirm_swap')
            self.installed(self.send('seek', state['duration']))

    def test_local_report_is_isolated_and_mixed_recordings_are_rejected(self):
        local = self.out / 'one_dock'
        local.mkdir()
        source = replay.REFERENCE / 'one_dock'
        shutil.copyfile(replay.REFERENCE / 'report.json', local / 'report.json')
        self.assertEqual(replay.report_folder(), source)
        report = json.loads((source / 'report.json').read_text())
        del report['trials']['ph1']
        report['trials']['combo']['ok'] = False
        (local / 'report.json').write_text(json.dumps(report))
        for ext in ('.npz', '.json'):
            shutil.copyfile(source / ('combo' + ext), local / ('combo' + ext))
        self.assertEqual(replay.available(), ['combo'])
        self.assertEqual(replay.verification()['source'], 'local')
        self.assertFalse(replay.Replay('combo').result['ok'])
        for ext in ('.npz', '.json'):
            shutil.copyfile(source / ('ph1' + ext), local / ('combo' + ext))
            with self.assertRaisesRegex(ValueError, 'Corrupt or mixed recording'):
                replay.Replay('combo')
            shutil.copyfile(source / ('combo' + ext), local / ('combo' + ext))
