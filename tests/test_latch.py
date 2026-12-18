# SPDX-License-Identifier: GPL-3.0-or-later
"""Reduced contact jig. Offline only; no external trace files required."""
import json
import unittest

import numpy as np

from hand import latch
from hand.toolchanger import swap_path


def path(tool='FR1', action='pick'):
    # Correctly indexed reference. Remove the vendor fixture's artificial
    # search/end-stop angle. A real caller supplies the measured motor trace.
    return np.array([[s.t, s.dx, 0., s.dz, s.roll, -s.roll]
                     for s in swap_path(tool, action)])


class LatchTest(unittest.TestCase):
    def test_pick_and_drop(self):
        for tool in ('PH1', 'HEX', 'FR1'):
            for action in ('pick', 'drop'):
                with self.subTest(tool=tool, action=action):
                    result = latch.exchange(tool, action, path(tool, action))
                    json.dumps(result, allow_nan=False)
                    self.assertTrue(result['ok'], result)
                    m = result['metrics']
                    self.assertTrue(12. < m['spring_n'] < 17.)
                    self.assertGreater(m['peak_roll_nm'], .25)
                    self.assertGreater(min(m['probe_turn_deg']), 2.5)
                    if action == 'pick':
                        self.assertAlmostEqual(m['free_rise_mm'], .3, delta=.06)
                        self.assertLess(abs(m['free_roll_deg']), .5)
                    else:
                        self.assertLess(m['free_rise_mm'], .05)

    def test_phase_and_whole_turns(self):
        a = path()
        a[:,5] += 720
        self.assertTrue(latch.exchange('FR1', 'pick', a)['ok'])
        # Historical fault: use pinion 20's angle instead of the slot of 09.
        a[:,5] -= np.degrees(10.6/10.)
        bad = latch.exchange('FR1', 'pick', a)
        self.assertIn('blade_phase', bad['failures'])
        self.assertGreater(bad['metrics']['phase_error_deg'], 60.)

    def test_offset_and_incomplete_exchange(self):
        for column, bias, message in [(1, -.9, 'axial_seat'), (2, .5, 'dock_side_clearance'),
                                      (3, .9, 'bore_offset'), (5, 3., 'blade_phase')]:
            a = path()
            a[:,column] += bias
            self.assertIn(message, latch.exchange('FR1', 'pick', a)['failures'])
        a = path()
        self.assertFalse(latch.exchange('FR1', 'pick', a[a[:,0] < 6.])['ok'])
        self.assertFalse(latch.exchange('FR1', 'pick', a[a[:,0] < 8.])['ok'])

    def test_mechanical_load_and_jam(self):
        a = path('HEX', 'drop')
        out = latch.exchange('HEX', 'drop', a, roll_cap_nm=.15)
        self.assertIn('roll_torque', out['failures'])
        self.assertGreater(out['metrics']['peak_roll_nm'], .15)
        out = latch.exchange('HEX', 'drop', a, spring_rate=8.)
        self.assertGreater(out['metrics']['spring_n'], 19.)
        # Misindexed full-depth trial must produce sidewall interference.
        self.assertGreater(latch._probe(3.85, 60., .25)['peak_blade_nm'], .25)

    def test_bad_trace(self):
        for bad in [np.zeros((20,5)), np.zeros((2,6)), np.full((3,6),np.nan)]:
            with self.assertRaises(ValueError):
                latch.exchange('FR1', 'pick', bad)
