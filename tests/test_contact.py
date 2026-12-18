"""Gravity/contact test for the E print set. No controller or serial port."""
import unittest

import mujoco as mj
import numpy as np

from hand.contact import G, MASS, model, run


class LiftContact(unittest.TestCase):
    def test_only_fingertips_are_prescribed(self):
        m = model()
        self.assertEqual((m.nmocap, m.neq, m.nu, m.nv), (2, 0, 0, 18))
        self.assertTrue(np.all(m.jnt_type == mj.mjtJoint.mjJNT_FREE))
        for name, mass in MASS.items():
            body = m.body(name)
            self.assertEqual(body.mocapid[0], -1)
            self.assertAlmostEqual(body.mass[0], mass)

    def test_release_and_open_finger_control(self):
        result = run()
        self.assertTrue(result['ok'], result)
        trial = result['trial']
        # The cassette hooks carry the fan and cassette. Fingers also carry the bar.
        self.assertAlmostEqual(sum(trial['hook_normal_n']),
                               (MASS['fan'] + MASS['cassette']) * G, delta=.02)
        self.assertLess(trial['max_tilt_deg'], .2)
        self.assertLess(abs(result['open_fingers']['bar_hold_min_mm']), .05)

