# SPDX-License-Identifier: GPL-3.0-or-later
"""No serial port, robot or simulator required."""
import unittest
from unittest.mock import patch

from hand.toolchanger import DockSession, SwapError, TOOLS, swap_path
from vendor.toolchanger.swap import grip_cap, swap_routine


class TestToolExchange(unittest.TestCase):
    def test_upstream_paths(self):
        for tool in TOOLS:
            for action in ("pick", "drop"):
                with self.subTest(tool=tool, action=action):
                    samples = swap_path(tool, action)
                    picking = action == "pick"
                    self.assertEqual(samples[0][1:4], (-40., 80., 0.) if picking else (0., 35., 0.))
                    self.assertEqual(samples[-1][1:4], (-40., 80., 0.))
                    self.assertEqual(samples[0].locked, not picking)
                    self.assertEqual(samples[-1].locked, picking)
                    transitions = []
                    for prev, cur in zip(samples, samples[1:]):
                        self.assertAlmostEqual(cur.t - prev.t, .02)
                        self.assertLessEqual(cur.dx, 0.)
                        self.assertGreaterEqual(cur.dz, 0.)
                        self.assertLess(abs(cur.roll - prev.roll), 1.1)
                        if prev.locked != cur.locked:
                            transitions.append(cur)
                    self.assertEqual(len(transitions), 1)
                    self.assertEqual((transitions[0].dx, transitions[0].dz), (0., 0.))
                    self.assertAlmostEqual(transitions[0].roll, 0. if picking else 45., delta=1.)

    def test_only_gripper_searches_for_stop(self):
        self.assertAlmostEqual(min(s.blade for s in swap_path("FR1", "pick")), -49.)
        for tool in ("HEX", "PH1"):
            self.assertAlmostEqual(min(s.blade for s in swap_path(tool, "pick")), -45.)

    def test_no_blind_driver_search(self):
        session = DockSession()
        for angle in (1., 90., float("inf"), float("nan")):
            with self.assertRaises(SwapError):
                session.pick("PH1", blade_error_deg=angle)
            self.assertIsNone(session.active)
        session.pick("PH1", blade_error_deg=180.)
        self.assertEqual(session.active, "PH1")

    def test_demo_cycle(self):
        session = DockSession()
        for tool in ("PH1", "FR1", "HEX", "FR1", "HEX", "FR1", "PH1"):
            session.pick(tool)
            self.assertEqual(session.active, tool)
            self.assertEqual(session.cap_raw, 17 if tool == "FR1" else 85)
            session.drop(tool)
            self.assertEqual(session.cap_raw, 0)
            self.assertIsNone(session.active)

    def test_failed_validation_does_not_change_ownership(self):
        session = DockSession()
        with self.assertRaises(ValueError):
            session.pick("UNKNOWN")
        with self.assertRaises(SwapError):
            session.pick("FR1", error_mm=1.)
        with self.assertRaises(SwapError):
            session.pick("FR1", roll_error_deg=float("nan"))
        self.assertIsNone(session.active)
        session.pick("FR1")
        with self.assertRaises(SwapError):
            session.pick("PH1")
        with self.assertRaises(SwapError):
            session.drop("HEX")
        with self.assertRaises(SwapError):
            session.drop("FR1", roll_error_deg=3.)
        self.assertEqual((session.active, session.cap_raw), ("FR1", 17))

    def test_upstream_fails_closed(self):
        swap_path.cache_clear()
        session = DockSession()
        with patch.object(swap_routine.Swapper, "_wiggle_ok", return_value=False) as check:
            with self.assertRaises(SwapError):
                session.pick("FR1")
            # The routine retries at shifted dz. A raised attempt can fail
            # the blade search before it reaches the wiggle check.
            self.assertGreaterEqual(check.call_count, 2)
            self.assertIsNone(session.active)

    def test_physical_writer_keeps_its_guard(self):
        with self.assertRaises(ValueError):
            grip_cap.apply_grip_cap(None, 0.05)
        with patch.object(grip_cap, "apply_grip_cap", side_effect=AssertionError("hardware call")):
            session = DockSession()
            session.pick("FR1")
            self.assertEqual(session.cap_raw, 17)


if __name__ == "__main__":
    unittest.main()

