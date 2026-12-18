"""Headless tests. Only TCP commands are supplied to free-body dynamics."""
import json
import unittest

import mujoco as mj
import numpy as np

from hand import handling as h
from hand.program import HOME, RACK_PARK, GRILLE, LEFT, RIGHT, grip_item, transfer as moves


def _trace(steps):
    rows = [(0., *HOME, RACK_PARK)]
    for dt, xyz, opening in steps:
        a = np.array(rows[-1][1:])
        b = np.array([*xyz, opening])
        t0 = rows[-1][0]
        for u in np.linspace(0, 1, max(2, round(dt/.01))+1)[1:]:
            rows.append((t0+u*dt, *(a+(b-a)*u*u*(3-2*u))))
    return np.array(rows)


def nominal():
    path = [(dt, xyz, s) for dt, xyz, yaw, s, phase, held in moves()]
    ret = [(dt, *prev[1:]) for (dt, _, _), prev in zip(path[::-1], path[-2::-1])]
    home = (1.25, HOME, RACK_PARK)
    return _trace([*path, home, (1.3, HOME, RACK_PARK), (1.15, *path[-1][1:]), *ret, home])

def grasp(kind, *, reverse=False, central=False):
    item = {"grille": GRILLE, "left": LEFT, "right": RIGHT}[kind]
    path = [(dt, xyz, s) for dt, xyz, yaw, s, phase, held in grip_item(item, central=central)]
    if reverse:
        path = [(1.15, *path[-1][1:])] + [
            (dt, *prev[1:]) for (dt, _, _), prev in zip(path[::-1], path[-2::-1])]
    return _trace([*path, (1.25, HOME, RACK_PARK)])

class Handling(unittest.TestCase):
    def test_free_payload_and_nominal_round_trip(self):
        m = h._transfer_model()
        self.assertEqual((m.neq, m.nmocap, m.nu), (0, 0, 0))
        self.assertAlmostEqual(sum(m.body(k).mass[0] for k in ("FR1", "right", "left")), .129)
        for part in ("bar", "cassette", "fan"):
            body = m.body(part)
            self.assertEqual(m.jnt_type[body.jntadr[0]], mj.mjtJoint.mjJNT_FREE)
        report = h.transfer(nominal(), trajectory=True)
        path = report.pop("trajectory")
        self.assertTrue(report["ok"], report)
        self.assertEqual(path.shape[1], 10)
        self.assertAlmostEqual(report["evidence"]["lift_mm"], 30.1, delta=.15)
        self.assertGreater(min(report["evidence"]["crossing_support_fraction"]), .9)
        np.testing.assert_allclose(path[-1, 4:7], h.A, atol=.35)
        json.dumps(report, allow_nan=False)

    def test_open_jaws_do_not_carry_payload(self):
        path = nominal()
        path[:, 4] = 17.
        report = h.transfer(path)
        self.assertFalse(report["ok"])
        self.assertLess(report["evidence"]["lift_mm"], .1)

    def test_bridges_require_grip_force(self):
        for kind in ("left", "right"):
            self.assertFalse(h.pinch(grasp(kind), kind)["ok"])
            result = h.roundtrip(grasp(kind), grasp(kind, reverse=True), kind, preload_n=.1)
            self.assertTrue(result["ok"], result)
            json.dumps(result, allow_nan=False)

    def test_corner_eye_is_not_a_supported_grasp(self):
        for force in (0., 2.5):
            report = h.pinch(grasp("grille"), "grille", preload_n=force)
            self.assertFalse(report["ok"])
            self.assertFalse(report["checks"]["placed"])

    def test_round_wire_grip_is_sensitive_to_height(self):
        # A local sensitivity example, not a feasible whole-arm trajectory.
        a = grasp("grille", central=True)
        b = grasp("grille", central=True, reverse=True)
        result = h.roundtrip(a, b, "grille_center", preload_n=2.5, trajectory=True)
        path = result.pop("trajectory")
        self.assertEqual(path.shape[1], 4)
        self.assertTrue(result["ok"], result)
        self.assertGreater(result["evidence"]["back"]["travel_mm"], 100.)
        # Losing the first grasp must not teleport the object into the tray.
        a[:, 3] += .2
        report = h.roundtrip(a, b, "grille_center", preload_n=2.5)
        self.assertFalse(report["ok"])
        self.assertFalse(report["checks"]["back_started_at_station"])

    def test_bad_trace_rejected(self):
        for path in (np.zeros((2, 4)), np.zeros((2, 5)), np.full((2, 5), np.nan)):
            with self.assertRaises(ValueError):
                h.transfer(path)


if __name__ == "__main__":
    unittest.main()

