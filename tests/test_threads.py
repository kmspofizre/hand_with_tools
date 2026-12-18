"""Small end-to-end trials with no prescribed screw poses."""
import json
import math
import unittest
from dataclasses import replace

import numpy as np

from hand.geometry import BOLTS, PARK
from hand.threads import DEFAULT, cycle


def tracks(index, fork=False):
    x, y = BOLTS[index][:2]
    z = 52.1 if index < 2 else 45.
    px, py, pz = PARK[index]
    n = 7 if index < 2 else 20
    a = 2*math.pi*n
    frames = [(0.,155.,-24.,115.,0.), (1.3,x,y,105.,0.), (1.,x,y,z,0.),
              (3*n,x,y,z+n*.5,a), (1.,x,y,105.,a), (2.,px,py,105.,a),
              (1.3,px,py,pz,a), (1.,px,py,105.,a), (1.3,155.,-24.,115.,a)]
    if fork:
        frames[5:7] = [(2., px-8, py, 105., a), (1.3, px-8, py, pz, a),
                       (.9, px, py, pz, a)]
    points = [[0., *frames[0][1:]]]
    for old, new in zip(frames, frames[1:]):
        p, q = np.array(old[1:]), np.array(new[1:])
        t = points[-1][0]
        for u in np.linspace(0, 1, round(new[0]*100)+1)[1:]:
            points.append([t+u*new[0], *(p+(q-p)*u*u*(3-2*u))])
    remove = np.asarray(points)
    install = remove[::-1].copy()
    install[:, 0] = remove[-1, 0] - install[:, 0]
    install[:, 4] -= a
    return remove, install


class TestThreads(unittest.TestCase):
    def test_no_keeper(self):
        r = cycle(0, *tracks(0))
        self.assertEqual(r["reasons"], ["screw_not_released"])
        self.assertFalse(r["ok"])
        self.assertTrue(r["evidence"]["removal"]["visited_park"])

    def test_pitch_and_parking(self):
        for i in (0, 2):
            r = cycle(i, *tracks(i), keeper=True)
            self.assertTrue(r["ok"], (r["reasons"], r["evidence"]))
            self.assertTrue(r["evidence"]["removal"]["parked"])
            self.assertTrue(r["evidence"]["install"]["threaded"])
            self.assertLess(r["evidence"]["install"]["pitch_error_mm"], .08)
            json.dumps(r, allow_nan=False)

    def test_no_rotation(self):
        a,b = tracks(0)
        a[:,4] = 0
        self.assertFalse(cycle(0, a, b, keeper=True)["ok"])

    def test_passive_fork(self):
        for i in (0, 2):
            r = cycle(i, *tracks(i, fork=True), keeper="fork")
            self.assertTrue(r["ok"], (r["reasons"], r["evidence"]))
            self.assertFalse(r["evidence"]["switched_keeper"])
            self.assertTrue(r["evidence"]["removal"]["roof_contact"])
            self.assertTrue(r["evidence"]["removal"]["parked"])
            self.assertTrue(r["evidence"]["install"]["picked"])

    def test_fork_blocks_vertical_insertion(self):
        r = cycle(0, *tracks(0), keeper="fork")
        self.assertEqual(r["reasons"], ["fork_head_collision"])

    def test_missing_pull(self):
        r = cycle(0, *tracks(0), keeper=True, params=replace(DEFAULT, bit_pull_n=0.))
        self.assertFalse(r["ok"])

    def test_return_without_rotation(self):
        a, b = tracks(0)
        b[:, 4] = 0.
        r = cycle(0, a, b, keeper=True)
        self.assertFalse(r["ok"])
        self.assertTrue(r["evidence"]["install"]["picked"])
        self.assertFalse(r["evidence"]["install"]["threaded"])

    def test_not_fully_seated(self):
        a, b = tracks(0)
        b[:, 4] = np.maximum(b[:, 4], -2*math.pi*6.)
        r = cycle(0, a, b, keeper=True)
        self.assertEqual(r["reasons"], ["screw_not_seated"])
        self.assertGreater(r["evidence"]["install"]["seat_error_mm"], .45)

    def test_bit_below_breakaway(self):
        p = replace(DEFAULT, torque_ceiling_nm=.005)
        r = cycle(0, *tracks(0), keeper=True, params=p)
        self.assertFalse(r["ok"])
        self.assertTrue(r["evidence"]["removal"]["threaded"])

    def test_lateral_miss(self):
        a,b = tracks(0)
        a[:,1] += 1.
        self.assertEqual(cycle(0, a, b, keeper=True)["reasons"], ["no_bit_engagement"])
