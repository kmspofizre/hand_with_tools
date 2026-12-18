"""Plant regression checks. A failed operation is not a failed test of the detector."""
import unittest

import mujoco as mj
import numpy as np

from hand.geometry import read_print, DOCKS, dock_origin, rz, PAN_Y, fr1
from hand.program import Program
from hand.plant import Options, simulate, build, targets
from hand.world import Station, attempt
from hand.coupled import trial
from hand.verify import accepted

class PhysicalBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=Program(central=True)

    def test_alignment_and_inventory(self):
        parts=read_print()
        self.assertEqual(len(parts),68)
        self.assertEqual(sum(v.quantity for v in parts.values()),108)
        self.assertEqual(fr1()[-1][2],(0,0,-60))
        for tool,angle in DOCKS.items():
            centre=dock_origin(tool)+rz(angle) @ [25,0,0]
            self.assertAlmostEqual(centre[2],0)
            self.assertAlmostEqual(np.linalg.norm(centre-[0,PAN_Y,0]),350,places=3)

    def test_controlled_body_graph(self):
        m=build(rig=Station(self.plan))
        self.assertEqual((m.nu,m.nmocap),(6,0))
        for name in ('FR1','PH1','HEX','cassette','bar','fan','jl92','post_left','post_right'):
            b=m.body(name)
            self.assertEqual(m.jnt_type[b.jntadr[0]],mj.mjtJoint.mjJNT_FREE)
        self.assertTrue(all(m.body(f'm3_{i}').jntnum[0]==4 for i in range(4)))

    def test_no_encoder_rewind_or_overspeed(self):
        ts,cmd=targets(self.plan)
        rpm=np.abs(np.diff(cmd[:,5])/np.diff(ts))*30/np.pi
        self.assertLess(float(rpm.max()),31.)
        self.assertGreater(cmd[:,5].max(),2*np.pi*53.9)
        self.assertAlmostEqual(cmd[0,5],cmd[-1,5],places=5)
        self.assertEqual(len(self.plan.intervals),30)

    def test_wrong_phase_does_not_create_ownership(self):
        result=simulate(self.plan,Options(phase_bias=9),until=19)
        self.assertEqual(result.info['exchanges'],[])
        self.assertTrue(result.info['errors'])
        self.assertFalse(result.held.any())

    def test_lateral_miss_does_not_snap_into_place(self):
        result=simulate(self.plan,Options(dock_error_mm=1.),until=19)
        self.assertFalse(result.held.any())

    def test_nominal_load_limit(self):
        result=simulate(self.plan,Options(rated_only=True),until=19)
        self.assertGreater(result.info["max_error_deg"][1],2.)
        self.assertGreater(result.info["saturation_s"][1],1.)

    def test_arm_and_transfer_in_same_solver(self):
        outcome,r,_=trial(self.plan)
        self.assertTrue(outcome['ok'],outcome)
        self.assertGreater(outcome['lift_mm'],29.)
        self.assertGreater(min(outcome['supported_fractions']),.9)
        self.assertEqual([x[:2] for x in r.info['exchanges']],[('pick','FR1'),('drop','FR1')])

    def test_stock_stops_on_attached_screw(self):
        result,run,states=attempt(self.plan,until=55.)
        self.assertFalse(result['ok'])
        self.assertTrue(result['screws'][0]['left_nut'])
        self.assertTrue(result['screws'][0]['visited_park'])
        self.assertEqual(result['stop'],'remove 0 screw_not_released')
        self.assertEqual(len(run.time),len(states))
        self.assertFalse(accepted({'results':{'stock':result}}))
        self.assertLess(run.time[-1],54.)

