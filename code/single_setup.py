"""One physical rack. Only the operator may replace its parked, detached tool."""
import math

import mujoco as mj
import numpy as np
from hand import geometry as g, program as p


class OneDock:
    def __init__(self, rig, d, catch, demo):
        m = self.m = rig.m
        self.swapped = False
        self.when = rig.plan.handover_s
        if not np.allclose(g.dock_wrist('FR1'),g.dock_wrist('PH1')):
            raise ValueError("PH1 and FR1 require one shared dock")
        # These are initial conditions. The screws must stay on the shelf
        # through contact forces only, then enter their threads unaided.
        for screw in rig.screws[:2]:
            screw.q[:3] = screw.park
            screw.q[3] = 2*math.pi*p.THREADS[screw.i]
            screw.in_nut = False
            d.eq_active[screw.eqs] = False
        if demo == 'combo':
            j = m.body('jl92').jntadr[0]
            idx = m.jnt_qposadr[j]
            d.qpos[idx:idx+3] = np.asarray(rig.plan.frames[0].items[p.GRILLE])*.001
        self._rack(d,catch,'HEX',False)
        self._rack(d,catch,'PH1' if demo=='combo' else 'FR1',False)
        mj.mj_forward(m,d)

    def _rack(self, d, catch, key, present):
        # Keep the original free joint & weld indexing. Inactive attachments
        # have a separate off-board storage constraint, away from all contacts.
        m = self.m
        rack = catch.racks[key]
        if not d.eq_active[rack] or d.eq_active[catch.locks[key]]:
            raise RuntimeError(f'{key} is not detached')
        j = m.body(key).jntadr[0]
        q, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
        target = catch.centres[key]*.001
        if not present:
            target[0] += 2.
        m.eq_data[rack,3:6] = target
        d.qpos[q:q+3] = target
        d.qpos[q+3:q+7] = m.eq_data[rack,6:10]
        d.qvel[v:v+6] = 0.

    def before_step(self, t, d, catch):
        if self.swapped or self.when is None or t <= self.when+1.e-7:
            return
        if (catch.active or catch.seated or not catch.events or
                catch.events[-1][:2] != ('drop','FR1') or
                np.linalg.norm(d.xpos[catch.wrist] - (np.array(p.HOME)+[0.,0.,g.TCP])*.001) > .005):
            raise RuntimeError("operator handover requires the empty wrist at home")
        self._rack(d,catch,'FR1',False)
        self._rack(d,catch,'PH1',True)
        self.swapped = True
