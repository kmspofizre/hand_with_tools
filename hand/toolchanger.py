# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline adapter for chaseab/so101-toolchanger's Swapper.

The vendor state machine owns sequencing, path interpolation, lock checks,
time-outs and recovery. Its feedback is a deterministic *dock fixture* in
local coordinates. These signals do not measure contacts, load or magnetic
retention in MuJoCo. Map the trace through the scene's dock frame and IK.
No serial imports, hardware handles, calibration files or motor commands.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import NamedTuple

import numpy as np

from vendor.toolchanger.swap import grip_cap, swap_routine as sr

TOOLS = ("FR1", "PH1", "HEX")
SwapError = sr.SwapError
FR1_LIMIT_NM = 0.05
DRIVER_PHASE_TOLERANCE_DEG = 0.5


class Sample(NamedTuple):
    """Time (s), axial/vertical offsets (mm), joint offsets (deg), latch."""
    t: float
    dx: float
    dz: float
    roll: float
    blade: float
    locked: bool


@dataclass
class _SimLimit:
    """Single virtual gripper register. Never accepts an external bus."""
    raw: int = 0

    def read(self, register, motor, normalize=False):
        if (register, motor, normalize) != ("Torque_Limit", "gripper", False):
            raise SwapError("unsupported register in simulation")
        return self.raw

    def set(self, nm):
        # The 0.05 N·m FR1 recommendation maps to 17, below upstream's
        # physical writer minimum of 20. Simulate 17 exactly. Do not silently
        # round it up or inherit the changer's 85 on a failed write.
        self.raw = 0
        if not 0 < nm <= grip_cap.CHANGER_MAX_NM:
            raise SwapError("invalid simulated torque cap")
        raw = grip_cap.raw_for(nm)
        if raw < 20 and nm != FR1_LIMIT_NM:
            raise SwapError("unknown sub-threshold limit")
        self.raw = raw
        grip_cap.verify_grip_cap(self, raw)


class _DockIO:
    """Idealised ArmIO. Its q is [dx, 0, dz, 0, roll], never robot joints.

    A nominal fixture constrains axial insertion, the roll detent, and
    the FR1 rotor stop. Simulated wrist load is a binary test signal.
    """
    def __init__(self, tool, action, cfg):
        self.tool = tool
        self.locked = action == "drop"
        self.cfg = cfg
        dx, dz = (0., 35.) if self.locked else cfg.away_mm
        self.q = self.face_offset_q(None, dx, dz, 0., None)
        self.blade = 0.
        self.roll_limit = cfg.roll_torque_free
        self.limit = _SimLimit()
        self.trace = []
        self.t = 0.
        self.tick(0.)

    @staticmethod
    def face_offset_q(q_seat, dx, dz, droll, q0):
        return np.array([dx, 0., dz, 0., droll], dtype=float)

    def set_gripper_torque(self, frac):
        # Config.gripper_torque is rounded to 0.085 of stall. Convert
        # through integer register units before checking the defined cap.
        if round(frac * 1000) != grip_cap.raw_for(grip_cap.CHANGER_MAX_NM):
            raise SwapError("unexpected simulated swap torque")
        self.limit.set(FR1_LIMIT_NM if self.tool == "FR1" else grip_cap.CHANGER_MAX_NM)

    def set_roll_torque(self, frac):
        self.roll_limit = frac

    def read_q(self):
        return self.q.copy()

    def read_temp(self):
        return np.full(6, 25.)

    def read_load(self):
        return np.array([0., 0., 0., 0.04 if self.locked else 0., 0.])

    def read_blade(self):
        return self.blade

    def write(self, q_goal, blade_goal):
        dx, _, dz, _, roll = q_goal
        # Overtravel compresses a virtual seat. No axial or downward
        # penetration is passed on to the geometric model.
        dx, dz = min(0., dx), max(0., dz)
        seated = dx >= -0.01 and dz <= 0.01
        if seated and self.locked:
            if self.roll_limit == self.cfg.roll_torque_twist and roll >= self.cfg.twist_deg:
                self.locked = False
            elif self.roll_limit == self.cfg.roll_torque_twist:
                roll = max(0., roll)
            else:
                roll = 0.  # stop against the detent during the wiggle check
        elif seated and self.roll_limit == self.cfg.roll_torque_twist and roll <= 0.:
            self.locked = True
            roll = 0.
        if seated and self.tool == "FR1":
            blade_goal = max(-self.cfg.twist_deg - 4., blade_goal)
        self.q = self.face_offset_q(None, dx, dz, roll, None)
        self.blade = float(blade_goal)

    def tick(self, dt):
        self.t = round(self.t + dt, 8)
        self.trace.append(Sample(self.t, float(self.q[0]), float(self.q[2]),
                                 float(self.q[4]), self.blade, self.locked))


class _IndexedDriver(sr.Swapper):
    def _blade_search(self, dock, at, entry_goal):
        # FR1 has a mechanical stop, the bit holders do not. In simulation
        # the driver shaft is indexed at park, with a slot every 180 deg.
        phase = self.io.read_blade() - entry_goal
        return abs(math.remainder(phase, 180.)) <= DRIVER_PHASE_TOLERANCE_DEG


@lru_cache(maxsize=6)
def swap_path(tool: str, action: str) -> tuple[Sample, ...]:
    """Run the nominal upstream pick/drop for one dock, relative to lock.

    Pick begins at the away pose (-40, 80, 0). Drop begins at the raised
    pose (0, 35, 0). Both end at the away pose. Offsets are mm, mm, deg.
    """
    if tool not in TOOLS or action not in ("pick", "drop"):
        raise ValueError(f"unknown exchange: {tool} {action}")
    # Perfect tracking in this fixture. Do not integrate joint error
    # on local Cartesian coordinates. Scene IK is handled separately.
    cfg = sr.Config(ki=0.)
    io = _DockIO(tool, action, cfg)
    dock = sr.DockTeach(tool, [0.] * 5, load_no_tool=[0.], load_tool=0.04)
    cls = sr.Swapper if tool == "FR1" else _IndexedDriver
    swapper = cls(io, cfg, log=lambda _: None)
    method = swapper.pick if action == "pick" else swapper.drop
    result = swapper.run(method, dock)
    if not result["ok"] or io.locked != (action == "pick"):
        raise SwapError(f"virtual dock exchange failed: {result}")
    return tuple(io.trace)


class DockSession:
    """Logical ownership of the three tools. Call at the simulated seat.

    error_mm is the observed position error, roll_error_deg the error from
    the nominal switch pose. The position tolerance is a simulation setting.
    """
    def __init__(self, position_tolerance_mm=0.5):
        if not math.isfinite(position_tolerance_mm) or position_tolerance_mm <= 0:
            raise ValueError("expected positive, finite position tolerance")
        self.position_tolerance_mm = position_tolerance_mm
        self.active = None
        self._limit = _SimLimit()

    @property
    def cap_raw(self):
        return self._limit.raw

    def _check(self, tool, action, error_mm, roll_error_deg):
        if not math.isfinite(error_mm) or abs(error_mm) > self.position_tolerance_mm:
            raise SwapError("tool outside the simulated dock position window")
        if not math.isfinite(roll_error_deg) or abs(roll_error_deg) >= sr.Config().lock_window_deg:
            raise SwapError("tool outside the simulated dock roll window")
        return swap_path(tool, action)

    def pick(self, tool, error_mm=0., roll_error_deg=0., *, blade_error_deg=0.):
        if self.active is not None:
            raise SwapError(f"return {self.active} before picking up {tool}")
        if tool in ("PH1", "HEX") and (
            not math.isfinite(blade_error_deg)
            or abs(math.remainder(blade_error_deg, 180.)) > DRIVER_PHASE_TOLERANCE_DEG
        ):
            raise SwapError("driver shaft must be indexed before engaging")
        path = self._check(tool, "pick", error_mm, roll_error_deg)
        self._limit.set(FR1_LIMIT_NM if tool == "FR1" else grip_cap.CHANGER_MAX_NM)
        self.active = tool
        return path

    def drop(self, tool, error_mm=0., roll_error_deg=0.):
        if self.active is None or self.active != tool:
            raise SwapError(f"cannot return {tool} while holding {self.active}")
        path = self._check(tool, "drop", error_mm, roll_error_deg)
        self._limit.raw = 0
        self.active = None
        return path

