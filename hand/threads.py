"""One-way replay of a measured screwdriver TCP into a dynamic M3 fastener.

The arm input ends at the *bit*, in mm and unwrapped radians. The screw is
always a MuJoCo body with translation and yaw. Roll and pitch are excluded:
an upright screw that stays in a bare parking spot is NOT proof it can stand.
While threaded, three solver constraints represent the nut guide and the
right-handed lead screw. Only contact forces and a capped bit torque drive it.
No qpos writes, attachment weld, time-indexed bolt poses or arm feedback.

The installed and parking coordinates come from the bench. Lead runout,
compliance, friction, mass, magnetic pull and retaining force are hypotheses
for a sensitivity test. They need measurements on both assembled tools.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import hypot, pi, remainder, sqrt

import mujoco as mj
import numpy as np

from .geometry import BOLTS, PARK

PITCH = 0.0005
LEAD = PITCH / (2 * pi)
DT = 0.0005
G = 9.81
ARMATURE = 2.e-6  # kg·m², effective rotational inertia of the bit holder
DRAG = .001  # N·m·s/rad, rotational viscous losses


@dataclass(frozen=True)
class Parameters:
    bit_pull_n: float = 0.12
    keeper_pull_n: float = 0.35
    torque_ceiling_nm: float = 0.25
    running_nm: float = 0.004
    breakaway_nm: float = 0.012
    tool_stiffness_n_m: float = 650.
    preload_mm: float = 0.15
    end_relief_mm: float = 0.025
    alignment_mm: float = 0.32
    phase_window_deg: float = 12.


DEFAULT = Parameters()
# Optional printed roof over the parked head. Its two lips run along X.
# The nominal 3.8 mm neck envelope over the first 1.6 mm above the head
# is a fit requirement, not a measured JTC dimension. Validate both bits.
FORK = dict(slot_mm=4.2, roof_gap_mm=.35, thickness_mm=1.2,
            neck_width_mm=3.8, neck_length_mm=1.6, stroke_mm=8.,
            lip_start_mm=-2., lip_end_mm=4., roof_stiffness_n_m=1050.)


def _model(mass, inertia, floor):
    # All joint coordinates are relative to the installed screw head.
    # Damping on the spinning axis represents drive losses reflected to it.
    # The lower bound on yaw is the seated stop of the right-hand thread.
    return mj.MjModel.from_xml_string(f"""
    <mujoco>
      <compiler angle="radian"/>
      <option timestep="{DT}" gravity="0 0 -{G}" integrator="implicitfast"
              solver="Newton" tolerance="1e-12" iterations="40"/>
      <default>
        <joint solreflimit=".002 1" solimplimit=".995 .999 .0001"/>
        <equality solref=".002 1" solimp=".995 .999 .0001"/>
      </default>
      <worldbody>
        <body name="screw">
          <inertial mass="{mass}" pos="0 0 0"
                    diaginertia="{inertia} {inertia} {inertia}"/>
          <joint name="x" type="slide" axis="1 0 0"/>
          <joint name="y" type="slide" axis="0 1 0"/>
          <joint name="z" type="slide" axis="0 0 1" limited="true" range="{floor} 1"/>
          <joint name="turn" type="hinge" axis="0 0 1" damping="{DRAG}" armature="{ARMATURE}"
                 limited="true" range="0 1000"/>
        </body>
      </worldbody>
      <equality>
        <joint joint1="x"/><joint joint1="y"/>
        <joint joint1="turn" joint2="z" polycoef="0 {1/LEAD} 0 0 0"/>
      </equality>
    </mujoco>""")


def _track(raw, origin):
    a = np.asarray(raw, dtype=float)
    if a.ndim != 2 or a.shape[1] != 5 or len(a) < 2:
        raise ValueError("expected at least two [t, x, y, z, q6] samples")
    if not np.isfinite(a).all() or a[0, 0] != 0 or np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError("finite, strictly increasing timestamps starting at zero required")
    t = np.arange(0., a[-1, 0] + DT * .5, DT)
    b = np.column_stack([np.interp(t, a[:, 0], v) for v in a[:, 1:].T])
    b[:, :3] = (b[:, :3] - origin) / 1000.
    return b, np.diff(b, axis=0, prepend=b[:1]) / DT


def cycle(index, removal, install, *, keeper=False, params=DEFAULT):
    """Simulate both legs in one persistent world, stopping on first failure.

    True tests a separate switched parking magnet, energized on removal
    and switched off after bit contact on pickup. 'fork' tests a passive
    slotted roof above the head. Enter at PARK - 8 mm along X, slide to
    PARK, retract vertically; reverse on pickup. Neither is in PRINT_E.
    Times in returned tracks are local to the corresponding input leg.
    """
    if index not in range(4):
        raise ValueError("unknown fastener")
    if keeper not in (True, False, "fork"):
        raise ValueError("keeper must be False, True or 'fork'")
    short = index < 2
    origin = np.array(BOLTS[index], float)
    parking = np.asarray(PARK[index], float)
    px, py, pz = ((parking - origin) / 1000.).tolist()
    # Nut face minus installed tip. Top of pocket 46.8 (#63) or 12.0 (#61).
    travel = ((46.8 + 8.4 if short else 12. + 43.) - origin[2]) / 1000.
    exit_z = travel - params.end_relief_mm * .001
    mass, inertia = (.00055, 1.65e-9) if short else (.0021, 3.2e-9)
    m = _model(mass, inertia, pz)
    d = mj.MjData(m)
    q, vel, force = d.qpos, d.qvel, d.qfrc_applied
    k = params.tool_stiffness_n_m
    damping = 1.05 * sqrt(mass * k)
    tolerance = params.alignment_mm * .001
    window = params.phase_window_deg * pi / 180.
    symmetry = pi / 2 if short else pi / 3
    fork = keeper == "fork"
    clamp = keeper is True
    head_r = .003 if short else .00275
    head_h = .0024 if short else .003
    slot_half = FORK["slot_mm"] / 2000.
    gap_z = FORK["roof_gap_mm"] / 1000.
    roof_top = gap_z + FORK["thickness_mm"] / 1000.
    neck_clearance = slot_half - FORK["neck_width_mm"] / 2000.
    roof_start, roof_end = FORK["lip_start_mm"]/1000., FORK["lip_end_mm"]/1000.
    in_nut = True
    parked = False
    trajectory = {}
    evidence = dict(assumptions=asdict(params), screw_mass_g=mass * 1000.,
                    weight_n=mass * G, full_travel_mm=round(travel * 1000, 4),
                    pitch_mm=0.5, switched_keeper=clamp, tilt_modeled=False,
                    bit_armature_kg_m2=ARMATURE, bit_drag_nm_s_rad=DRAG,
                    clamp_preload_verified=False, feedback_to_arm=False)
    if fork:
        evidence["fork_assumptions"] = dict(FORK, head_profile="flat cylinder")
    result = dict(index=index, ok=False, reasons=[], evidence=evidence, trajectory=trajectory)

    def fail(reason):
        result["reasons"].append(reason)
        return result

    for leg, raw in (("removal", removal), ("install", install)):
        taking = leg == "removal"
        track, rates = _track(raw, origin)
        path = trajectory[leg] = []
        contact = left_nut = caught = went_to_park = picked = slipped = False
        roof_contact = head_collision = bit_collision = False
        peak_torque = peak_press = peak_pull = peak_keeper = 0.
        max_lead_error = max_offset = max_phase = max_stroke = 0.
        start_angle = float(q[3])
        min_release_distance = 1.
        entered_at = released_at = first_contact = None
        for i, ((x, y, z, a), (vx, vy, vz, omega)) in enumerate(zip(track, rates)):
            bx, by, bz, angle = q
            ux, uy, uz, w = vel
            dx, dy = x-bx, y-by
            offset = hypot(dx, dy)
            gap = z - bz - params.preload_mm * .001
            aligned = offset <= tolerance
            near = aligned and -.003 <= gap < 0.
            phase = remainder(a - angle, symmetry)
            engaged = near and abs(phase) <= window
            park_dist = hypot(bx-px, by-py)
            if engaged:
                contact = True
                if first_contact is None:
                    first_contact = i * DT
                max_offset = max(max_offset, offset)
                max_phase = max(max_phase, abs(phase))
            if near and not engaged and abs(omega) > .05:
                slipped = True
            if not taking and parked and engaged and park_dist < .0005:
                clamp = False
                picked = True

            # No change to pose or velocity at either thread transition.
            if in_nut and taking and angle * LEAD >= exit_z and bz >= exit_z - .00005:
                in_nut = False
                left_nut = True
                released_at = angle / (2*pi)
                d.eq_active[:] = 0
            elif (not in_nut and not taking and picked and engaged and omega < 0 and w < 0
                  and hypot(bx, by) <= tolerance and abs(bz - exit_z) <= .00022
                  and abs(angle * LEAD - exit_z) < .00001):
                in_nut = True
                caught = True
                entered_at = angle / (2*pi)
                d.eq_active[:] = 1
            if in_nut:
                max_lead_error = max(max_lead_error, abs(bz - LEAD*angle))
                drag = params.breakaway_nm if angle < .06 else params.running_nm
            else:
                drag = 0.
            # Magnetic attraction acts across a small gap. A compliant nose
            # pushes only in compression. Recess sidewalls guide translation.
            pull = press = torque = hold = 0.
            force[:] = 0.
            if aligned and -.003 <= gap < .002:
                pull = params.bit_pull_n / (1 + max(0., gap) / .0004)**2
                if gap < 0:
                    press = max(0., -k * gap - damping*(vz-uz))
                if engaged:
                    force[0] = k*dx + damping*(vx-ux)
                    force[1] = k*dy + damping*(vy-uy)
                    torque = max(-params.torque_ceiling_nm,
                                 min(params.torque_ceiling_nm, .6 * phase))
            if clamp and park_dist < .0005 and bz-pz < .002:
                hold = params.keeper_pull_n / (1 + max(0., bz-pz) / .001)**2
                # The parking nest also damps any small sideways drift.
                c = hold / .35
                force[0] += c*(.25*k*(px-bx) - .5*damping*ux)
                force[1] += c*(.25*k*(py-by) - .5*damping*uy)
            if fork and park_dist < .009:
                # The head disk must overlap a lip before the roof can
                # push it down. No sensor, latch or on/off action here.
                u = max(0., roof_start-(bx-px), (bx-px)-roof_end)
                v = max(0., slot_half-abs(by-py))
                if u*u + v*v < head_r**2 and abs(by-py) < .004:
                    penetration = bz-pz-gap_z
                    if .0005 < penetration < roof_top-gap_z+head_h:
                        head_collision = True  # descending through the roof
                    elif 0. < penetration <= .0005:
                        roof_contact = True
                        hold = max(0., FORK["roof_stiffness_n_m"]*penetration
                                   + .75*damping*uz)
                if (roof_start < x-px < roof_end and abs(y-py) < .004
                        and z-pz < roof_top and abs(y-py) > neck_clearance):
                    bit_collision = True
                if bz-pz < .0003:
                    # Sliding resistance at the base of the open guide.
                    force[0] -= .12*damping*ux
                    force[1] -= .12*damping*uy
            # Passive face of the nut resists axial insertion before the
            # lead catches; the bit cannot push a loose screw through it.
            support = 0.
            if not in_nut and hypot(bx, by) < .0006 and bz < exit_z:
                support = max(0., k * (exit_z-bz) - damping*uz)
            force[2] = pull - press - hold + support
            # Quasi-static dry friction with a higher breakaway threshold.
            # An axial force F projects into equivalent torque F*lead.
            # Overdamped output: no spin while drive stays below stiction.
            applied = torque + (force[2] - mass * G) * LEAD
            force[3] = torque - max(-drag, min(drag, applied))
            peak_torque = max(peak_torque, abs(torque))
            peak_keeper = max(peak_keeper, hold)
            peak_pull = max(peak_pull, pull)
            peak_press = max(peak_press, press)
            if aligned:
                max_stroke = max(max_stroke, -gap)
            if park_dist < .0005 and abs(bz-pz) < .00025:
                went_to_park = True
            if taking and went_to_park and z-pz > .005:
                min_release_distance = min(min_release_distance, hypot(offset, z-bz))

            if i % 80 == 0 or i == len(track)-1:
                path.append([round(i*DT, 4), *np.round(origin+q[:3]*1000., 4).tolist(),
                             round(float(angle), 6)])
            if i < len(track)-1:
                mj.mj_step(m, d)

        seat_error = float(np.linalg.norm(q[:3]))
        park_error = float(np.linalg.norm(q[:3] - (px, py, pz)))
        parked = park_error < .0003
        evidence[leg] = {
            "bit_contact_s": first_contact, "initially_to_final_turns": float((q[3]-start_angle)/(2*pi)),
            "shaft_turns": float((track[-1,3]-track[0,3])/(2*pi)),
            "screw_final_turns": float(q[3]/(2*pi)),
            "screw_final_z_mm": float(origin[2]+q[2]*1000.),
            "thread_exit_turns": None if released_at is None else float(released_at),
            "thread_entry_turns": None if entered_at is None else float(entered_at),
            "pitch_error_mm": float(max_lead_error*1000.), "alignment_error_mm": float(max_offset*1000.),
            "phase_error_deg": float(max_phase*180/pi), "torque_peak_nm": float(peak_torque),
            "bit_compression_mm": float(max_stroke*1000.), "press_peak_n": float(peak_press),
            "bit_pull_peak_n": float(peak_pull), "keeper_peak_n": float(peak_keeper),
            "park_error_mm": park_error*1000., "seat_error_mm": seat_error*1000.,
            "visited_park": went_to_park, "parked": parked, "threaded": in_nut,
            "roof_contact": roof_contact, "head_collision": head_collision,
            "bit_collision": bit_collision,
            "picked": picked, "separated": hypot(offset, z-bz) > .003,
            "release_gap_mm": None if min_release_distance == 1. else float(min_release_distance*1000.),
        }
        if not contact:
            return fail("no_bit_engagement")
        if head_collision:
            return fail("fork_head_collision")
        if bit_collision:
            return fail("fork_bit_collision")
        if slipped:
            return fail("bit_slip")
        if max_stroke > .003:
            return fail("bit_overtravel")
        if max_lead_error > .00008:
            return fail("thread_tracking")
        if taking:
            if not left_nut:
                return fail("screw_not_unthreaded")
            if not went_to_park:
                return fail("screw_lost_before_parking")
            if fork and not roof_contact:
                return fail("fork_missed")
            if not parked or hypot(offset, z-bz) <= .003:
                return fail("screw_not_released" if hypot(offset, z-bz) <= .003 else "parking_unstable")
        else:
            if not picked:
                return fail("pickup_failed")
            if not caught:
                return fail("thread_not_caught")
            if seat_error > .00008 or abs(q[3]) > .12:
                return fail("screw_not_seated")
            if hypot(offset, z-bz) < .003:
                return fail("bit_not_withdrawn")

    result["ok"] = True
    return result
