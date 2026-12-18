# SPDX-License-Identifier: GPL-3.0-or-later
"""Local diagnostic, NOT the actuator or a free 6-D pickup.

The trace is measured at the wrist, in the dock frame. We check the entry
corridor in the measured trace, then solve two reduced *contact* problems:
05 in the slot of 09, and the three radial pins of 08 crossing the cam of
36 against the three sprung 07 plungers. Coordinates are SI inside MuJoCo.
No reads of the nominal locked flag, no weld constraint or hardware access.

References: chaseab/so101-toolchanger cad/build_changer{,_v4}.py,
cad/build_master_v4.py, sim/{geom,tcsim}.py, docs/BUILD.md and
swap/swap_routine.py. E ring is the modified D part, without a print pause.
The physical models describe the working faces only. This does not model
pin glue, tilt, dock compliance, axial pressing force of the arm or wear.
"""
from functools import lru_cache
import math

import mujoco as mj
import numpy as np
from hand.geometry import FACE_MM, read_print
from vendor.toolchanger.swap.swap_routine import Config

CFG = Config()
STEP = 0.0004
RAD = math.pi / 180
R = .020  # unwrapped effective pin track, m, between radii 15.8 and 23 mm
RATE = 5.0  # N/mm, upstream assumption, not measured
PRELOAD = 10. - 8.05  # mm
CAP = 30. * .0980665 * CFG.roll_torque_twist
DRIVE_CAP = .25
DEPTH = (52.15 + 12.25) - (FACE_MM + 7. - 17.30)  # E05 tip vs E09
SLOT_LIMIT = math.degrees(math.asin(1.8 / math.hypot(1.6, 5.5)) - math.atan2(1.6, 5.5))
MASSES = {"FR1": .129, "PH1": .144, "HEX": .143}  # kg, including tool coupling


def _header():
    return f"""<mujoco>
    <compiler angle="radian"/>
    <option timestep="{STEP}" gravity="0 0 0" integrator="implicitfast"
            cone="elliptic" tolerance="1e-10" iterations="40"/>
    <default>
        <geom solref=".001 1" solimp=".995 .9999 .00002" condim="3"
              friction=".12 .0001 .0001"/>
    </default>
    """


@lru_cache(maxsize=6)
def _cam_model(mass, rate):
    # Unwrap the ring into a track. X increases from entry to the V seat.
    # Three rows share that profile. The pins follow it under the action
    # of separate preloaded sliders. The first 18 degrees have no ramp.
    def arc(deg):
        return R * RAD * (deg - 45.)

    xml = _header() + '<worldbody>'
    tangent = -.0016 * math.sqrt(3)
    path = [(arc(16), 0.), (arc(18), 0.), (arc(37), .0019),
            (tangent, .0019), (0., .0003)]
    for (x0, z0), (x1, z1) in zip(path, path[1:]):
        a = math.atan2(z1-z0, x1-x0)
        thick = .00045
        cx = (x0+x1)/2 + thick*math.sin(a)
        cz = (z0+z1)/2 - thick*math.cos(a)
        hw = math.hypot(x1-x0, z1-z0)/2
        xml += f'<geom type="box" size="{hw} .03 {thick}" pos="{cx} 0 {cz}" euler="0 {-a} 0"/>'
    # Steel 3 x 12 pairs, here extended across the three identical rows.
    for sign in (-1, 1):
        x = sign*.0015
        h = .0028 - math.sqrt(3)*.0015
        xml += f'<geom type="cylinder" size=".0015" fromto="{x} -.03 {h} {x} .03 {h}" />'
    xml += '<geom type="box" pos=".00605 0 .00225" size=".00295 .03 .00225"/>'
    # q0 is prescribed relative twist in arc metres. q1 (z) is free.
    # A reflected inertia of 10 kg * (20 mm)^2 = 0.004 kg m² keeps the
    # imposed drive stiff during contact. A fresh data instance is used
    # for the release test. No change of inertia at handoff.
    xml += f"""
    <body name="plate">
       <joint type="slide" axis="1 0 0" name="track" armature="10"/>
       <joint type="slide" axis="0 0 1" name="compression" damping="3"/>
       <inertial mass="{mass}" pos="0 0 0" diaginertia=".0001 .0001 .0001"/>
       <geom type="box" pos="0 0 .007" size=".014 .029 .001" contype="2" conaffinity="2"/>
    """
    for y in (-.016, 0., .016):
        xml += f'<geom type="sphere" size=".0015" pos="0 {y} .0025"/>'
    xml += '</body>'
    # Plunger positions are mm converted to SI. Contact begins at q1 = 0.
    # Spring forces are axial and push toward the radial pins. Extra friction
    # of the three balls at R=29 mm is accounted for by a separate bound.
    for i, y in enumerate((-.016, 0., .016)):
        xml += f"""
        <body name="p{i}" pos="0 {y} .0099845">
          <joint type="slide" axis="0 0 1" range="0 .003" limited="true"
                 stiffness="{rate*1000}" springref="-.00195" damping="4"
                 armature=".01" solreflimit=".001 1" solimplimit=".99 .999 .00005"/>
          <geom type="sphere" size=".0019845" mass=".00046" contype="2" conaffinity="2"
                priority="1" friction=".002 .0001 .0001"/>
        </body>"""
    return mj.MjModel.from_xml_string(xml+'</worldbody></mujoco>')


def _track(tool, roll, pick, rate):
    mass = MASSES[tool]
    model = _cam_model(mass, rate)
    d = mj.MjData(model)
    # The trace dictates only the rotation, never the pin height. The axial
    # 1-g equivalent load is a separate pull test (real gravity is transverse
    # while horizontal), and seats the pins while they are inside the track.
    d.qfrc_applied[1] = -mass*9.81
    x = -roll * RAD * R
    d.qpos[0] = x[0]
    d.qpos[1:] = 0 if pick else .0003
    if pick:
        d.qpos[1] = -.0004
    peak = stroke = force = 0.
    last = x[0]
    for i, px in enumerate(np.r_[np.full(90,x[0]), x, np.full(90,x[-1])]):
        d.qpos[0] = px
        d.qvel[0] = (px-last)/STEP
        last = px
        mj.mj_step(model, d)
        if i >= 90:
            stroke = max(stroke, d.qpos[2]*1000.)
            f = max(0.,rate*(PRELOAD+d.qpos[2]*1000.))
            force = max(force,f)
            peak = max(peak, abs(d.qfrc_constraint[0])*R + 3*f*.029*.12)
    seat = d.qpos[1]*1000.
    # No position command during the hold. Apply a reverse torque to the tool.
    if pick:
        d.qfrc_applied[0] = -DRIVE_CAP/R
        mj.mj_step(model,d,nstep=500)
    residual = float(-d.qpos[0]/(R*RAD))
    return dict(peak_roll_nm=float(peak), max_stroke_mm=float(stroke),
                spring_n=float(force), seat_rise_mm=float(seat),
                free_roll_deg=residual, free_rise_mm=float(d.qpos[1]*1000.))


@lru_cache(maxsize=1)
def _blade_model():
    """Use only the working end of actual E05, and E09 cheeks separately.

    One convex hull of all of 09 would incorrectly close the blade slot.
    z=0 is the mouth of 09. Negative z is insertion. Blade z is its tip.
    """
    parts = read_print()  # includes the SHA checks for the E print set

    def vertices(n):
        binary = parts[n].path.read_bytes()
        v = np.frombuffer(binary, dtype=np.dtype('3f4,(3,3)f4,u2'), offset=84)
        return np.unique(v['f1'].reshape((-1, 3)), axis=0).astype(float)

    def mesh(name, v):
        pts = ' '.join('%.9g' % (x*.001) for x in v.flat)
        return f'<mesh name="{name}" vertex="{pts}"/>'

    blade = vertices(5)
    blade = (blade[blade[:, 2] > 7.36] - [-.5, 0, 12.25]) * [1, -1, -1]
    slot = vertices(9) - [0, 0, 17.30]
    xml = _header() + '<asset>' + mesh('tip', blade)
    for sign, name in ((-1, 'left'), (1, 'right')):
        xml += mesh(name, slot[(slot[:, 2] >= -5.) & (slot[:, 0]*sign > 1.799)])
    xml += """</asset><worldbody>
      <body name="05" mocap="true">
        <geom type="mesh" mesh="tip"/>
      </body>
      <body name="09">
        <joint type="hinge" axis="0 0 1" damping=".0001" frictionloss=".01" solreffriction=".001 1" solimpfriction=".995 .999 .0001"/>
        <inertial mass=".01" pos="0 0 -.004" diaginertia=".000003 .000003 .000005"/>
        <geom type="mesh" mesh="left"/>
        <geom type="mesh" mesh="right"/>
      </body>
    </worldbody></mujoco>"""
    return mj.MjModel.from_xml_string(xml)


def _probe(depth, phase, limit):
    """Independent ±5° engagement probe. Passive rotor has no actuator."""
    model = _blade_model()
    turns, torque = [], 0.
    for sign in (-1, 1):
        d = mj.MjData(model)
        d.mocap_pos[0, 2] = -depth*.001
        for a in np.linspace(0., 1., 300):
            angle = (phase + sign*5.*a*a*(3.-2.*a))*RAD
            d.mocap_quat[0] = [math.cos(angle/2), 0, 0, math.sin(angle/2)]
            mj.mj_step(model, d)
            # First solver row is the rotor's friction loss. Only the
            # contact rows of the one-DOF Jacobian load the driving blade.
            torque = max(torque, abs(d.efc_J[1:] @ d.efc_force[1:]))
            if torque > limit:
                break
        turns.append(float(sign*d.qpos[0]/RAD))
    return dict(probe_turn_deg=turns, peak_blade_nm=float(torque))


def _phase(a):
    # The symmetric slot repeats every 180°, not every turn of the bayonet.
    return (a + 90.) % 180. - 90.


def exchange(tool, action, trace, *, spring_rate=RATE, roll_cap_nm=CAP):
    """Diagnose one observed exchange. No assumptions about the nominal time.

    Columns: t seconds (starts at 0), relative face dx, dy, dz in dock mm,
    wrist roll and actual unwrapped shaft angle, degrees. At entry the slot
    of 09 is indexed at zero, including FR1. The parked phase of the pinion
    20 is NOT the blade command. q6 + roll is the blade angle in the dock.
    """
    if tool not in MASSES or action not in ('pick', 'drop'):
        raise ValueError('unknown tool or action')
    a = np.asarray(trace, float)
    if (a.ndim != 2 or a.shape[1] != 6 or len(a)<2 or not np.isfinite(a).all()
            or abs(a[0,0])>1e-8 or np.any(np.diff(a[:,0])<=0)):
        raise ValueError('trace must be finite Nx6 with strictly increasing t from 0')
    if not (0 < spring_rate < 100 and 0 < roll_cap_nm <= CAP+1e-8):
        raise ValueError('invalid spring rate or torque limit')

    pick = action=='pick'
    _, x, _, z, roll, _ = a.T
    errors = []
    metrics = {}
    report = dict(tool=tool, action=action, ok=False, failures=errors, metrics=metrics,
                  limits=dict(roll_nm=roll_cap_nm, drive_nm=DRIVE_CAP,
                              slot_deg=SLOT_LIMIT, bore_mm=.8, dock_side_mm=.4,
                              lock_deg=CFG.lock_window_deg, spring_travel_mm=3.),
                  assumptions=[
                      'Local tests only. Pickup inferred from trace, no 6D free-tool transfer.',
                      'Axial seating screen +/-0.6 mm. Lift screen 30 mm. Both are assumptions.',
                      'E05/E09 separate STL working faces. Centred rotor, free yaw, 0.01 Nm drag, +/-5 deg probe.',
                      'E36 symmetric ramps unwrapped at R20 mm, three D3 pins and three preloaded plungers.',
                      f'Assumed {spring_rate:g} N/mm each, 1.95 mm preload and friction 0.12. Not measured.',
                      f'{MASSES[tool]*1000:g} g tool. Axial 1g pull, plus reverse 0.25 Nm for 0.2 s on pick.',
                      'No tilt, glue, bearing play, magnets, dock release force, servo thermal or wiring model.',
                      '85% of stall is a short twist limit only. Upstream transients and stop impact may exceed this estimate.'
                  ])

    def need(cond, message):
        if not cond:
            errors.append(message)

    # Locate the actual change of direction through the twist's halfway
    # angle, disambiguating the roll-in far away and the unloaded return.
    mid = CFG.twist_deg/2
    cross = (roll[:-1]>=mid)&(roll[1:]<mid) if pick else (roll[:-1]<=mid)&(roll[1:]>mid)
    crossings = np.flatnonzero(cross)
    if not crossings.size:
        errors.append('no_twist')
        return report
    i = int(crossings[np.argmin(np.hypot(x[crossings],z[crossings]))])
    # Both directions are checked in pick order for geometry only. Dynamics
    # below always run forward, including during removal.
    ordered = a if pick else a[::-1]
    j = i if pick else len(a)-i-2
    r = ordered[:,4]
    before = np.flatnonzero(ordered[:j+1,1] < -DEPTH)
    after = np.flatnonzero(np.abs(r[j+1:]) <= CFG.lock_window_deg)
    if not before.size or not after.size:
        errors.append('no_seat_or_separation')
        return report
    enter = before[-1]+1
    stop = j+1+after[0]
    # End the physical twist at the closest measured approach to the V.
    last = np.flatnonzero((np.abs(ordered[stop:,3])>1.0) |
                          (np.abs(ordered[stop:,1])>1.0))
    end = stop+int(last[0]) if last.size else len(ordered)
    end = max(stop+1,end)
    lock = stop+int(np.argmin(np.abs(r[stop:end])))
    window = ordered[enter:lock+1]
    if len(window)<3:
        errors.append('insufficient_twist_samples')
        return report
    # At the bore (after the lead-in) the tip is nearly centred, and the
    # plate pins must enter through all three angular windows before twisting.
    bore = np.flatnonzero(ordered[:enter,1]<-8.)
    bore = int(bore[-1]+1) if bore.size else 0
    aperture = ordered[bore:enter+1]
    entry_err = float(np.max(np.abs(aperture[:,4]-CFG.twist_deg)))
    # E36 window +/-16 deg, less the angular half-width of a D3 pin at R14.
    radial = np.hypot(ordered[bore:lock+1,2], ordered[bore:lock+1,3])
    start_turn = np.flatnonzero(r[enter:j+1] > 40.)
    s = enter + int(start_turn[-1]) if start_turn.size else enter
    turn = ordered[s:lock+1]
    phase = _phase(window[:,4]+window[:,5])
    max_phase = float(np.max(np.abs(phase)))
    # E09 width is along the local tool X (dock Z). This is an advisory
    # clearance estimate with no transverse float and nominal throat width.
    angle = np.abs(phase)*RAD
    clear = 1.8-1.6*np.cos(angle)-5.5*np.sin(angle)-np.abs(window[:,3])
    depth = float(DEPTH + np.min(turn[:,1]))
    seat_depth = float(DEPTH + ordered[lock,1])
    metrics.update(entry_error_deg=entry_err, phase_error_deg=max_phase,
                   fixed_slot_margin_mm=float(np.min(clear)),
                   lock_error_deg=float(abs(r[lock])), side_mm=float(np.max(np.abs(turn[:,2]))),
                   radial_mm=float(np.max(radial)), axial_mm=float(np.max(np.abs(turn[:,1]))),
                   blade_min_depth_mm=depth, blade_seat_depth_mm=seat_depth,
                   lock_time_s=float(ordered[lock,0]),
                   release_gap_mm=float(-ordered[0,1] - (18.5-(FACE_MM+7-75))),
                   lift_mm=float(ordered[-1,3]))
    need(entry_err < 16.-math.degrees(math.asin(1.5/14.)), 'missed_window')
    need(metrics['radial_mm']<=.8, 'bore_offset')
    need(metrics['side_mm']<=.4, 'dock_side_clearance')
    # 0.3 mm from lock to entry; 0.6 mm from lock to crest.
    # This is a conservative seating screen, not elastic compensation.
    need(metrics['axial_mm']<=.60, 'axial_seat')
    need(depth>2.4 and seat_depth<5., 'blade_depth')
    need(max_phase <= SLOT_LIMIT, 'blade_phase')
    need(metrics['release_gap_mm']>0., 'insufficient_retreat')
    need(metrics['lift_mm']>=30., 'incomplete_lift')
    need(np.max(np.abs(r[lock:])) < CFG.lock_window_deg, 'lost_index')
    need(s < j, 'incomplete_twist')
    need(abs(ordered[lock,3])<=.4, 'not_on_dock_floor')
    if errors:
        return report

    # Additional spin probe at the measured seat (not a command to the arm).
    probe = _probe(seat_depth, float(phase[-1]), DRIVE_CAP)
    metrics.update(probe)
    need(min(probe['probe_turn_deg']) > .5, 'no_rotor_drive')
    need(probe['peak_blade_nm'] <= DRIVE_CAP, 'blade_torque')

    # The measured approach already admits the pins through the windows.
    # Follow the loaded arc starting 19 deg before the V; the spring load
    # starts about 17 deg before the V. Replay in time, not by frame number.
    k = np.flatnonzero(r[j:lock+1] <= 19.)[0]+j
    path = ordered[k-1:lock+1]
    if not pick:
        path = path[::-1]
    times = np.arange(path[0,0], path[-1,0], STEP)
    sample = np.interp(np.r_[times,path[-1,0]], path[:,0], path[:,4])
    result = _track(tool, sample, pick, spring_rate)
    metrics.update(result)
    metrics['roll_margin_nm'] = float(roll_cap_nm-result['peak_roll_nm'])
    metrics['blade_margin_nm'] = DRIVE_CAP-probe['peak_blade_nm']
    need(result['peak_roll_nm'] <= roll_cap_nm, 'roll_torque')
    need(.55 < result['max_stroke_mm'] < 3., 'missed_crest_or_bottomed')
    if pick:
        need(abs(result['free_roll_deg']) < CFG.wiggle_slack_deg and
             abs(result['free_rise_mm']-.3)<.12, 'failed_hold')
    else:
        need(result['seat_rise_mm'] < .05 and result['free_roll_deg']>=18.,
             'failed_release')
    report['ok'] = not errors
    return report
