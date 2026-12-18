"""One-way MuJoCo replay of FR1 TCP traces. All workpieces are free bodies.

Trace columns: seconds from zero, global tip x,y,z and half-opening s, mm.
Fixed yaw per operation. The arm drives the wrist, contact reactions do not
feed back into its controller. Only the wrist and jaws are prescribed.
Rigid local contact patches approximate the Rev E print surfaces. No TPU
flex, cable, tool lock or servo control model. No hardware dependencies.
"""
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .contact import G, MASS, _box, _mm, contact_xml
from .geometry import A, B, BRIDGES, REST, TRAY, rz

FR1_KG = .129
PARK = {"left": REST[0], "right": REST[1]}
_SIDES = ((1, "right"), (-1, "left"))
_B = np.subtract(B, A)
_GRILLE = np.array([A[0], A[1], 48.8])


def _rig(transfer, floor):
    xml = contact_xml()
    world = xml.find("worldbody")
    if not transfer:
        # Keep only verified E67 tips for the two friction-grasp tests.
        for child in list(world):
            if child.get("name") not in ("right", "left"):
                world.remove(child)
        xml.find("option").set("impratio", "50")
    ET.SubElement(world, "geom", name="table", type="plane", pos=_mm(0, 0, floor),
                  size="0 0 .002")
    # Translate the two tips on slides. Unlike mocap, joint velocities give
    # the contact solver tangential surface speeds during transport.
    wrist = ET.SubElement(world, "body", name="FR1")
    for axis in ("1 0 0", "0 1 0", "0 0 1"):
        ET.SubElement(wrist, "joint", type="slide", axis=axis)
    ET.SubElement(wrist, "inertial", pos="0 0 .091", mass=".0828",
                  diaginertia=".00009 .00009 .00009")
    for _, label in _SIDES:
        jaw = world.find(f"./body[@name='{label}']")
        world.remove(jaw)
        wrist.append(jaw)
        del jaw.attrib["mocap"]
        jaw.set("pos", "0 0 0")
        ET.SubElement(jaw, "joint", type="slide", axis="1 0 0", limited="true",
                      range=".00145 .021")
        ET.SubElement(jaw, "inertial", pos="0 0 .055", mass=".0231",
                      diaginertia=".00003 .00003 .00003")
    return xml, world


def _transfer_model(*, as_xml=False):
    xml, world = _rig(True, -A[2])
    bar = world.find("./body[@name='bar']")
    case = world.find("./body[@name='cassette']")
    yb, zb = _B[1:]
    bar.set("pos", _mm(0, yb, 16-A[2]))
    for s, label in _SIDES:
        _box(bar, "end_"+label, 66*s, 67.5*s, -6, 6, 1.5, 12.7)
        # 68 parking ledges for a loose 66, with end and side stops.
        _box(world, "park_"+label, 59*s, 73*s, yb-12, yb+12, 2-A[2], 16-A[2])
        _box(world, "stop_"+label, 68.15*s, 73*s, yb-9, yb+9, 16-A[2], 21.5-A[2])
        for t, suffix in ((1, "_n"), (-1, "_s")):
            key = label+suffix
            _box(world, "seatB_"+key, 33*s, 59*s, yb+39*t, yb+55*t, -A[2], zb)
            _box(world, "lipB_"+key, 59*s, 73*s, yb+6.5*t, yb+12*t,
                 16-A[2], 18-A[2])
            _box(world, "guideB_"+key, 51*s, 58*s, yb+36*t, yb+47.5*t, zb, zb+5.6)
            _box(world, "railB_"+key, 34*s, 48*s, yb+51.5*t, yb+55*t, zb, zb+5.8)
            # Straight portions of 61 guide walls and 62 corner stops.
            _box(world, "guideA_"+key, 49.75*s, 61.75*s, 34.25*t, 48.25*t, 0, 7.9)
            _box(case, "rim_"+key, 47.4*s, 49*s, 35*t, 50*t, 1.84, 3.9)
            _box(case, "xstop_"+key, 46.55*s, 49*s, 41.8*t, 49*t, 3.9, 7.3)
            _box(case, "ystop_"+key, 41.8*s, 46.55*s, 46.55*t, 49*t, 3.9, 7.3)
    if as_xml:
        return xml
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def _samples(trace, dt, origin, rotation):
    a = np.asarray(trace, float)
    if a.ndim != 2 or a.shape[1] != 5 or len(a) < 2:
        raise ValueError("Expected N x 5: seconds, TCP x y z, s")
    if not np.isfinite(a).all() or abs(a[0, 0]) > 1e-8 or np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError("Trace must be finite and strictly increasing from t=0")
    if a[-1, 0] < dt:
        raise ValueError("Trace shorter than one integration step")
    if a[:, 4].min() < 0:
        raise ValueError("Negative jaw opening")
    t = np.arange(round(a[-1, 0]/dt)+1)*dt
    q = np.column_stack([np.interp(t, a[:, 0], v) for v in a[:, [1, 2, 3, 4, 4]].T])
    q[:, :3] = (q[:, :3] - origin) @ rotation
    q *= .001
    return q, np.diff(q, axis=0)/dt


def _play(m, trace, origin, rotation, *, preload_n=0., closed_mm=0.):
    """Sample at 100 Hz, integrate at 4 kHz. Payload DOFs are never written."""
    d = mj.MjData(m)
    q, v = _samples(trace, m.opt.timestep, origin, rotation)
    # Dynamically drive the two slides only for an explicitly requested
    # sustained preload. Otherwise replay their measured positions exactly.
    if preload_n < 0 or not np.isfinite(preload_n):
        raise ValueError("Preload is a finite nonnegative force per jaw")
    stride = round(.01/m.opt.timestep)
    for i, velocity in enumerate(v):
        squeezing = preload_n > 0 and q[i, -1]*1000 <= closed_mm+.01
        d.qpos[-5:-2] = q[i, :3]
        d.qvel[-5:-2] = velocity[:3]
        # Feed forward the last reaction on the prescribed wrist slides,
        # avoiding artificial vertical creep from resetting their velocity.
        d.qfrc_applied[-5:-2] = -d.qfrc_constraint[-5:-2]
        d.qfrc_applied[-3] += FR1_KG*G
        if squeezing:
            d.qfrc_applied[-2:] = -preload_n-4*d.qvel[-2:]
        else:
            d.qpos[-2:] = q[i, 3:]
            d.qvel[-2:] = velocity[3:]
            d.qfrc_applied[-2:] = 0.
        mj.mj_step(m, d)
        if i % stride == 0 or i == len(v)-1:
            if np.any(d.warning.number):
                raise RuntimeError("MuJoCo solver warning during FR1 replay")
            yield i*m.opt.timestep, d


def _result(checks, evidence, samples, trajectory):
    checks = {name: bool(value) for name, value in checks.items()}
    out = {"ok": all(checks.values()), "checks": checks, "evidence": evidence}
    if trajectory:
        out["trajectory"] = samples
    return out


def _tilt(body):
    return float(np.degrees(np.arccos(np.clip(body.xmat[8], -1, 1))))


def transfer(trace, *, trajectory=False):
    """A→B→A with a loose bar initially parked at B.

    Optional trajectory columns: t, bar XYZ, cassette XYZ, fan XYZ. Coordinates
    are global mm at the part origins (bottom centre, not centres of mass).
    """
    m = _transfer_model()
    pairs = [frozenset((m.geom("hook_"+side).id, m.geom("beam").id))
             for _, side in _SIDES]
    pairs += [frozenset((m.geom("toe_"+side).id, m.geom("head").id))
              for _, side in _SIDES]
    samples, carrying, seated, tilts = [], [], [], []
    force = np.zeros(6)
    for t, d in _play(m, trace, A, np.eye(3)):
        bar, case, fan = [d.body(k).xpos*1000 + A for k in ("bar", "cassette", "fan")]
        samples.append([t, *bar, *case, *fan])
        tilts.append(max(_tilt(d.body("cassette")), _tilt(d.body("fan"))))
        # During the crossing the cassette and fan must both be airborne,
        # carried on both hooks, with load passing through both 67 toes.
        if -65 < case[1] < 40:
            loads = np.zeros(4)
            for k, c in enumerate(d.contact):
                key = frozenset(c.geom)
                if key in pairs:
                    mj.mj_contactForce(m, d, k, force)
                    loads[pairs.index(key)] += force[0]
            carrying.append([t, case[2], fan[2], *loads])
        if (np.max(abs(case-B)) < .5 and np.max(abs(fan-B-[0, 0, 3.9])) < .6
                and np.max(abs(bar-B-[0, 0, 31.5])) < .6
                and min(d.qpos[-2:]) > .015):
            seated.append(t)
    samples = np.asarray(samples)
    end = samples[-1, 1:].reshape(3, 3)
    target = np.array([(*B[:2], 16.), A, (*A[:2], A[2]+3.9)])
    delta = abs(end-target)
    at_b = seated[len(seated)//2] if seated else np.inf
    moving = np.asarray(carrying).reshape(-1, 7)
    fractions = []
    for direction in (moving[:, 0] < at_b, moving[:, 0] > at_b):
        segment = moving[direction]
        fractions.append(float(np.mean((segment[:, 1] > 28) & (segment[:, 2] > 31)
                                      & (segment[:, 3:] > .2).all(axis=1)))
                         if len(segment) else 0.)
    checks = {
        "carried_to_B": fractions[0] > .9,
        "seated_and_released_at_B": len(seated) >= 10,
        "carried_back_to_A": fractions[1] > .9,
        "returned_cassette": delta[1].max() < .35,
        "returned_fan": delta[2].max() < .5,
        "bar_parked": bool((delta[0] < [.65, .5, .15]).all()),
        "level": max(tilts) < 3.,
    }
    evidence = {
        "fr1_g": 129., "load_g": round(1000*sum(MASS.values()), 2),
        "crossing_support_fraction": np.round(fractions, 4).tolist(),
        "lift_mm": round(float(samples[:, 6].max() - A[2]), 4),
        "max_tilt_deg": round(max(tilts), 4), "B_release_samples": len(seated),
        "end_error_mm": dict(zip(("bar", "cassette", "fan"), delta.round(4).tolist())),
        "scope": "Free rigid bodies, prescribed upright wrist and slides, nominal friction 0.35.",
    }
    return _result(checks, evidence, samples, trajectory)


def _bridge(world, item):
    # 63 in the local jaw frame. The stem is 6.00 x 6.44 mm, in a
    # 6.50 x 7.00 mm pocket. The opposite bridge is rotated 180 degrees.
    _box(item, "stem", -3.22, 3.22, -6.25, -.25, -20.68, -13)
    _box(item, "upright", -5.15, 5.15, -6.75, .25, -13, 10)
    _box(item, "tab", -5.15, 5.15, .25, 7, -8, -2)
    _box(item, "plate", -5.15, 5.15, -22.5, -3.7, 9.05, 13.9)
    for s, label in _SIDES:
        _box(world, "support_"+label, s*3.5, s*7, -7, 1, -21, -13)
    _box(world, "back", -3.5, 3.5, -8, -6.5, -21, -13)
    _box(world, "front", -3.5, 3.5, 0, 2, -21, -13)
    _box(world, "bottom", -3.5, 3.5, -6.5, 0, -23, -20.9)
    return (.05933, -4.68138, -.00293), (125.507, 98.266, 45.161, .65, -.689, 31.288)


def _round_wire(xml, world, item):
    # Alternative contact sensitivity test only. Several coaxial segments
    # permit multiple contact points along the 18 mm wide gripping surface.
    for i in range(-27, 28):
        ET.SubElement(item, "geom", type="cylinder", pos=_mm(0, 2*i, 1.415),
                      size=_mm(.835, 1.), euler="90 0 0")
    # Include the 0.65 mm lead-in on 67, which matters on a round wire.
    section = [(-1.45, .65), (-.8, 0), (2.6, 0), (4.1, .8), (5.5, 3.8),
               (5.5, 4.2), (-1.45, 4.2)]
    vertices = " ".join(_mm(x, y, z) for y in (-9, 9) for x, z in section)
    ET.SubElement(xml.find("asset"), "mesh", name="toe", vertex=vertices)
    for _, label in _SIDES:
        jaw = world.find(f"./body[@name='FR1']/body[@name='{label}']")
        jaw.remove(jaw.find(f"./geom[@name='toe_{label}']"))
        ET.SubElement(jaw, "geom", type="mesh", mesh="toe", name="toe_"+label)


def _grille(xml, world, item, rest, central):
    # Corrected JL-92 orientation: radial struts above the rings. Nominal
    # mass is steel volume of the stand-in STL, not a weighed grille.
    h = np.sqrt(2)*41.25
    if central:
        _round_wire(xml, world, item)
    else:
        _box(item, "spoke", -.84, .84, -55, 55, .58, 2.25)
    _box(item, "cross", -55, 55, -.84, .84, .58, 2.25)
    for s, label in _SIDES:
        # Polygonal eye with open bore for the working corner.
        for i in range(24):
            a = i*np.pi/12
            ET.SubElement(item, "geom", type="box", euler=f"0 0 {15*i}",
                          pos=_mm(3.2*np.cos(a), s*h+3.2*np.sin(a), 0),
                          size=_mm(.95, 4.15*np.tan(np.pi/24), .9))
        ET.SubElement(item, "geom", type="cylinder", pos=_mm(s*h, 0, 0),
                      size=_mm(4.15, .9))
        # Two opposed eyes over the supporting 63 posts.
        if central:
            _box(world, "support_"+label, -4, 4, s*h-4, s*h+4, -6, -.9)
        else:
            _box(world, "support_"+label, s*h-4, s*h+4, -4, 4, -6, -.9)
        # Ring contact patches at the principal axes. Omit decorative spans.
        for r in (9, 16, 44):
            _box(item, f"ring{r}_x"+label, s*(r-.82), s*(r+.82), -3, 3, -.8, .8)
            _box(item, f"ring{r}_y"+label, -3, 3, s*(r-.82), s*(r+.82), -.8, .8)
        x, y, z = rest
        _box(world, "trayX_"+label, x+s*34, x+s*48, y-5, y+5, z-4.8, z-.8)
        _box(world, "trayY_"+label, x-5, x+5, y+s*34, y+s*48, z-4.8, z-.8)
    _box(world, "fan", -49, 49, -49, 49, -31.8, -6.8)
    return (0., 0., .245), (645.94, 645.94, 1290.858, 0., 0., 0.)


def _pinch_model(kind, tray_xy, reverse, *, as_xml=False):
    if kind in PARK:
        origin = np.asarray(BRIDGES[0 if kind == "left" else 1])
        target = np.asarray(PARK[kind])
        rotation = rz(90 if kind == "left" else -90)
        mass, closed = .0034, 6.6
    elif kind in ("grille", "grille_center"):
        origin = _GRILLE
        target = np.array([*tray_xy, 4.8])
        rotation = rz(-45 if kind == "grille" else 45)
        mass, closed = .0274, 5.6 if kind == "grille" else 2.29
    else:
        raise ValueError("Expected grille, grille_center, left or right")
    rest = (target-origin) @ rotation
    xml, world = _rig(False, -origin[2])
    item = ET.Element("body", name="item", pos=_mm(*rest) if reverse else "0 0 0")
    world.insert(0, item)
    ET.SubElement(item, "freejoint")
    center, moments = (_bridge(world, item) if kind in PARK else
                       _grille(xml, world, item, rest, kind == "grille_center"))
    tensor = " ".join(str(v*1e-6*mass) for v in moments)
    ET.SubElement(item, "inertial", pos=_mm(*center), mass=str(mass), fullinertia=tensor)
    m = xml if as_xml else mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    return m, origin, rotation, target, closed


def _pinch_path(trace, kind, tray_xy, reverse, preload_n):
    m, origin, rotation, park, closed = _pinch_model(kind, tray_xy, reverse)
    samples, tilts = [], []
    for t, d in _play(m, trace, origin, rotation, preload_n=preload_n, closed_mm=closed):
        item = d.body("item")
        samples.append([t, *(origin+rotation @ (item.xpos*1000))])
        tilts.append(_tilt(item))
    details = {
        "part": kind, "preload_n_per_jaw": float(preload_n),
        "part_g": round(1000*float(m.body("item").mass[0]), 3),
        "scope": "Free rigid part and local supports, fixed yaw, friction 0.35. No TPU flex.",
    }
    return np.asarray(samples), np.asarray(tilts), origin, park, details


def _leg(samples, tilts, origin, park, kind, reverse):
    start, target = (park, origin) if reverse else (origin, park)
    delta = abs(samples[:, 1:] - target)
    lift = float(samples[:, 3].max()-samples[0, 3])
    direction = target[:2]-start[:2]
    length = float(np.linalg.norm(direction))
    if length <= 1:
        raise ValueError("Parking position coincides with pickup")
    frac = (samples[:, 1:3]-start[:2]) @ direction / (length*length)
    mid = samples[(frac > .25) & (frac < .75)]
    tolerance = [.25, .28, .2] if reverse and kind in PARK else [.5, .5, .2]
    # The moving part must travel between the intended stations, not merely
    # graze them. Check the last 100 ms independently of how long HOME lasts.
    stable = samples[:, 0] >= samples[-1, 0]-.1
    checks = {
        "started_at_station": np.max(abs(samples[0, 1:]-start)) < .5,
        "lifted": lift > 20.,
        "crossed_above_fixture": bool(len(mid) and np.min(mid[:, 3]) > 65.),
        "full_travel": (frac[-1]-frac[0])*length >= length-1.,
        "kept_level": max(tilts) < 3.,
        "placed": bool((delta[stable] < tolerance).all()),
    }
    evidence = {
        "lift_mm": round(lift, 4), "max_tilt_deg": round(float(max(tilts)), 4),
        "travel_mm": round(float((frac[-1]-frac[0])*length), 4),
        "station_spacing_mm": round(length, 4),
        "end_error_mm": delta[-1].round(4).tolist(),
    }
    return checks, evidence


def pinch(trace, kind, *, preload_n=0., trajectory=False, tray_xy=TRAY[:2], reverse=False):
    """Replay one HOME-to-HOME pickup. Optional trajectory is t and part XYZ.

    Default: use the measured slides exactly. Setting preload_n explicitly
    substitutes a force per jaw during closure to study friction sensitivity.
    Reverse starts a separate trial at the nominal parking location. The
    grille_center experiment needs its own trace (+45 deg yaw, 11 mm from
    the crossing, 0.85 mm above grille reference, half-opening 2.29 mm).
    """
    samples, tilts, origin, park, info = _pinch_path(trace, kind, tray_xy, reverse, preload_n)
    checks, evidence = _leg(samples, tilts, origin, park, kind, reverse)
    return _result(checks, {**info, "reverse": reverse, **evidence}, samples, trajectory)


def roundtrip(outward, back, kind, *, preload_n, trajectory=False, tray_xy=TRAY[:2]):
    """Continue from the actual parked pose. Two HOME-to-HOME traces, each t=0.

    There is no scene reset between trips. The duplicate HOME timestamp at
    the splice is dropped. Unrelated operations during storage are omitted.
    """
    a, b = np.asarray(outward, float), np.asarray(back, float)
    for part in (a, b):
        if (part.ndim != 2 or part.shape[1] != 5 or len(part) < 2
                or abs(part[0, 0]) > 1e-8 or not np.isfinite(part).all()
                or np.any(np.diff(part[:, 0]) <= 0) or part[-1, 0] < .1):
            raise ValueError("Each leg must be a complete time-ordered trace from zero")
    if np.max(abs(a[-1, 1:]-b[0, 1:])) > 1.:
        raise ValueError("The closing and opening HOME poses disagree by more than 1 mm")
    join = a[-1, 0]
    combined = np.vstack((a, b[1:]+[join, 0., 0., 0., 0.]))
    samples, tilts, origin, park, info = _pinch_path(combined, kind, tray_xy, False, preload_n)
    split = int(np.argmin(abs(samples[:, 0]-join)))
    checks = {}
    for leg, subset, reverse in (("outward", slice(None, split+1), False),
                                  ("back", slice(split, None), True)):
        tests, info[leg] = _leg(samples[subset], tilts[subset], origin, park, kind, reverse)
        checks.update({leg+"_"+k: v for k, v in tests.items()})
    info["join_s"] = float(join)
    return _result(checks, info, samples, trajectory)

