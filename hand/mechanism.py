"""Placement of original PRINT_E meshes, in mm.

Each tuple is (manifest number, xyz, extrinsic XYZ degrees), i.e. Rz @ Ry @ Rx.
Origin for master() and driver() is the wrist_roll gripper joint, +Z back
towards the arm. For dock() it is the foot of the wall on the robot side
(+X away from the arm). All offsets undo PRINT_E's individual bed alignments.
Sources: print transforms, assembly instructions, upstream CAD build_changer,
build_master_v4, build_dock_v5 and gt_checks.TD (see vendor notices).
"""
from math import cos, radians, sin

# TCP of the FR1 is 186.10 mm from the wrist in the Rev E trajectory file.
# 115.2556 mm is the true nominal offset from the face to the tips.
# Original master v4 nominal seat 70.7 mm differs by 0.1444 mm. Keep the
# convention used to check Rev E until the actual assembly has been measured.
FACE_MM = 186.1 - 115.25559997558594
DOCK_FACE = (-7.0, 0.0, 100.0)
DOCK_WRIST = (-7.0 - FACE_MM, 0.0, 100.0)
DOCK_RPY = (0, -90, 0)
ZERO = (0, 0, 0)
FLIP = (180, 0, 0)


def master(blade_deg=0.0, locked=True, *, carrier=5):
    """One carrier (#05, alternatively #04) and three of the six #07 plungers.

    blade_deg is joint 6 rotation relative to the zero-aligned coupler slot.
    Locked state includes the spring lift. The lock ramp itself has no dynamics.
    """
    if carrier not in (4, 5):
        raise ValueError('master carrier must be #04 or #05')
    pieces = [
        (1, (0.5, 0, -14.5), ZERO),
        (2, (0.5, 0, -52.95), ZERO),
        (3, (0.5, 0, -14.5), ZERO),
        (58, (0.5, 0, -14.5), FLIP),
        (59, (0.5, 0, -14.5), FLIP),
        (36, (0.5, 0, -69.5), ZERO),
        (6, (0.5, 0, -75), ZERO),
    ]
    # Mesh 07 includes its polar placement at 75 deg. Rotate its eccentric
    # origin and the tool carrier around the common horn axis, not the bed.
    for ident, angle, height in [
        (carrier, blade_deg, -52.15),
        *((7, a, -61.0 + ((71.0 - FACE_MM) if locked else 0.0)) for a in (0, 120, 240)),
    ]:
        pos = (0.5 * cos(radians(angle)), 0.5 * sin(radians(angle)), height)
        pieces.append((ident, pos, (180, 0, angle)))
    return pieces


def dock(kind='FR1'):
    """One 8-part dock. Seated driver/FR1 wrist frame at DOCK_WRIST, DOCK_RPY.

    The coupler axis lies 100 mm above the table, with a 2 mm gap from
    the back of the coupler plate to the wall. Both pad disks and the
    columns are placed over nominal 0.40 mm mounting tape.
    """
    if kind not in ('PH1', 'HEX', 'FR1'):
        raise ValueError('dock kind must be PH1, HEX or FR1')
    col = 37 if kind == 'FR1' else 15
    return [
        (11, ZERO, ZERO), (12, ZERO, ZERO),
        (13, (0, 0, 15.6), FLIP), (14, (0, 0, 15.6), FLIP),
        (col, (0, 0, 6.4), ZERO), (col + 1, (0, 0, 6.4), ZERO),
        (39, (-0.4, 0, 100), (0, -90, 0)),
        (39, (-0.4, -54, 100), (0, -90, 0)),
    ]


def driver(kind, blade_deg=0.0, stroke_mm=0.0, *, pair='B', small_collar=False,
           spacers=(45,)):
    """Attach the PH1 or HEX screwdriver at the wrist, +Z towards the arm.

    Only #09, #10, the adapter and the purchased holder and bit spin. The
    guided carrier slides axially by 0..3 mm. The printed #48/#49 flexure
    is drawn undeformed, so this is not a simulation of its spring force.
    Default: pair B, standard collar, one 12.8 mm spacer (guide's *example*
    holder shoulder length 35 mm). Select measured spacer stack on assembly.
    The casing front is 99.95 mm from the face, the holder seat 97.75 mm.
    No purchased holder or tip geometry in PRINT_E. Use measured extension
    from that seat to calculate the actual TCP. Rev E nominal wrist-to-bit
    186.1 mm at zero stroke is only a trajectory assumption.
    """
    if kind not in ('PH1', 'HEX') or pair not in ('A', 'B'):
        raise ValueError('expected PH1/HEX with matching A/B carrier and key')
    if not 0 <= stroke_mm <= 3:
        raise ValueError('driver axial stroke is 0..3 mm')
    d = int(kind == 'HEX')
    k = 2 * d + int(pair == 'B')
    axial = (0, 0, blade_deg)
    slide = stroke_mm
    # z0 refers to the first printed layer in tool coordinates. The
    # reaction sleeve and coupler shaft were printed upside down.
    layout = [
        (8, -5, ZERO), (9, -7, axial), (10, -4.2, (180, 0, blade_deg)),
        (21+d, -43, ZERO), (46+d, -44.9, axial), (23+d, -77, ZERO),
        (25+d, -48.35, FLIP), (48+d, -64.25, ZERO),
        (27+k, -97.75+slide, ZERO), (31+d, -80, ZERO),
        (35 if small_collar else 33+d, -99.95+slide, ZERO),
        (50+d, -41, ZERO), (52+d, -76.18, ZERO),
        (54+k, -96.375+slide, ZERO),
    ]
    # Rear shoulder of the holder bears on a spacer stack against
    # the flat annular land at z=-49.50. Thickest closest to the land.
    if len(set(spacers)) != len(spacers) or any(n not in range(40, 46) for n in spacers):
        raise ValueError('use each of spacers #40..45 at most once per tool')
    z = -49.5 + slide
    for n in sorted(spacers, reverse=True):
        z -= 0.4 * 2 ** (n - 40)
        layout.append((n, z, ZERO))
    return [(n, (0, 0, z-FACE_MM), r) for n, z, r in layout]
