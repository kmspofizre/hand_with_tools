"""Independent 3 mm load test in MuJoCo, revision E. No robot I/O.

Origin is the upper seat of 61. The two 67 tips are prescribed mocap bodies.
The 66 bar, 62 cassette and 92 g fan each have six free degrees of freedom.
There are no welds or kinematic updates to the payload. This checks only
vertical pickup from the lower shelves and release, not reach, the horizontal
slide, TPU compliance, friction calibration, wire drag or servo effort.

STLs are read unmodified from the print set. Their convex hulls would fill
the slots, so local contact faces are represented by separate boxes in mm.
Verify the print archive hashes before using those proxies. No arm dynamics.
"""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

STL = Path(__file__).resolve().parents[1] / "assets/print_E/STL"
SHA = {
    61: '1f7f68ac3afd3d4a8145d850a25520a3be24b53dcda003ce0cb98ea52f65e625',
    62: 'c2095f0935f37ef2382d8fadd53fde063a610b2d5bfb8ef637d636f62665700c',
    66: 'afc219fa81d26314294ed3849a4b1d6201a43d7c820464807df43ed4dab2c87f',
    67: '53a5ff273fb4fc9dfd7618ece4f0820d0b5e8e0c0230e0a46570e7a9919d7d40',
}
# Nominal PrusaSlicer estimates including supports and nominal fan mass.
MASS = {'cassette': 0.04366, 'bar': 0.01739, 'fan': 0.092}
G = 9.81


def _mm(*values):
    return ' '.join(f'{v * 0.001:.12g}' for v in values)


def _box(body, name, x0, x1, y0, y1, z0, z1):
    """Contact box in local millimetres. Bounds may be reflected."""
    a, b = np.array([x0, y0, z0]), np.array([x1, y1, z1])
    ET.SubElement(body, 'geom', name=name, type='box', group='3',
                  pos=_mm(*((a+b)/2)), size=_mm(*(abs(b-a)/2)), rgba='0 0 0 0')


def _visual(body, part, rgb, origin=(0, 0, 0)):
    # Undo the slicer orientation of 66/67 (a quarter turn around X).
    ET.SubElement(body, 'geom', type='mesh', mesh=f'E{part}', pos=_mm(*origin),
                  euler='-90 0 0' if part in (66, 67) else '0 0 0',
                  rgba=rgb+' 1', contype='0', conaffinity='0', density='0')


def contact_xml(stl=STL):
    """Build the verified contact tree for the local test and transport replay."""
    xml = ET.fromstring("""
    <mujoco model="E lift contact">
      <compiler angle="degree"/>
      <option timestep="0.00025" gravity="0 0 -9.81" cone="elliptic"
              integrator="implicitfast" iterations="70" tolerance="1e-10"/>
      <default>
        <geom solref="0.001 1" solimp="0.96 0.99 0.0001" friction="0.35 0.001 0.0001"/>
      </default>
    </mujoco>""")
    assets = ET.SubElement(xml, 'asset')
    for n, digest in SHA.items():
        path, = Path(stl).rglob(f'{n}_*.stl')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Print file {path.name} differs from revision E')
        ET.SubElement(assets, 'mesh', name=f'E{n}', file=str(path.resolve()),
                      scale='0.001 0.001 0.001')

    world = ET.SubElement(xml, 'worldbody')
    _visual(world, 61, '.44 .52 .59', (0, 0, -8.1))

    def free(name, z, center, inertia):
        # STL volume moments in mm² for 62 and 66, assuming even density.
        mass = MASS[name]
        body = ET.SubElement(world, 'body', name=name, pos=_mm(0, 0, z))
        ET.SubElement(body, 'freejoint')
        tensor = ' '.join(str(v * 1e-6 * mass) for v in inertia)
        ET.SubElement(body, 'inertial', pos=_mm(*center), mass=str(mass), fullinertia=tensor)
        return body

    cassette = free('cassette', 0, (0, -3.417, 11.246),
                    (986.932, 2137.249, 2648.607, 4.824, 0, 33.932))
    _visual(cassette, 62, '.05 .52 .49')
    bar = free('bar', 31.5, (0, 0, 7.513), (41.169, 1421.723, 1404.554, 0, 0, 0))
    _visual(bar, 66, '.95 .53 .12', (0, -6, 24))
    _box(bar, 'beam', -66, 66, -6, 6, 0, 11)
    _box(bar, 'stem', -8, 8, -6, 6, 11, 20)
    _box(bar, 'head', -11.8, 11.8, -6, 6, 20, 24)

    # The unprinted fan is a free 92 x 92 x 25 mm rigid envelope.
    fan = free('fan', 3.9, (0, 0, 12.5),
               ((92**2+25**2)/12, (92**2+25**2)/12, 92**2/6, 0, 0, 0))
    ET.SubElement(fan, 'geom', name='fan_envelope', type='box', pos=_mm(0, 0, 12.5),
                  size=_mm(46, 46, 12.5), rgba='.18 .25 .34 1')
    for side, label in ((1, 'right'), (-1, 'left')):
        s = side
        # The two diagonal nut seat tops of 61. Ignore holes, ribs and bevels.
        _box(world, 'seat_'+label, s*35, s*47, s*35, s*47, -1.1, 0)
        _box(cassette, 'rail_'+label, s*34, s*47.4, -50, 50, 0, 3.9)
        _box(cassette, 'back_'+label, s*48, s*56, -15.5, -7.5, 13, 48)
        _box(cassette, 'shelf_'+label, s*48, s*56, -7.5, 7, 29.4, 31.5)
        _box(cassette, 'hook_'+label, s*48, s*56, -7.5, 7.5, 48, 54)
        _box(cassette, 'lip_'+label, s*48, s*56, 7.5, 10, 45.5, 54)
        _box(bar, 'inside_'+label, s*41, s*46.5, -6, 6, 11, 13.7)
        _box(bar, 'outside_'+label, s*57.5, s*66.5, -6, 6, 11, 13.7)
        tip = ET.SubElement(world, 'body', name=label, mocap='true',
                            pos=_mm(s*17, 0, 45.3), euler=f'0 0 {180 if s < 0 else 0}')
        _visual(tip, 67, '.21 .48 .84', (0, -9, 115.25559997558594))
        _box(tip, 'toe_'+label, -1.45, 2.25, -9, 9, .65, 4.2)
        _box(tip, 'roof_'+label, -1.45, 2.25, -9, 9, 12.2, 14.1)
        _box(tip, 'heel_'+label, 2.7, 5, -9, 9, 4.2, 12.2)
        for sign in (-1, 1):
            _box(tip, f'cheek{sign}_{label}', -.4, 2.7, sign*6.8, sign*9, 4.2, 12.2)
    return xml


def model(stl=STL):
    xml = contact_xml(stl)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))


def _smooth(t, start, duration):
    f = min(max((t-start)/duration, 0), 1)
    return f*f*(3-2*f)


def _cycle(m, *, engage):
    data = mj.MjData(m)
    tips = [m.body(name).mocapid[0] for name in ('right', 'left')]
    hook_ids = {m.geom('hook_'+s).id: i for i, s in enumerate(('right', 'left'))}
    toe_ids = {m.geom('toe_'+s).id: i for i, s in enumerate(('right', 'left'))}
    load = np.zeros(6)
    heights, forces, tilts = [], [], []
    for i in range(round(2.0/m.opt.timestep)):
        t = i*m.opt.timestep
        # The payload is unactuated. Only the motion of the two fingertips is imposed.
        closing = _smooth(t, .10, .20) - _smooth(t, 1.65, .20)
        opening = 17 - 6.4*closing if engage else 17
        # Take up 2 mm at fingers + 5.5 mm at hooks, then lift the load by 3 mm.
        z = 45.3 + 10.5*(_smooth(t, .35, .45)-_smooth(t, 1.2, .40))
        for index, direction in zip(tips, (1, -1)):
            data.mocap_pos[index] = (direction*opening*.001, 0., z*.001)
        mj.mj_step(m, data)
        if 0.85 <= t < 1.2 and i%10 == 0:
            heights.append([data.body(k).xpos[2]*1000-h for k, h in (
                ('fan', 3.9), ('cassette', 0), ('bar', 37))])
            tilts.append(np.degrees(np.arccos(np.clip(data.body('cassette').xmat[8], -1, 1))))
            pair = np.zeros(4)
            for j, contact in enumerate(data.contact):
                mj.mj_contactForce(m, data, j, load)
                for gid in contact.geom:
                    if gid in hook_ids:
                        pair[hook_ids[gid]] += load[0]
                    if gid in toe_ids:
                        pair[2+toe_ids[gid]] += load[0]
            forces.append(pair)
    if np.any(data.warning.number):
        raise RuntimeError('MuJoCo reported solver warnings')
    trajectory = np.asarray(heights)
    mean_force = np.mean(forces, axis=0).round(4).tolist()
    return {
        'fan_hold_min_mm': round(float(trajectory[:,0].min()), 4),
        'fan_hold_max_mm': round(float(trajectory[:,0].max()), 4),
        'cassette_hold_min_mm': round(float(trajectory[:,1].min()), 4),
        'bar_hold_min_mm': round(float(trajectory[:,2].min() + 5.5), 4),
        'hook_normal_n': mean_force[:2],
        'toe_normal_n': mean_force[2:],
        'max_tilt_deg': round(float(max(tilts)), 4),
        'end_height_error_mm': round(float(max(abs(data.body(k).xpos[2]*1000-h)
            for k, h in (('fan', 3.9), ('cassette', 0), ('bar', 31.5)))), 4),
    }


def run(stl=STL):
    m = model(stl)
    trial = _cycle(m, engage=True)
    control = _cycle(m, engage=False)
    checks = {
        'loaded_lift': 2.9 <= trial['fan_hold_min_mm'] <= trial['fan_hold_max_mm'] <= 3.1,
        'cassette_lifted': trial['cassette_hold_min_mm'] >= 2.9,
        'bar_lifted': trial['bar_hold_min_mm'] >= 8.4,
        'both_hooks': min(trial['hook_normal_n']) > 0.45,
        'both_toes': min(trial['toe_normal_n']) > 0.45,
        'weight_balance': abs(sum(trial['toe_normal_n']) - sum(MASS.values())*G) < .02,
        'released': trial['end_height_error_mm'] < .05,
        'negative_control': abs(control['fan_hold_max_mm']) < .05 and max(control['toe_normal_n']) < .01,
    }
    return {'ok': all(checks.values()), 'engine': mj.__version__, 'checks': checks,
            'mass_g': {k: round(v*1000, 2) for k,v in MASS.items()},
            'trial': trial, 'open_fingers': control,
            'scope': 'Rigid local vertical contacts, 3 free bodies, prescribed fingertips, 0.35 s hold.'}


if __name__ == '__main__':
    report = run()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['ok'] else 1)

