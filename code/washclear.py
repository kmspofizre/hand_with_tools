"""Independent, frame-by-frame geometry verification of two M3 washer stacks.

Run in the project root with NumPy, MuJoCo and a C++17 compiler available.
    PYTHONPATH=. S=evidence python3 code/washclear.py nominal resistance

Inputs are the saved NPZ and JSON pairs. The plant's eight pad boxes are not
used here. Each stack is a complete, circular annular cylinder in fan coordinates.
A triangle is clipped to the axial slab, then its attainable radial interval is
tested against the ring, keeping the bore open. A parity test catches enclosure.

Reported signed margins use simultaneous radial and axial dilation in mm.
Positive margins are conservative lower bounds on Euclidean surface distance
(up to 1 micrometre of reporting precision). Negative values quantify intrusion
into the annular material, not force, overlap volume or minimum translation.
A cap is applied to clearances over 8 mm. Poses between samples are not tested.
"""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from hand import geometry as g, scene as sc

S = Path(os.environ.get("S", "evidence"))
CAP = 8.0
LIMIT = 1e-5
CENTRES = np.array([[-41.25, 41.25, 29.4], [41.25, -41.25, 29.4]])


def compile_test(folder):
    lib = Path(folder) / "ring_test.so"
    src = Path(__file__).with_suffix(".cpp")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3",
                    "-shared", "-fPIC", str(src), "-o", str(lib)], check=True)
    func = ctypes.CDLL(str(lib)).ring_test
    floats = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    func.argtypes = [ctypes.c_int, floats, ctypes.c_int, floats,
                     ctypes.c_double, floats, ints]
    func.restype = None
    return func


def self_test(test):
    """Analytic probes for the through-hole, both faces and the ring exterior."""
    for triangle, want in [
        ([[0,0,0],[1,0,0],[0,1,0]], .6),
        ([[4,0,0],[4,1,0],[4,0,1]], .5),
        ([[-10,-10,1],[10,-10,1],[0,10,1]], .5),
        ([[-10,-10,-.5],[10,-10,-.5],[0,10,-.5]], 0.),
        ([[-10,-10,.4],[10,-10,.4],[0,10,.4]], -.1),
        ([[2.,0,0],[2.,1,0],[3.,1,0]], -.5),
    ]:
        poses=np.concatenate((np.zeros((1,3)),np.eye(3)))
        dist,face=np.empty(1),np.empty(1,dtype=np.int32)
        test(1,np.array(triangle,dtype=np.float64),1,poses,2.,dist,face)
        if abs(dist[0]-want)>1e-6:
            raise RuntimeError(f'Annulus self-test failed for {triangle}: {dist[0]} vs {want}')


def rotation(q):
    """Vectorised quaternion to rotation, MuJoCo order w,x,y,z."""
    w, x, y, z = (q / np.linalg.norm(q, axis=-1, keepdims=True)).T
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)),
                    axis=-1).reshape(q.shape[:-1]+(3,3))


def rz(a):
    q = np.zeros((len(a), 4))
    q[:, 0], q[:, 3] = np.cos(a/2), np.sin(a/2)
    return rotation(q)


def bench(meta):
    g.DOCKS.update(PH1=106., FR1=-106., HEX=-66.)
    g.DOCK_RADIUS = 290.
    sc.TRAY = g.TRAY = (-8., 125., 0.)
    sc.dock_origin = lambda key: g.dock_origin(key)+[0., 0., 140.]
    root, _ = sc.build()
    w = root.find('worldbody')
    for el in list(w.findall('geom')):
        if el.get('name', '').startswith('screw_seat'):
            w.remove(el)
    for name in g.DOCKS:
        dock = w.find(f".//body[@name='dock_{name}']")
        ET.SubElement(dock, "geom", type="box", name="riser_"+name, group="1",
                      size=sc.mm([60,80,70]), pos=sc.mm([25,0,-70]),
                      contype="0", conaffinity="0", mass="0")
    for key, diameter in zip(('PH1','HEX'), meta['nominal'][:2]):
        for tag, diam in [('tip', diameter), ('bit', 7.34)]:
            el = w.find(f".//geom[@name='{key}_{tag}']")
            el.set("size", sc.mm([diam/2,1.8 if tag=='tip' else 6.]))
    # Enclose the rounded short heads and added hexagonal grille handle.
    for j in (0,1):
        w.find(f".//geom[@name='head{j}']").set("size", sc.mm([2.85,1.2]))
    cover = w.find(".//body[@name='cover']")
    ET.SubElement(cover, "geom", type="cylinder", name="grille_handle", group="1",
                  pos=sc.mm([0,0,5.85]), size=sc.mm([3.176,3.6]),
                  mass="0",contype="0",conaffinity="0")
    # One outer box contains every board component, including both lips.
    xyz = np.asarray(meta['park'])
    lo = xyz.min(0) - [7.5, 14.5, 0.]
    lo[2] = 0.
    hi = xyz.max(0) + [7.5, 5.5, .35+meta['nominal'][3]]
    ET.SubElement(w, "geom", type="box", name="board_envelope", group="1",
                  pos=sc.mm((hi+lo)/2), size=sc.mm((hi-lo)/2),
                  contype="0",conaffinity="0")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def body_poses(m, data, meta):
    """Pose reconstruction follows scene.Bench and replay.Replay conventions."""
    rows, joints = data['items'], data['joints']
    bodies = data['bodies']
    total = len(joints)
    poses = {}
    for j, name in enumerate(('cover','bridge0','bridge1','cassette','beam','fan_body')):
        pos = rows[:, 17+j*3:20+j*3]*1000
        rot = rotation(rows[:, 35+j*4:39+j*4])
        if j==0:
            rot = rot @ g.rz(-45)
        if j in (1,2):
            rot = rot @ g.rz(-90)
        if j==5:
            pos = pos - rot[:,:,2]*3.9
        poses[name] = pos,rot
    for j in range(4):
        poses[f'bolt{j}'] = (rows[:,1+4*j:4+4*j]*1000+g.BOLTS[j], rz(rows[:,4+4*j]))
    aperture = rows[:,-2:].mean(axis=1)
    for j, name in enumerate(meta['plant']['tool_order'],1):
        pos, rot = bodies[:,j,:3]*1000, rotation(bodies[:,j,3:])
        poses[name] = pos,rot
        phase = -(aperture-10.6)/10 if name=='FR1' else np.where(data['held']==j,joints[:,5],0.)
        poses[name+'_shaft'] = pos,rot @ rz(phase)
        if name=='FR1':
            poses['plus'] = pos+rot[:,:,0]*rows[:,-2,None],rot
            poses['minus'] = pos-rot[:,:,0]*rows[:,-1,None],rot@g.rz(180.)
    # Only the arm bodies require forward kinematics. All free poses above
    # are measured, and the two gripper jaws have independent slide samples.
    d = mj.MjData(m)
    arm = [j for j in range(m.nbody) if m.body(j).name not in poses]
    xyz = np.empty((total,len(arm),3))
    mat = np.empty((total,len(arm),9))
    for k,joint in enumerate(joints):
        d.qpos[:6] = joint[:6]
        mj.mj_kinematics(m,d)
        xyz[k],mat[k] = d.xpos[arm],d.xmat[arm]
    for j, i in enumerate(arm):
        poses[m.body(i).name] = xyz[:,j]*1000,mat[:,j].reshape(-1,3,3)
    return poses


def triangles(m, i):
    kind = m.geom_type[i]
    if kind == mj.mjtGeom.mjGEOM_MESH:
        k = m.geom_dataid[i]
        points = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k]+m.mesh_vertnum[k]]
        faces = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k]+m.mesh_facenum[k]]
        return np.ascontiguousarray(points[faces],dtype=np.float64)*1000
    size = m.geom_size[i]*1000
    if kind == mj.mjtGeom.mjGEOM_BOX:
        a = np.arange(4)*np.pi/2+np.pi/4
        xy = np.stack((np.cos(a),np.sin(a)),axis=1)*np.sqrt(2)*size[:2]
        half = size[2]
    elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
        a = np.arange(96)*2*np.pi/96
        xy = np.stack((np.cos(a),np.sin(a)),axis=1)*size[0]/np.cos(np.pi/96)
        half = size[1]
    else:
        raise ValueError(f'Unsupported geom {i} kind {kind}')
    n = len(xy)
    lower = np.column_stack([xy,np.full(n,-half)])
    upper = np.column_stack([xy,np.full(n,half)])
    result=[]
    for j in range(n):
        k=(j+1)%n
        result.extend([[lower[j],lower[k],upper[j]],[upper[j],lower[k],upper[k]],
                       [[0,0,-half],lower[k],lower[j]],[[0,0,half],upper[j],upper[k]]])
    return np.ascontiguousarray(result,dtype=np.float64)


def screen(key, ring_test):
    raw = S/(key+'.npz')
    meta = json.loads((S/(key+'.json')).read_text())
    with np.load(raw,allow_pickle=False) as archive:
        data = dict(archive)
    ts = data['time']
    if np.any(np.diff(ts)<=0):
        raise ValueError('Non-monotone recording')
    if not all(np.isfinite(arr).all() for arr in data.values()):
        raise ValueError('Non-finite recording')
    m = bench(meta)
    poses = body_poses(m,data,meta)
    fp,fr = poses['fan_body']
    centres = fp[:,None,:]+CENTRES@fr.transpose(0,2,1)
    rows=[]
    geometry_count=0
    counts={}
    lower_bounds={}
    print(key,len(ts),'frames',float(ts[0]),float(ts[-1]),flush=True)
    for i in range(m.ngeom):
        name = m.geom(i).name
        body = m.body(m.geom_bodyid[i]).name
        if m.geom_group[i]>2 or m.geom_type[i]==mj.mjtGeom.mjGEOM_PLANE:
            continue
        if name.startswith(('cross','recess')):
            continue  # Engraved markings, already included in the head envelope.
        geometry_count+=1
        if body in {'plus','minus','FR1','FR1_shaft'}:
            assembly='gripper_FR1'
        elif body in {'drive','gripper','wrist','base','shoulder','upper_arm','lower_arm'}:
            assembly='arm_and_coupler'
        elif body.startswith('dock_') or name.startswith('riser_'):
            assembly='docks_and_risers'
        elif body.startswith(('PH1','HEX')):
            assembly='drivers'
        elif body.startswith('bolt'):
            assembly='fasteners'
        elif body=='world':
            assembly='bench_fixtures'
        else:
            assembly=body
        counts[assembly]=counts.get(assembly,0)+1
        lower_bounds.setdefault(assembly,CAP)
        pos,rot=poses[body]
        gp=pos+rot@(m.geom_pos[i]*1000)
        gr=rot@rotation(m.geom_quat[i])
        offset,half=m.geom_aabb[i].reshape(2,3)*1000
        box=gp+gr@offset
        extent=np.abs(gr)@half
        if m.geom_type[i]==mj.mjtGeom.mjGEOM_CYLINDER:
            extent+=m.geom_size[i,0]*1000*(1/np.cos(np.pi/96)-1)
        delta=np.maximum(0.,np.abs(centres-box[:,None,:])-extent[:,None,:])
        # The sphere encloses a washer expanded by CAP in both directions.
        limit=np.hypot(3.5+CAP,.5+CAP)
        keep=np.sum(delta*delta,axis=2)<=limit**2
        if not keep.any():
            continue
        tris=triangles(m,i)
        for side in range(2):
            ix=np.flatnonzero(keep[:,side])
            if not len(ix):
                continue
            frames=np.empty((len(ix),4,3))
            frames[:,0,:]=np.einsum('ij,ijk->ik',centres[ix,side]-gp[ix],gr[ix])
            frames[:,1:,:]=fr[ix].transpose(0,2,1)@gr[ix]
            dist=np.empty(len(ix))
            faces=np.empty(len(ix),dtype=np.int32)
            ring_test(len(tris),tris,len(ix),frames,CAP,dist,faces)
            j=int(np.argmin(dist))
            if dist[j]>=CAP:
                continue
            hit=dist < -LIMIT
            status='mount' if name=='fan' else 'support' if body==f'bridge{side}' else 'other'
            lower_bounds[assembly]=min(lower_bounds[assembly],round(float(dist[j]),6))
            row=dict(side=side,geom=name or f'{body}_{i}',body=body,role=status,
                     min_margin_mm=round(float(dist[j]),6),time_s=round(float(ts[ix[j]]),5),
                     face=int(faces[j]),tested_frames=len(ix),intrusion_frames=int(hit.sum()),
                     fully_enclosed_frames=int((faces==-2).sum()))
            rows.append(row)
            print(row,flush=True)
    floor=centres[:,:,2] - .5*np.abs(fr[:,2,2,None]) - 3.5*np.linalg.norm(fr[:,2,:2],axis=1)[:,None]
    other=[r for r in rows if r['role']=='other']
    result=dict(run=key,recording_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                frames=len(ts),start_s=float(ts[0]),end_s=float(ts[-1]),
                max_spacing_s=round(float(np.max(np.diff(ts))),6),
                simulation_stop=meta.get('stop'),simulation_ok=bool(meta.get('ok')),
                geometry_count=geometry_count,centres_fan_body_mm=CENTRES.tolist(),
                outer_inner_height_mm=[7,3.2,1],cap_mm=CAP,intrusion_threshold_mm=LIMIT,
                geometry_count_by_assembly=counts,min_margin_by_assembly_mm=lower_bounds,
                margin_definition='Equal axial and radial dilation to first triangle contact. Positive values are conservative lower bounds. Negative values use erosion.',
                other_intrusions=[r for r in other if r['intrusion_frames']],
                other_min_margin_mm=min((r['min_margin_mm'] for r in other),default=CAP),
                floor_clearance_mm=round(float(floor.min()),6),
                between_washers_mm=round(float(np.linalg.norm(CENTRES[0]-CENTRES[1])-7),6),
                details=sorted(rows,key=lambda x:(x['role'],x['min_margin_mm'])))
    dest=S/(key+'-washclear.json')
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(dest,'other min',result['other_min_margin_mm'],'intrusions',result['other_intrusions'],flush=True)


if __name__=='__main__':
    if len(sys.argv)<2:
        raise SystemExit('Supply one or more run names, for example wash1 wash0')
    with tempfile.TemporaryDirectory(prefix='ring_',dir=S) as build:
        test=compile_test(build)
        self_test(test)
        for key in sys.argv[1:]:
            screen(key,test)
