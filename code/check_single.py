"""Read-only check of the single-dock E installation recordings, from a results folder.

python /path/to/code/check_single.py {ph1,combo} [--geometry]
The geometry option uses the E STLs, manifold3d and the C++17 annulus probe.
Only the deliberate handover can move an inactive tool between dock and storage.
"""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from audit import BOLTS, PARK, HOME, REST, TOOLS, angle, norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
DOCK = np.array([-51.416162, 149.954518, 240.])
PH1 = [['pick', 'PH1'], ['install', 1], ['install', 0], ['drop', 'PH1']]
FR1 = [['pick', 'FR1'], ['install', 4], ['drop', 'FR1']]


def rotation(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)),
                    axis=-1).reshape(q.shape[:-1]+(3,3))


def check_run(key, geo, check, out):
    combo = key=='combo'
    expected = (FR1 if combo else []) + PH1
    d = json.loads(Path(key+'.json').read_text())
    json.dumps(d,allow_nan=False)
    ops, p, c = d['ops'], d['plant'], d['coupled']
    out.update(stop=d['stop'], completed=d['completed'], duration_s=d['elapsed_s'],
               max_torque_Nm=p['max_torque_Nm'], saturated_s=p['saturation_s'],
               rate_N_mm=c['rate_N_mm'], mu=c['mu'])
    check('completed', d['ok'] is True and d['completed']==expected and d['stop'] is None
          and p['errors']==[])
    check('operations', [o[:2] for o in ops]==expected and
          all(0<=a<b<=d['elapsed_s'] for _,_,a,b in ops) and
          all(x[3]<=y[2] for x,y in zip(ops,ops[1:])))
    check('joint limits and unaided motion', p['assist_Nm']==0 and p['rated_only'] is True
          and p['seconds_over_nominal']==[0.]*6 and p['min_margin_deg']>0
          and len(p['max_torque_Nm'])==len(p['max_rpm'])==6
          and max(p['max_torque_Nm'][:5])<=.98067 and p['max_torque_Nm'][5]<=.25001
          and max(p['max_rpm'])<45.01)
    check('coupled lock', d['lock'] and c['feedback'] is True and
          (c['rate_N_mm'],c['mu']) in ((5.,.12),(6.,.15)) and abs(c['preload_mm']-1.95)<1e-9
          and (c['substeps'],c['mode'],c['reg'],c['pull_g'])==(5,'pd',.025,1.)
          and (p['dt'],p['contact_dt'])==(.001,.0002))
    check('board and bit dimensions', p['tool_order']==TOOLS and np.allclose(d['park'],PARK)
          and np.allclose(d['nominal'], [4.5,2.5/np.cos(np.pi/6),4.9,.76],rtol=0,atol=1e-9)
          and d['rings_mm']==[7,3.2,1.] and
          abs(d['extra_mass_kg']-2*7850*np.pi*(.0035**2-.0016**2)*.001)<1e-12)
    if [o[:2] for o in ops]!=expected or d['completed']!=expected:
        return
    with np.load(key+'.npz',allow_pickle=False) as trace:
        r = dict(trace)
    t, b, u, h, joints, effort = (r[k] for k in ('time','bodies','items','held','joints','effort'))
    n = len(t)
    dt = np.diff(t)
    out['samples'] = n
    check('finite arrays', all(np.isfinite(arr).all() for arr in r.values()) and
          b.shape==(n,4,7) and u.shape==(n,61) and joints.shape==effort.shape==(n,6) and h.shape==(n,))
    check('complete timeline', t[0]==0 and 0<dt.min()<=dt.max()<=.021 and
          abs(t[-1]-d['elapsed_s'])<.02 and abs(t[-1]-p['duration_s'])<.021
          and t[-1]>=ops[-1][-1] and np.allclose(t,u[:,0],rtol=0,atol=1e-7))
    pos, q = b[:,:,:3]*1e3,b[:,:,3:]
    parts = u[:,17:35].reshape(n,6,3)*1e3
    quats = u[:,35:59].reshape(n,6,4)
    check('normalized poses', max(abs(norm(q)-1).max(), abs(norm(quats)-1).max())<1e-5)
    check('servo samples', np.all(abs(effort).max(axis=0)<=np.array(p['max_torque_Nm'])+.00001)
          and np.max(abs(np.diff(joints,axis=0))/dt[:,None])*30/np.pi<45.01)
    changes = np.flatnonzero(np.diff(h)!=0)+1
    exchanges = [o for o in ops if o[0] in ('pick','drop')]
    local = d['all_checks']
    check('lock count', len(changes)==len(exchanges)==len(p['exchanges'])==len(c['events'])==
          len(local['exchanges']) and local['ok'] is True and local['plant']==p and h[0]==h[-1]==0)
    handover = d.get('handover_s')
    out['handover_s'] = handover
    frames = np.ones(n,dtype=bool)
    active = {1:frames, 2:~frames, 3:~frames}
    if combo:
        split = np.searchsorted(t,handover,side='right')
        check('handover after release', ops[2][3]<=handover<=ops[3][2]
              and h[split-1]==h[split]==0 and norm(pos[split-1,0]-DOCK)>18)
        active[1],active[2] = t>handover,t<=handover
    check('wrist continuity', np.max(norm(np.diff(pos[:,0],axis=0))/dt)<1000)
    dock_R = np.array([[0.,-np.sin(np.radians(106)),-np.cos(np.radians(106))],
                       [0., np.cos(np.radians(106)),-np.sin(np.radians(106))],[1.,0.,0.]])
    for idx, mask in active.items():
        name = TOOLS[idx-1]
        free = mask & (h!=idx)
        if free.any():
            check(name+' single dock pose', norm(pos[free,idx]-DOCK).max()<.5 and
                  np.max(abs(rotation(q[free,idx])-dock_R))<.009)
        check(name+' absent outside its stage', np.all(pos[~mask,idx,0]>1500) and np.all(h[~mask]!=idx))
        same = mask[1:]==mask[:-1]
        check(name+' continuity', np.all(norm(np.diff(pos[:,idx],axis=0))[same]/dt[same]<1000))
    for j,(op,event,lock,record,k) in enumerate(zip(exchanges,p['exchanges'],local['exchanges'],c['events'],changes)):
        action,name,a,e = op
        idx = TOOLS.index(name)+1
        check(f'lock {j} events', event[:2]==[action,name] and a<=event[2]<=e and
              abs(t[k]-event[2])<=dt.max()+.0011 and all((z['action'],z['tool'])==(action,name)
              for z in (record,lock)) and record['crossed'] is True and record['dt']==p['contact_dt']
              and a<=record['begin']<record['end']<=e and lock['ok'] is True and lock['failures']==[])
        first,last = np.flatnonzero((t>=a)&(t<e))[[0,-1]]
        parked,lifted = (first,last) if action=='pick' else (last,first)
        check(f'lock {j} withdrawal', h[parked]==0 and h[lifted]==idx
              and norm(pos[parked,idx]-pos[parked,0])>18 and pos[lifted,idx,2]-DOCK[2]>30)
        if action=='pick':
            start=last
        else:
            span=slice(start,first+1)
            check(f'{name} carried by wrist', np.all(h[span]==idx) and
                  norm(pos[span,idx]-pos[span,0]).max()<.5 and angle(q[span,idx],q[span,0]).max()<.5)
    check('scenario identity', d['demo']==key and d['manual_swap'] is combo and
          (combo or handover is None))
    check('workpiece continuity', np.max(norm(np.diff(parts,axis=0))/dt[:,None])<500)
    check('supports and fan stay installed', norm(parts[:,1:]-HOME[1:]).max()<.6)
    names = ('jl92','post_left','post_right','cassette','bar','fan')
    check('reported final positions', [d['positions_m'][k] for k in names]==np.round(parts[-1]/1000,7).tolist())
    out['final_part_errors_mm'] = norm(parts[-1]-HOME).round(5).tolist()
    installed = frames
    if combo:
        _, _, a, e = ops[1]
        lifting = (t>=a)&(t<e)
        installed = t>=e
        carried = lifting & (parts[:,0,2]>HOME[0,2]+20.)
        tip = pos[:,2]-186.1*rotation(q[:,2])[:,:,2]
        check('grille begins on tray', norm(parts[t<a,0]-REST[0]).max()<.6)
        check('FR1 lifts grille', np.all(h[lifting]==2) and carried.sum()>10 and
              np.ptp(parts[carried,0,0])>100)
        check('jaw contact during transfer', carried.any() and
              norm((tip-parts[:,0])[carried,:2]).max()<2. and
              np.all((u[carried,-2:]>1.4)&(u[carried,-2:]<6.)))
        check('empty FR1 after release', np.all(u[installed & active[2],-2:]>7.))
        out['grille_peak_mm'] = parts[:,0,2].max()
    check('grille seated over supports', norm(parts[installed,0]-HOME[0]).max()<.6)
    out['grille_error_mm'] = norm(parts[-1,0]-HOME[0])
    check('gripper travel', np.all((u[:,-2:]>=1.4)&(u[:,-2:]<=21.05)))
    out['jaw_travel_mm'] = [u[:,-2:].min(),u[:,-2:].max()]
    # The +45 and +90 degree initial rotations are conventions of the E scene.
    # Measure against CAD datums, not the first recorded poses.
    from hand.geometry import rz
    R = rotation(quats)
    R[:,0] = R[:,0]@rz(-45.)
    R[:,1] = R[:,1]@rz(-90.)
    R[:,2] = R[:,2]@rz(90.)
    out['fasteners'] = []
    check('reported screw count', len(d['results'])==2 and len(d['screws'])==4)
    tip = pos[:,1]-186.1*rotation(q[:,1])[:,:,2]
    for i in range(4):
        rel = u[:,1+4*i:4+4*i]*1e3
        screw = BOLTS[i]+rel
        turns = u[:,4+4*i]/(2*np.pi)
        s = d['screws'][i]
        j = i+1
        check(f'screw {j} installed at end', s['index']==i and s['threaded'] is True
              and s['slip'] is False and abs(s['turns'])<.02 and abs(turns[-1])<.02
              and norm(rel[-1])<.08 and abs(norm(rel[-1])-s['installed_error_mm'])<.001)
        if i>=2:
            check(f'HEX {j} untouched', norm(rel).max()<.08 and abs(turns).max()<.02)
            continue
        _, _, a, e = ops[-i-2]
        act = (t>=a)&(t<e)
        perr = norm(screw-PARK[i])
        contact = act & (turns>.1) & (turns<6.)
        transit = act & (norm(rel[:,:2])>2.) & (perr>2.)
        action, item, when, result = d['results'][1-i]
        check(f'PH1 {j} reported', (action,item,result['index'])==('install',i,i)
              and abs(when-e-p['dt'])<1e-8 and result['threaded'] is True and result['slip'] is False
              and s['contact'] is True and s['visited_park'] is True and s['keeper_reaction_N']>0
              and all(d['contacts'].get(f'board_lip{i}{sign} bolt{i}cap',0)>0 for sign in (-1,1)))
        check(f'PH1 {j} starts on shelf', perr[t<a].max()<.3 and abs(turns[t<a]-7).max()<.02)
        check(f'PH1 {j} continuity', (norm(np.diff(screw,axis=0))/dt).max()<500
              and (abs(np.diff(turns))/dt).max()<1.)
        check(f'PH1 {j} insertion', np.all(h[act]==1) and abs(np.ptp(joints[act,5])/2/np.pi-7)<.02
              and norm(rel[t>=e]).max()<.08 and abs(turns[t>=e]).max()<.02 and
              contact.sum()>200 and transit.sum()>30 and
              np.any(transit & (screw[:,2]>PARK[i,2]+25)&(screw[:,1]>PARK[i,1]+7.5)))
        if not (contact.any() and transit.any()):
            continue
        pitch = abs((turns*.5-rel[:,2])[contact]).max()
        offset = (tip-screw)[transit|contact]
        check(f'PH1 {j} follows thread and bit', pitch<.05 and norm(rel[contact,:2]).max()<.32
              and norm(offset[:,:2]).max()<.32 and abs(offset[:,2]).max()<.3)
        xy = BOLTS[i,:2]
        eye = parts[:,0]+R[:,0]@(np.r_[xy,48.8]-HOME[0])
        bores = np.stack([parts[:,j]+R[:,j]@(np.r_[xy,z]-HOME[j]) for z in (46.8,45.6,44.4)],axis=1)
        near = (rel[:,2]<3.72)&(norm(rel[:,:2])<.9)
        entry = np.flatnonzero(near)[0]
        mismatch = norm(bores[entry,0,:2]-screw[entry,:2])
        bore = norm(bores[:,:,:2]-xy).max()
        eye_error = norm(eye[installed,:2]-xy).max()
        check(f'PH1 {j} axis', installed[entry] and mismatch<=.32 and bore<=.32 and eye_error<=.75)
        out['fasteners'].append(dict(screw=j, peak_slot_mm=perr[t<a].max(),
            final_error_mm=norm(rel[-1]), turns=turns[0]-turns[-1], thread_pitch_error_mm=pitch,
            peak_bit_error_mm=norm(offset[:,:2]).max(), peak_nut_error_mm=bore,
            peak_eye_error_mm=eye_error, entry_mismatch_mm=mismatch))
    if geo:
        geometry(d,r,check,out)


def geometry(d, r, check, out):
    """Use every recorded pose for the two annuli; sample each M3 passage by height."""
    from xml.etree import ElementTree as ET
    import manifold3d as md
    import mujoco as mj
    import trimesh
    from hand import geometry as g, scene
    import washclear as wc

    tree, _ = scene.build(final=True, single=True)
    m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding='unicode'))
    poses = wc.body_poses(m,r,d)
    t = r['time']
    fp, fr = poses['fan_body']
    centres = fp[:,None,:]+wc.CENTRES@fr.transpose(0,2,1)
    margins = []
    with tempfile.TemporaryDirectory(prefix='single-annulus-') as folder:
        probe = wc.compile_test(folder)
        wc.self_test(probe)
        for i in range(m.ngeom):
            name = m.geom(i).name
            body = m.body(m.geom_bodyid[i]).name
            if (m.geom_group[i]>2 or m.geom_type[i]==mj.mjtGeom.mjGEOM_PLANE
                    or name.startswith(('washer_', 'cross', 'recess'))):
                continue
            pos, rot = poses[body]
            gp = pos + rot@(m.geom_pos[i]*1000)
            gr = rot@rotation(m.geom_quat[i])
            offset, half = m.geom_aabb[i].reshape(2,3)*1000
            delta = np.maximum(0.,abs(centres-(gp+gr@offset)[:,None,:])-(np.abs(gr)@half)[:,None,:])
            # 15 mm encloses a washer with the 8 mm dilation cap, even with
            # the circumscribed cylinder tessellation of the replay fixtures.
            near = norm(delta)<=15.
            if not near.any():
                continue
            tri = wc.triangles(m,i)
            for side in range(2):
                k = np.flatnonzero(near[:,side])
                if not len(k):
                    continue
                frames = np.empty((len(k),4,3))
                frames[:,0] = np.einsum('ij,ijk->ik',centres[k,side]-gp[k],gr[k])
                frames[:,1:] = fr[k].transpose(0,2,1)@gr[k]
                dist, faces = np.empty(len(k)),np.empty(len(k),dtype=np.int32)
                probe(len(tri),tri,len(k),frames,wc.CAP,dist,faces)
                if not np.isfinite(dist).all():
                    raise ValueError('invalid ring margin')
                if dist.min()<wc.CAP:
                    role = 'mount' if name=='fan' else 'support' if body==f'bridge{side}' else 'other'
                    margins.append((side,name,role,round(float(dist.min()),6)))
    out['washer_frames'] = len(t)
    out['washer_margins_mm'] = margins
    other = [v for i,name,role,v in margins if role=='other']
    check('washer non-contact clearance', bool(other) and min(other)>=0.)
    out['other_min_margin_mm'] = min(other, default=None)
    parts = g.read_print()
    def mesh(path):
        x = trimesh.load(path,force='mesh',process=True)
        solid = md.Manifold(md.Mesh(vert_properties=np.ascontiguousarray(x.vertices,dtype=np.float32),
                                    tri_verts=np.ascontiguousarray(x.faces,dtype=np.uint32)))
        if solid.is_empty() or solid.status()!=md.Error.NoError:
            raise ValueError(f'bad solid {path}')
        return solid
    def at(solid,p,rot):
        return solid.transform(np.column_stack([rot,p]))
    def pose(solid,body,k):
        pos,rot = poses[body]
        return at(solid,pos[k],rot[k])
    cover = at(mesh(g.ASSETS/'jl92.stl'),[0,0,48.8],g.rotation([180,0,0]))
    post = at(mesh(parts[63].path),[59,-5.15,-26],g.rotation([-90,0,0]))
    rod = md.Manifold.cylinder(6,1.5,1.5,96)
    out['shaft_samples'] = []
    for i in (0,1):
        check(f'washer {i+1} geometry evidence', all(any(j==i and label==s for j,label,_,_ in margins)
              for s in ('fan',f'bridge{i}_body',f'screw{i}','grille')))
        xyz = poses[f'bolt{i}'][0]
        z = xyz[:,2]-8.4
        lateral = norm(xyz[:,:2]-BOLTS[i,:2])
        ix = np.flatnonzero((lateral<2.) & (z<49.95))
        samples = {ix[0],ix[-1],ix[lateral[ix].argmax()]}
        for h in np.arange(z[ix].min(),z[ix].max()+.201,.4):
            samples.add(ix[np.argmin(abs(z[ix]-h))])
        peak = 0.
        for k in sorted(samples):
            shaft = rod.translate([*xyz[k,:2],z[k]])
            other = [pose(cover,'cover',k),pose(post,'bridge'+str(i),k)]
            peak = max(peak,sum(abs((x^shaft).volume()) for x in other))
        out['shaft_samples'].append(dict(screw=i+1,count=len(samples),peak_mm3=peak))
        check(f'M3 {i+1} shaft vs actual support and grille',len(samples)>=10 and peak<=1.e-5)


def main():
    key = sys.argv[1] if len(sys.argv)>1 else ''
    geo = '--geometry' in sys.argv
    tests, out = {}, {}
    def check(name,value):
        tests[name] = bool(value)
    try:
        if key not in ('ph1','combo') or sys.argv[2:] not in ([],['--geometry']):
            raise ValueError('expected ph1 or combo, optionally --geometry')
        check_run(key,geo,check,out)
        json.dumps(out,default=lambda v:v.item(),allow_nan=False)
    except Exception as err:
        check(f'invalid evidence: {type(err).__name__}: {err}',False)
        try:
            json.dumps(out,default=lambda v:v.item(),allow_nan=False)
        except (ValueError,TypeError):
            out = {}
    failed = [name for name,ok in tests.items() if not ok]
    print(json.dumps(dict(key=key, passed=not failed, checked=len(tests), failed=failed,
                          geometry_requested=geo, measures=out),indent=2,allow_nan=False,default=lambda v:v.item()))
    return bool(failed)


if __name__=='__main__':
    sys.exit(main())
