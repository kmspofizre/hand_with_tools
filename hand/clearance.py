"""Sample the bench against other stations and inspect selected non-convex parts.

Only the replay modes carry measured poses. 'plan' checks intended clearances
beyond the first failed operation. This is a separate geometry screen, not an
extra set of contacts in the dynamics. Optional --solid needs manifold3d.
"""
import argparse
import json
from itertools import combinations
from functools import lru_cache

import mujoco as mj
import numpy as np

from .scene import Bench
from .program import Program
from .replay import Replay, OUT
from .plant import KEYS


def _pairs(m):
    def group(i):
        b=m.body(m.geom_bodyid[i]).name
        if b in ('drive','gripper'): return 'master'
        if b in ('plus','minus'): return 'FR1'
        if b=='world': return m.geom(i).name
        return b.removesuffix('_shaft')

    groups={int(i):group(i) for i in np.flatnonzero((m.geom_group<3)&(m.geom_type!=0))}
    arms={'shoulder','upper_arm','lower_arm','wrist','master'}
    fixtures={'pedestal','base','datum','nest','return','tray'}
    docks={'dock_'+k for k in KEYS}
    def watch(a,b):
        if a in arms and b in fixtures|docks|set(KEYS):
            if a=='shoulder' and b in {'base','datum'}:return False
            if a=='master' and b in docks|set(KEYS):return False
            return True
        return a in KEYS and (b in {'pedestal','base','datum'} or
                (b in set(KEYS)|docks and b not in (a,'dock_'+a)))
    return np.array([(i,j) for i,j in combinations(groups,2)
                     if watch(groups[i],groups[j]) or watch(groups[j],groups[i])]).T


def screen(bench,trial,step):
    m,d=bench.m,bench.d
    i,j=_pairs(m)
    offset=m.geom_aabb[:,:3]
    size=m.geom_aabb[:,3:]
    nearest=.010
    where=None
    samples=np.r_[np.arange(0.,trial.duration,step),trial.duration]
    for t in samples:
        bench.apply(trial.sample(t))
        r=d.geom_xmat.reshape(-1,3,3)
        x=d.geom_xpos + np.einsum('ijk,ik->ij',r,offset)
        ext=np.einsum('ijk,ik->ij',abs(r),size)
        k=np.all(abs(x[i]-x[j])<ext[i]+ext[j]+max(nearest,0.),axis=1)
        for u,v in zip(i[k],j[k]):
            dist=mj.mj_geomDistance(m,d,u,v,.01,None)
            if dist<nearest:
                nearest=dist
                where=[round(float(t),4)]+[m.geom(a).name or m.body(m.geom_bodyid[a]).name for a in (u,v)]
    return dict(samples=len(samples),pairs=len(i),min_mm_capped_at_10=round(1000*nearest,4),closest=where)


def check_sockets(bench):
    """Boolean intersections at sampled times where convex hulls overlap.

    The mast cutout, centre of the cassette and centre of the tray are empty.
    Don't count a hull spanning those holes as a mechanical collision.
    """
    import manifold3d as mf
    m,d=bench.m,bench.d
    @lru_cache(None)
    def mesh(name):
        idx=m.geom_dataid[m.geom(name).id]
        if idx<0:raise ValueError(name)
        v=m.mesh_vert[m.mesh_vertadr[idx]:m.mesh_vertadr[idx]+m.mesh_vertnum[idx]]*1000
        f=m.mesh_face[m.mesh_faceadr[idx]:m.mesh_faceadr[idx]+m.mesh_facenum[idx]]
        result=mf.Manifold(mf.Mesh(v.astype(np.float32),f.astype(np.uint32)))
        if result.is_empty():raise ValueError(f"{name}: {result.status()}")
        return result

    def shape(name):
        g=d.geom(name)
        return mesh(name).transform(np.c_[g.xmat.reshape(3,3),g.xpos*1000])

    master=['master_5','master_6','master_9']
    fingers=['plus_finger','minus_finger']
    rows=[]
    for trial,lo,hi,probes,target in [
        ('stock',8.,16.2,master,'dock_PH1_0'),
        ('fork',108.6,117.6,master,'dock_FR1_0'),
        ('fork',127.,128.3,fingers,'caddy'),
        ('fork',131.4,132.3,fingers,'tray'),
        ('plan',176.5,185.6,master,'dock_HEX_0')]:
        run=Program(central=True) if trial=='plan' else Replay(trial)
        if hi>run.duration:raise ValueError('Checkpoints have changed. Recheck sample intervals.')
        volume=0.
        samples=np.linspace(lo,hi,round((hi-lo)/.1)+1)
        for t in samples:
            bench.apply(run.sample(t))
            solid=shape(target)
            for name in probes:
                overlap=shape(name)^solid
                if overlap.status()!=mf.Error.NoError:raise ValueError(overlap.status())
                volume=max(volume,overlap.volume())
        rows.append(dict(mode=trial,t0=lo,t1=hi,samples=len(samples),probes=probes,
                         target=target,max_overlap_mm3=round(volume,6)))
    return rows


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--solid',action='store_true')
    arg.add_argument('--step',type=float,default=.05)
    args=arg.parse_args()
    if args.step<=0:arg.error('step must be positive')
    bench=Bench()
    report={'step_s':args.step,'screen':{}}
    for mode in ('stock','fork','lift','plan'):
        trial=Program(central=True) if mode=='plan' else Replay(mode)
        report['screen'][mode]=screen(bench,trial,args.step)
    if args.solid:report['openings']=check_sockets(bench)
    print(json.dumps(report,indent=2))
    (OUT/'clearance.json').write_text(json.dumps(report,indent=2)+'\n')

