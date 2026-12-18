from pathlib import Path
import numpy as np, json, os, trimesh
import manifold3d as md
from hand import geometry as g, replay
S=Path(os.environ['S'])
import sys
key=sys.argv[1]
w=np.load(S/(key+'.npz'))
r=object.__new__(replay.Replay);r.key=key;r.data=dict(w)
parts=g.read_print()
def read(file):
 x=trimesh.load(file,force='mesh',process=True)
 mm=md.Manifold(md.Mesh(vert_properties=np.ascontiguousarray(x.vertices,dtype=np.float32),tri_verts=np.ascontiguousarray(x.faces,dtype=np.uint32)))
 print(file.name,mm.status(),mm.volume())
 return mm
base,case,bridge,fan,cover=[read(parts[n].path) for n in (61,62,63)]+[read(g.ASSETS/k) for k in ('sunon.stl','jl92.stl')]
def mat(x,p,r=np.eye(3)):
 return x.transform(np.column_stack([r,p]))
A=mat(base,(*g.A[:2],5))
out=[]
ts=w['time']
rows=w['items']
for j in range(4):
 short=j<2
 length=6. if short else 40.
 ht=2.4 if short else 3.
 xyz=rows[:,1+j*4:4+j*4]*1e3+np.array(g.BOLTS[j])
 dz=xyz[:,2]-ht-length
 mask=(np.linalg.norm(xyz[:,:2]-np.array(g.BOLTS[j][:2]),axis=1)<2.) & (dz<(49.95 if short else 42.05))
 window=ts>330
 for lab,active in [('remove',~window),('install',window)]:
  indices=np.where(mask & active)[0]
  if not len(indices):continue
  # sample the entire passage every 0.4 mm of axial travel and at the lateral extreme
  tip=dz[indices]
  idx={indices[0],indices[-1],indices[np.linalg.norm(xyz[indices,:2]-np.array(g.BOLTS[j][:2]),axis=1).argmax()]}
  for h in np.arange(tip.min(),tip.max()+.201,.4):idx.add(indices[np.argmin(abs(tip-h))])
  tests=[]
  for n in sorted(idx):
   p=r.sample(ts[n]).poses
   shaft=mat(md.Manifold.cylinder(length,1.5,1.5,96),[*xyz[n,:2],dz[n]])
   if short:
    X=mat(mat(bridge,[59,-5.15,-26],g.rotation([-90,0,0])),*p['bridge'+str(j)])
    G=mat(mat(cover,[0.,0.,48.8],g.rotation([180.,0.,0.])),*p['cover'])
    shapes={'support':X,'grille':G}
   else:
    shapes={'nest':A,'case':mat(case,*p['cassette']),'fan':mat(fan,*p['fan_body'])}
   tests.append([float(ts[n]),{k:round((mesh^shaft).volume(),6) for k,mesh in shapes.items()}])
  worst=max(sum(v.values()) for time,v in tests)
  row={'i':j+1,'phase':lab,'sample_count':len(tests),'peak_mm3':worst,'samples':tests}
  print(j+1,lab,len(tests),worst,flush=True)
  out.append(row)
(S/(key+'-shaft.json')).write_text(json.dumps(out,indent=2))

