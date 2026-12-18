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
step=[]
for t in (0.,16.5,23.,43.98,65.9,95.,508.08,517.,552.4,574.48,596.56,617.50):
 if t>w['time'][-1]:continue
 p=r.sample(t).poses
 C=mat(case,*p['cassette'])
 F=mat(fan,*p['fan_body'])
 G=mat(mat(cover,[0.,0.,48.8],g.rotation([180.,0.,0.])),*p['cover'])
 if t==0. or t>=508.:
  for j in (2,3):
   b=np.array(g.BOLTS[j])
   screw=mat(md.Manifold.cylinder(40,1.5,1.5,64),b-[0.,0.,43.])
   long={'time_s':t,'screw':j+1,'volumes_mm3':{k:round((screw^other).volume(),5) for k,other in [('nest',A),('cassette',C),('fan',F)]}}
   print(long)
   step.append(long)
 for j in (0,1):
  X=mat(mat(bridge,[59,-5.15,-26],g.rotation([-90,0,0])),*p['bridge'+str(j)])
  b=np.array(g.BOLTS[j])
  screw=mat(md.Manifold.cylinder(6,1.5,1.5,64),b-[0.,0.,8.4])
  small=mat(md.Manifold.cylinder(6,1.19,1.19,64),b-[0.,0.,8.4])
  row={'time_s':t,'post':j+1,'volumes_mm3':{k:round((X^other).volume(),5) for k,other in [('nest',A),('cassette',C),('fan',F),('grille',G),('nominal_M3',screw),('core_2.38',small)]}}
  row['screw_vs_grille_mm3']=round((G^screw).volume(),5)
  ring=md.Manifold.cylinder(1,3.5,3.5,64)-md.Manifold.cylinder(1,1.6,1.6,64)
  pad=mat(mat(ring,[(-1 if j==0 else 1)*41.25,(1 if j==0 else -1)*41.25,28.9]),*p['fan_body'])
  row['washer_vs_post_mm3']=round((X^pad).volume(),5)
  row['washer_vs_screw_mm3']=round((screw^pad).volume(),5)
  print(row,flush=True)
  step.append(row)
(S/(key+'-stl.json')).write_text(json.dumps(step,indent=2))

