from pathlib import Path
import numpy as np,mujoco as mj,json,os
from hand import geometry as g
S=Path(os.environ['S'])
import sys
key=sys.argv[1]
w=np.load(S/(key+'.npz'))
q=json.loads((S/(key+'.json')).read_text())
def rot(qq):
 a=np.empty(9);mj.mju_quat2Mat(a,qq);return a.reshape(3,3)
results=[]
for i in [0,1]:
 it=w['items']
 k=1+i
 pos=it[:,17+3*k:20+3*k]*1e3
 qq=it[:,35+4*k:39+4*k]
 rot0=rot(qq[0])
 b=np.asarray(g.BOLTS[i])
 for t in (0.,16.5,23.,43.98,65.9,95.,508.08,517.,552.4,570.,597.,617.5):
  if t>w['time'][-1]:continue
  j=np.argmin(abs(w['time']-t))
  R=rot(qq[j])@rot0.T
  row={'i':i+1,'t':t,'delta_base_mm':np.round(pos[j]-pos[0],4).tolist(),'inclination_deg':round(float(np.degrees(np.arccos(np.clip(R[2,2],-1.,1.)))),4)}
  for z in [46.8,45.6,44.4]:
   center=np.array([*b[:2],z]); pc=R@(center-pos[0])+pos[j]
   row[str(z)]=dict(delta=np.round(pc-center,4).tolist(),axis_error_mm=round(float(np.linalg.norm(pc[:2]-b[:2])),4))
  results.append(row)
  if t in (508.08,552.4,617.5):print(row)

(S/(key+'-alignment.json')).write_text(json.dumps(results,indent=2))

t=w['time']
def motion(k,ind):
 mat=it[ind,35+4*k:39+4*k]
 rot0=rot(it[0,35+4*k:39+4*k])
 R=np.array([rot(a)@rot0.T for a in mat])
 ctr=it[ind,17+3*k:20+3*k]*1e3
 ctr0=it[0,17+3*k:20+3*k]*1e3
 return lambda b: ctr+R@(b-ctr0)
report=[]
for lab,ind in (('start',t<=101.99),('after',t>=517.02)):
 if ind.sum()==0:continue
 G=motion(0,ind)
 for i in [0,1]:
  P=motion(i+1,ind)
  xyz=np.array(g.BOLTS[i])
  xy=xyz[:2]
  eye=G(np.r_[xy,48.8])
  ctr=np.stack([P(np.r_[xy,z]) for z in [46.8,45.6,44.4]],axis=1)
  ne=np.linalg.norm(ctr[:,:,:2]-xy,axis=-1).max(axis=1)
  ee=np.linalg.norm(eye[:,:2]-xy,axis=-1)
  r={'phase':lab,'screw':i+1,'n':int(ind.sum()),'peak_nut_mm':ne.max().item(),'peak_eye_mm':ee.max().item(),'t_peak_s':t[ind][np.argmax(ne)].item()}
  if lab=='after':
   u=(it[ind,1+4*i:4+4*i])*1e3
   z=(u[:,2]<3.72)&(np.linalg.norm(u[:,:2],axis=1)<.9)
   if z.any():
    j=np.where(z)[0][0]
    r['near_entry_t_s']=t[ind][j].item()
    r['entry_mismatch_mm']=np.linalg.norm(ctr[j,0,:2]-xy-u[j,:2]).item()
  report.append(r)
for lab,ind in (('start',t<=255.457),('after',t>=327.32)):
 if not ind.sum():continue
 F=motion(5,ind)
 for i in (2,3):
  xy=np.array(g.BOLTS[i][:2])
  e=np.stack([F(np.r_[xy,z]) for z in [17.,42.]],axis=1)
  m=np.linalg.norm(e[:,:,:2]-xy,axis=-1).max(axis=1)
  report.append({'phase':lab,'screw':i+1,'n':int(ind.sum()),'peak_fan_hole_mm':m.max().item(),'t_peak_s':t[ind][np.argmax(m)].item()})
(S/(key+'-envelope.json')).write_text(json.dumps(report,indent=2))
for r in report:print(r)

