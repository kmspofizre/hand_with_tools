from pathlib import Path
import numpy as np, json, os, sys
from hand import geometry as g, scene as sc
import mujoco as mj
sys.path.insert(0,str(Path(__file__).resolve().parent))
import importlib.util as ut;spec=ut.spec_from_file_location('wc',str(Path(__file__).resolve().with_name('washclear.py')));wc=ut.module_from_spec(spec);spec.loader.exec_module(wc)
k=sys.argv[1]
data=dict(np.load(k+'.npz')); meta=json.load(open(k+'.json'))
m=wc.bench(meta);poses=wc.body_poses(m,data,meta);ts=data['time']
centers=np.array([[77.75,149.,14.8],[52.25,-168.,14.8]])
halfwidth=np.array([4.,5.,14.8])
rows=[]
for i in range(m.ngeom):
 n=m.geom(i).name
 body=m.body(m.geom_bodyid[i]).name
 if m.geom_group[i]>2 or m.geom_type[i]==mj.mjtGeom.mjGEOM_PLANE or n.startswith(('cross','recess')):continue
 pos,rot=poses[body]
 gp=pos+rot@(m.geom_pos[i]*1000)
 gr=rot@wc.rotation(m.geom_quat[i])
 offset,half=m.geom_aabb[i].reshape(2,3)*1000
 box=gp+gr@offset
 extent=np.abs(gr)@half
 if m.geom_type[i]==mj.mjtGeom.mjGEOM_CYLINDER:extent+=m.geom_size[i,0]*1000*(1/np.cos(np.pi/96)-1)
 if m.geom_type[i]==mj.mjtGeom.mjGEOM_MESH:
  v=wc.triangles(m,i).reshape(-1,3)@wc.rotation(m.geom_quat[i]).T+m.geom_pos[i]*1000
  a,b=v.min(0),v.max(0)
  box=pos+rot@((a+b)*.5)
  extent=np.abs(rot)@((b-a)*.5)
 delta=np.maximum(0.,np.abs(centers-box[:,None,:])-extent[:,None,:]-halfwidth)
 d=np.linalg.norm(delta,axis=2)
 for j in range(2):
  dist=d[:,j]
  if dist.min()>12:continue
  t=dist.argmin()
  row={'stop':j+1,'name':n or body,'body':body,'min_box_gap_mm':round(float(dist.min()),5),'time_s':round(float(ts[t]),3),'box_touches':int((dist==0).sum())}
  if body=='bridge'+str(j):
   p,r=poses[body]
   mat=r@r[0].T
   tilt=np.degrees(np.arccos(np.clip(mat[:,2,2],-1,1)))
   plate=np.vstack([np.r_[a,b,z] for a in [-4,4]for b in [-5,5] for z in [14.8]])+centers[j]
   normal=mat[:,:,2]
   height=np.einsum('ij,kj->ik',normal,plate)-np.einsum('ij,ij->i',normal,p)[:,None]-9.05
   ix=np.where((ts>140)&(ts<480))[0]
   row.update(park_tilt_deg=[round(float(t),4)for t in [tilt[ix].min(),tilt[ix].max()]],park_mm=np.round(p[ix[len(ix)//2]],3).tolist(),support_max_overlap_plane_mm=round(float(height[ix].max()),5))
  print(row)
  rows.append(row)
Path(k+'-stops.json').write_text(json.dumps(rows,indent=2))
