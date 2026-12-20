"""One isolated E-board simulation process. Use repeat.py to select a profile."""
import sys
import os
import numpy as np
from pathlib import Path
from hand import geometry as g,program as p,plant as pl,verify,scene as sc,world
import mujoco as mj
S=Path(os.environ['S'])
DEMO=sys.argv[8] if sys.argv[8] in ('ph1','combo') else None
R,H,ph1,a,hex,xtr,ytr=map(float,sys.argv[1:8])
g.DOCKS.update(PH1=ph1,FR1=a,HEX=hex)
origin=g.dock_origin
g.DOCK_RADIUS=R
g.dock_origin=lambda k:origin(k)+np.array([0.,0.,H])
sc.dock_origin=g.dock_origin
sc.TRAY=p.TRAY=g.TRAY=(xtr,ytr,0.)
def adjusted(q0,ang,fw=65.):
 # Hold tool pitch about a point in front of the last joint.
 a=np.deg2rad(ang)
 x,y,z=q0
 v=np.array([x,y])-np.array([0,g.PAN_Y])
 L=np.sqrt(v.dot(v)-.1778**2)
 da=np.arctan2(-.1778,L)-np.arctan2(v[1],v[0])
 dr=(fw+61.1)*(1-np.cos(a))
 q=g.ik(x+np.cos(da)*dr,y-np.sin(da)*dr,z-(fw+61.1)*np.sin(a),horizontal=True)
 q[3]-=a
 return q
# Transition above mounts to avoid hard acceleration under load.
oldhor=p.horizontal
def raised(tool,dx,dz,roll=0):
 a=np.clip((dz-35)*.52,0,24.)
 if a==0:return oldhor(tool,dx,dz,roll)
 q=adjusted(g.dock_wrist(tool,dx,dz),a)
 q[4]+=np.deg2rad(roll)
 return q
p.horizontal=raised


from hand import coupled
import xml.etree.ElementTree as ET
import math
SL=3.5
Y=-178.
Z=55.
SX=(96.,111.,126.,141.)
GH=(2.4,2.4,3.,3.)
GAP=.35
TH=.76
PH=float(os.getenv('PH','4.5'))
TOP=float(os.getenv('TOP','4.9'))
HEX=2.5/math.cos(math.pi/6)
g.PARK=p.PARK=sc.PARK=tuple((x,Y,Z+h) for x,h in zip(SX,GH))
def solid(w,name,lo,hi,kind="wood"):
 lo=np.array(lo);hi=np.array(hi)
 ET.SubElement(w,'geom',name=name,group='1',type='box',pos=sc.mm((lo+hi)*.5),size=sc.mm((hi-lo)*.5),
  rgba={'wood':'.62 .42 .26 1','roof':'.12 .48 .63 1','gap':'.34 .30 .26 1'}[kind],contype="8",conaffinity="5",condim="3",friction=".28 .001 .0001",solref=".0025 1",solimp=".995 .999 .00005")
def board(root):
 w=root.find('worldbody')
 x0=SX[0]-7.5; x1=SX[-1]+7.5
 solid(w,'board_leg',(x0,Y-14.5,0),(x1,Y-4.5,45))
 solid(w,'board_back',(x0,Y-14.5,45),(x1,Y-1.5,Z))
 for i,x in enumerate(SX):
  z=Z+GH[i]+GAP
  w2=(TOP if i<2 else 4.2)/2
  for s in (-1,1):
   def add(n,xl,xr,ya,yb,za,zb,color):
    l,r=sorted((x+s*xl,x+s*xr))
    solid(w,'board_'+n+str(i)+str(s),(l,Y+ya,za),(r,Y+yb,zb),color)
   add('slot',SL/2,7.5,-1.5,5.5,45,Z,'wood')
   add('shim',3.65,7.45,-4,2,Z,z,'gap')
   add('lip',w2,7.45,-4,2,z,z+TH,'roof')
def blocks(root):
 w=root.find('worldbody')
 board(root)
 for key in g.DOCKS:
  if DEMO and key!='PH1':continue
  pos=g.dock_origin(key)+g.rz(g.DOCKS[key])@[25,0,-H/2]
  ET.SubElement(w,'geom',name='riser_'+key,group='1',type='box',pos=sc.mm(pos),size=sc.mm([60.,80.,H/2]),quat=sc.numbers(sc.quat(g.rz(g.DOCKS[key]))),contype="8",conaffinity="5")
 # Screw heads rest against the wood, and the two lips restrain them on withdrawal.
 for i in range(4):
  b=root.find(f".//body[@name='m3_{i}']")
  h=GH[i];l=6 if i<2 else 40
  for part,r,z,t in [('shaft',1.50,-h-l/2,l),('cap',3.0 if i<2 else 2.75,-h/2,h)]:
   if part=="cap" and i<2:
    # Rounded pan head. Radius 6. Smallest head OD permitted by DIN 7985, for less retention.
    rv=2.85
    az=np.arange(48)*np.pi/24.
    mesh='head_ph'+str(i)
    pts=[[rr*np.cos(a),rr*np.sin(a),zz] for rr,zz in [(rv,-h)]+[(rr,math.sqrt(36.-rr**2)-6.) for rr in (rv,2.7,2.5,2.3,1.9,1.3,.5)] for a in az]
    pts.append([0.,0.,0.])
    ET.SubElement(root.find('asset'),'mesh',name=mesh,vertex=sc.mm(np.ravel(pts)))
    ET.SubElement(b,'geom',name='bolt'+str(i)+part,type='mesh',mesh=mesh,contype="4",conaffinity="8",friction=".28 .001 .0001",solref=".0025 1",solimp=".995 .999 .00005")
    continue
   ET.SubElement(b,'geom',name='bolt'+str(i)+part,type='cylinder',size=sc.mm([r,t/2]),pos=sc.mm([0,0,z]),contype="4",conaffinity="8",friction=".28 .001 .0001",solref=".0025 1",solimp=".995 .999 .00005")
 for key,diameter in (('PH1',PH),('HEX',HEX)):
  b=w.find(f"./body[@name='{key}']")
  for suffix,dk,a,b1 in [('neck',diameter,0,3.6),('base',7.34,3.6,15.6)]:
   ET.SubElement(b,'geom',name=key+suffix,type='cylinder',size=sc.mm([dk/2,(b1-a)/2]),pos=sc.mm([0,0,-g.TCP+(a+b1)/2]),contype="4",conaffinity="8",friction=".22 .001 .0001",solref=".0025 1",solimp=".995 .999 .00005")
def gripmods(peak):
 class GripRig(world.Station):
  def add(self,root):
   super().add(root)
   n=root.find(".//body[@name='jl92']")
   v=n.find("inertial")
   v.set("mass",".0287")
   v.set("pos","0 0 .00051")
   # Nominal flats of 3 nuts above the crossing, 7.2mm high.
   xx=np.array([[.00275*np.cos(i*np.pi/3+np.pi/6)/np.cos(np.pi/6),.00275*np.sin(i*np.pi/3+np.pi/6)/np.cos(np.pi/6),z] for i in range(6) for z in (.00225,.00945)])
   ET.SubElement(root.find('asset'),'mesh',name="boss",vertex=sc.numbers(xx.ravel()))
   ET.SubElement(n,'geom',type="mesh",mesh="boss",friction=".35 .001 .0001",solref='.0042 1',solimp='.985 .999 .0001')
  def preload(self,d,req,seg):
   if self.closing==4 and self.engaged:
    if self.plan.sample(self.current_t).fingers<=4.2:
     req[5]=peak-.04*d.qvel[5]
   else:super().preload(d,req,seg)
 return GripRig
def trim(dx,dy,ax=0.,ay=0.):
 def path():
  for dt,point,angle,opening,turn,moved in base_path():
   x,y,z=point
   delta=np.zeros(3)
   if p.CASE in moved:
    if np.isclose(y,-95.) and np.any(np.abs(np.array(moved[p.CASE])-g.A)>.05):delta=np.array([dx,dy,0.])
    elif np.isclose(y,70.) and z>=95:delta=np.array([ax,ay,0.])
   yield dt,tuple(np.array(point)+delta),angle,opening,turn,moved
 p.transfer=path
base_path=p.transfer
trim(.42,2.05,0.0,0.)

ADD_MASS=True
Rig=gripmods(.03)
class RunAll(Rig):
 def add(self,root):
  super().add(root)
  fr=root.find(".//body[@name='FR1']")
  fr.find('inertial').set('mass','.079335')
  assert len(fr.findall('body'))==2
  for child in fr.findall('body'):child.find('inertial').set('mass','.022812')
  for nm,com,I in [('cassette',(-.02817,-3.33730,11.66012),(1012.741,2156.283,2671.023,-1.42381,.51027,33.94265)),('bar',(.01888,.09918,7.67520),(49.4534,1472.9063,1451.6705,-.00473,.04306,.04382))]:
   part=root.find(f".//body[@name='{nm}']/inertial")
   part.set('pos',sc.mm(com))
   part.set('fullinertia',sc.numbers(np.array(I)*float(part.get('mass'))*1e-6))
   print(nm,part.attrib,flush=True)
  wr=root.find(".//body[@name='gripper']/inertial")
  wr.set('mass','.156929')
  wr.set('diaginertia',sc.numbers(np.fromstring(wr.get('diaginertia'),sep=' ')*.156929/.161))
  blocks(root)
  for label,xx,yy in (("l",77.75,149.),("r",52.25,-168.)):
   slot=ET.SubElement(root.find('worldbody'),'geom',type='box',name='post_stop_'+label,pos=sc.mm([xx,yy,14.8]),size=sc.mm([4.,5.,14.8]))
   coupled.patch_geom(slot)
  # Sensitivity of the two free posts with an installed DIN 934 M3 nut.
  for side in ('left','right'):
   inode=root.find(f".//body[@name='post_{side}']/inertial")
   m0=3.21034/1000
   c0=np.fromstring(inode.get('pos'),sep=' ')
   I=np.fromstring(inode.get('fullinertia'),sep=' ')*m0/float(inode.get('mass'))
   ff=np.array([[I[0],I[3],I[4]],[I[3],I[1],I[5]],[I[4],I[5],I[2]]])
   c=np.array([0.,-.01775,.0116])
   mass=.00038
   cm=(m0*c0+mass*c)/(m0+mass)
   def so(q):return (q@q)*np.eye(3)-np.outer(q,q)
   jz=mass*(.00135**2+.0029**2)*.5
   jx=.5*jz+mass*.0024**2/12
   ff+=m0*so(c0-cm)+mass*so(c-cm)+np.diag([jx,jx,jz])
   inode.attrib.update(mass=str(m0+mass),pos=sc.numbers(cm),fullinertia=sc.numbers([*np.diag(ff),ff[0,1],ff[0,2],ff[1,2]]))
   print("post",side,"mass_g",1000*(m0+mass),"margin_mm",6.25+1000*cm[1],flush=True)
  # Both paired M3 washers travel with the fan throughout the entire run.
  fan=root.find(".//body[@name='fan']")
  thick=1.
  for i,sgn in enumerate((-1,1)):
   for j in range(8):
    az=j*np.pi/4.
    xy=[sgn*41.25+2.90*np.cos(az),-sgn*41.25+2.90*np.sin(az)]
    geom=ET.SubElement(fan,'geom',name=f'pad_{i}_{j}',type='box',pos=sc.mm([*xy,25.+thick/2]),size=sc.mm([.47,.81,thick/2]),quat=sc.numbers(sc.quat(g.rz(j*45.))))
    coupled.patch_geom(geom)
  self.extra=0.
  if ADD_MASS:
   # SI. Each pair is an annular cylinder, uniform steel estimate. Adhesive excluded.
   r1,r2,h=.0016,.0035,.001
   mass=7850.*np.pi*(r2*r2-r1*r1)*h
   self.extra=2*mass
   node=fan.find("inertial")
   m0=float(node.get("mass"))
   c0=np.fromstring(node.get("pos"),sep=' ')
   I=np.fromstring(node.get('fullinertia'),sep=' ')
   ff=np.array([[I[0],I[3],I[4]],[I[3],I[1],I[5]],[I[4],I[5],I[2]]])
   cc=np.array([[sg*.04125,-sg*.04125,.0255] for sg in (-1,1)])
   cm=(m0*c0+mass*cc.sum(axis=0))/(m0+2*mass)
   def offset(q):return (q@q)*np.eye(3)-np.outer(q,q)
   jz=mass*(r1*r1+r2*r2)/2
   jx=mass*(3*(r1*r1+r2*r2)+h*h)/12
   ff+=m0*offset(c0-cm)
   for c in cc:ff+=mass*offset(c-cm)+np.diag([jx,jx,jz])
   node.attrib.update(mass=str(m0+2*mass),pos=sc.numbers(cm),fullinertia=sc.numbers([*np.diag(ff),ff[0,1],ff[0,2],ff[1,2]]))
  print('washer load kg',self.extra,flush=True)
  self.counts={}
  self.peaks={}
  self.events=[]
  self.startpark={}
  self.errs={}
 def capture(self,t,m,d,catch):
  super().capture(t,m,d,catch)
  for i,t0 in self.startpark.items():
   e=np.linalg.norm(self.screws[i].q[:3]-self.screws[i].park)*1000
   self.errs[i]=max(float(e),self.errs.get(i,0))

 def initialize(self,m,d,catch):
  super().initialize(m,d,catch)
  self.logged=0
  if DEMO:
   from single_setup import OneDock
   self.station=OneDock(self,d,catch,DEMO)
   self.startpark={0:0.,1:0.}
 def before(self,t,d,catch,seg):
  if seg and seg[0]=='install':self.startpark.pop(seg[1],None)
  if self.logged!=self.checkpoint:
   op,k=self.completed[-1]
   if isinstance(k,int) and k<4:
    self.events.append([op,k,t,self.screws[k].status()])
    if op=='remove':self.startpark[k]=t
  m=self.m
  if not hasattr(self,'labels'):
   self.labels=[m.geom(j).name for j in range(m.ngeom)]
   self.scope={j for j,n in enumerate(self.labels) if n.startswith(('riser_','board_','pad_'))}
   self.cf=np.zeros(6)
   self.flag=np.array([i in self.scope for i in range(m.ngeom)])
  self.timecheck=t
  if self.logged!=self.checkpoint:
   print('finished',self.completed[-1],t, 'poses',np.round(d.xpos[self.pieces]*1e3,3).ravel().tolist(),flush=True)
   self.logged=self.checkpoint
  super().before(t,d,catch,seg)
 def after(self,m,d):
  if not d.ncon:return
  ids=d.contact.geom
  ii=np.nonzero(np.any(self.flag[ids],axis=1))[0]
  for j in ii:
   a,b=ids[j]
   if b in self.scope:a,b=b,a
   if self.labels[a].startswith('pad_') and self.timecheck<170 and self.timecheck%0.02>.001 and m.body(m.geom_bodyid[b]).name in ('post_left','post_right'):continue
   if self.labels[a].startswith("board_slot") and self.labels[b].endswith("cap") and (self.timecheck*1000)%50>0.1:continue
   ob=self.labels[b] or m.body(m.geom_bodyid[b]).name
   ky=self.labels[a]+' '+ob
   self.counts[ky]=self.counts.get(ky,0)+1
   mj.mj_contactForce(m,d,j,self.cf)
   self.peaks[ky]=max(self.peaks.get(ky,0),float(self.cf[0]))
   if self.labels[a].startswith("board_lip") and ob.startswith('bolt'):
    f=self.screws[int(ob[4])]
    f.keeper_n=max(f.keeper_n,float(self.cf[0]))
from dynamic_final import Reaction
from solve_final import simulate
reaction=Reaction()
u=p.Program(final=True,single=DEMO)
if not DEMO:
 base_t=next(s["start"] for s in u.stages if s["name"]=="Перенос А → Б")

 def tune(u,dx=.95,dy=2.4,xb=1.2,yb=.5):
  for t,f in zip(u.times,u.frames):
   t=t-base_t+418.94
   if 444<t<446.5 or 448<t<453.5:
    x,y,z,a=f.tcp
    f.tcp=(x+dx,y+dy,z,a) if t<446.5 else (x+xb,y+yb,z,a)
    f.q=g.ik(*f.tcp)

 tune(u,.85,2.31,.75,-.75)
 for t,f in zip(u.times,u.frames):
  t=t-base_t+418.94
  if (432.85<t<433.9 or 439.8<t<440.9):
   x,y,z,a=f.tcp
   f.tcp=x,y-1.90,z,a
   f.q=g.ik(*f.tcp)


base=S
def inspect_times(plan):
 allst={}
 for i,s in enumerate(plan.stages):
  t0=round(s['start'],3)
  t1=round(plan.stages[i+1]['start'] if i<len(plan.stages)-1 else plan.duration,3)
  print(s['name'],round(t1-t0,3),t0,t1)
  group='change' if any(k in s['name'] for k in ('PH1','FR1','HEX')) else 'screws' if any(k in s['name'].lower() for k in ('винт','закрепить')) else 'rest'
  allst[group]=allst.get(group,0)+t1-t0
 print(allst,'swap gross',sum(e-s for act,key,s,e in plan.intervals if isinstance(key,str)))
inspect_times(u)

# switch from a smoothstep over the entire screw travel to a speed-limited profile
# with 0.4 s of parabolic-speed ramps. Use a simple linear velocity ramp at the ends.
def reparam(plan,rpm,ramp,scale=1.):
 new=[0.]; old=plan.times[:]
 times={}
 entries=[]
 for i,(l,r) in enumerate(zip(old,old[1:])):
  d=round(r-l,4)
  rev=abs(plan.frames[i+1].phase-plan.frames[i].phase)/(2*np.pi)
  if rev>2:
   speedtime=math.ceil(rev*60/rpm*100-.00001)/100
   d=round(ramp+speedtime,3)
   entries.append((i,d,rev))
  elif any(a-.0001<=l<b-.0001 and isinstance(k,str) for act,k,a,b in plan.intervals):
   d=d*.85
  elif any(a-.0001<=l<b-.0001 and isinstance(k,int) and k<4 for act,k,a,b in plan.intervals):
   d=round(d*scale,2)
  elif not any(a-.0001<=l<b-.0001 and isinstance(k,int) for act,k,a,b in plan.intervals):
   if d!=1.30:d=round(d*1.0,2)
  new.append(round(new[-1]+d,4))
 def convert(t):return np.interp(t,old,new).item()
 if plan.handover_s is not None:plan.handover_s=convert(plan.handover_s)
 for stage in plan.stages:stage['start']=convert(stage['start'])
 plan.intervals=[(act,key,convert(a),convert(b)) for act,key,a,b in plan.intervals]
 plan.times=new
 plan.duration=new[-1]
 print("spin",entries,sum(e[1] for e in entries))
 return plan
ramp=.40
rpm=36
u=reparam(u,rpm,ramp,1.0)
u.spin_ramp=ramp

inspect_times(u)
# Unload the left support before opening. Pause on the right so that
# its foot settles on the board before the jaws release the upper arm.
# Only the trajectory changes. The stop positions and tolerances stay fixed.
release_height_mm = 0.08
settle_s = 0.06
if not DEMO:
 for part,rest in zip((p.LEFT,p.RIGHT),g.REST):
  start,end=next((a,b) for op,k,a,b in u.intervals if op=='remove' and k==part)
  points=[i for i,(t,f) in enumerate(zip(u.times,u.frames))
          if start<t<end and f.tcp is not None and np.allclose(f.tcp[:3],rest)]
  if len(points)!=2 or points[1]!=points[0]+1:
   raise ValueError(f"Unexpected bridge release waypoints for part {part}")
  if part==p.LEFT:
   for i in points:
    f=u.frames[i]
    x,y,z,yaw=f.tcp
    f.tcp=(x,y,z+release_height_mm,yaw)
    f.q=g.ik(*f.tcp)
  else:
   i=points[0]
   if u.times[i]+settle_s>=u.times[i+1]:raise ValueError("Invalid settling time")
   u.times.insert(i+1,u.times[i]+settle_s)
   u.frames.insert(i+1,u.frames[i])

 # Offset of the two released posts on their flat resting points.
 # Centre return path on each socket before lowering it.
 for t,f in zip(u.times,u.frames):
  if f.tcp is None:continue
  dx=dy=0.
  if 492.5<t<496.4:dx=float(os.getenv('DX_R','0.16'))
  if 503.1<t<506.9:dx=float(os.getenv('DX_L','-0.19'))
  if 513.7<t<515.8:dx=.0;dy=-.04
  if dx or dy:
   x,y,z,a=f.tcp
   f.tcp=x+dx,y+dy,z,a
   f.q=g.ik(*f.tcp)

from hand import contact,handling
_bridge_orig=handling._bridge
def _bridge_mass(world,item):
 _bridge_orig(world,item)
 return (.14919,-5.13346,.65526),(136.6452,105.6155,50.60358,.51871,-.54245,35.26343)
handling._bridge=_bridge_mass
contact.MASS.update(cassette=.0335786,bar=.0165306)
for k,v in dict(PH1=.138487,HEX=.137487,FR1=.124959).items():pl.TOOL[k]=(v,pl.TOOL[k][1])
from hand import latch
for k in pl.TOOL:latch.MASSES[k]=pl.TOOL[k][0]
import functools
latch.exchange=functools.partial(latch.exchange,spring_rate=reaction.rate)
st=RunAll(u)
run=simulate(u,reaction=reaction,opts=pl.Options(rated_only=True),rig=st,until=float(os.environ.get("UNTIL","999")))
result=st.outcome(run)
result['release_height_mm']=release_height_mm
result['settle_s']=settle_s
result['return_trim_mm']=[float(os.getenv('DX_R','0.16')),float(os.getenv('DX_L','-0.19'))]
result['coupled']=reaction.finish(str(base/sys.argv[8]))
result.update(extra_mass_kg=st.extra,rings_mm=[7,3.2,1.0],park=g.PARK,nominal=[PH,HEX,TOP,TH],contacts=st.counts,forces=st.peaks,results=st.events,drift=st.errs,ops=u.intervals,stages=u.stages)
print(result,flush=True)
if DEMO:
 result.update(demo=DEMO,handover_s=u.handover_s,manual_swap=st.station.swapped)
 if result['ok']:
  checks=verify.evaluate_arm(run,expected_exchanges=4 if DEMO=='combo' else 2)
  result['lock']=checks['ok']
  result['all_checks']=checks
  result['ok']=bool(checks['ok'] and st.station.swapped==(DEMO=='combo'))
elif not result['stop'] and len(st.completed)==30:
 checks=verify.evaluate_arm(run);result['lock']=checks['ok'];result['all_checks']=checks
 mid=next(r[3] for r in u.intervals if r[:2]==('remove',7))+.6
 result['liftstats']=st.result(mid)
 print(result['lock'],result['liftstats'],flush=True)
name=sys.argv[8]
verify._save(base/(name+'.json'),result)
verify._replay(base/(name+'.npz'),run,np.array(st.points))


