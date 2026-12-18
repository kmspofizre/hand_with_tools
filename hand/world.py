"""Continuous bench run. All changing objects live in one MjData.

Simplifications: upright screws, pitch and seating represented by constraints,
spring/damper approximation to contact with the bit. The optional retaining
fork is hypothetical. The latch cam is audited separately at measured twists.
No joint or workpiece is teleported on picking, depositing, or changing tools.
"""
from math import hypot, pi, sqrt, remainder
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from . import geometry as g, handling
from .scene import quat, numbers
from .coupled import LiftRig, patch_geom
from .plant import Options, simulate
from .program import Program, INITIAL
from .threads import DEFAULT, LEAD, FORK

def _radians(root):
    # Local contact fixtures use degrees. The SO-101 parent model uses radians.
    for el in root.iter():
        if 'euler' in el.attrib:
            el.set('euler',numbers(np.radians(np.fromstring(el.get('euler'),sep=' '))))

def _part(root,kind,name):
    xml,org,rot,_,_=handling._pinch_model(kind,g.TRAY[:2],False,as_xml=True)
    local=xml.find('worldbody')
    world=root.find('worldbody')
    q=quat(rot)
    if kind=='grille_center':
        root.find("asset").append(xml.find("asset/mesh[@name='toe']"))
        for side in ('left','right'):
            toe=world.find(f".//geom[@name='toe_{side}']")
            toe.attrib.pop('pos')
            toe.attrib.pop('size')
            toe.attrib.update(type='mesh',mesh='toe')
    item=local.find("body[@name='item']")
    item.attrib.update(name=name,pos=numbers(org*.001),quat=numbers(q))
    if kind=='grille_center':
        # The eye surrounds a bore. Four contact patches per eye suffice here,
        # since the coupled version grips a spoke rather than the eye itself.
        for el in item.findall("geom"):
            if el.get("type")=="box" and el.get("euler"):item.remove(el)
        for side in (-1,1):
            cy=side*41.25*np.sqrt(2)
            for x,y in [(0,3.2),(0,-3.2),(3.2,0),(-3.2,0)]:
                ET.SubElement(item,'geom',type='box',pos=numbers([x*.001,(cy+y)*.001,0]),
                              size='.0007 .0007 .0009')
    for el in item.findall('geom'):
        patch_geom(el)
        el.attrib.pop("name",None)
    _radians(item)
    world.append(item)
    base=ET.SubElement(world,'body',name='seat_'+name,pos=numbers(org*.001),quat=numbers(q))
    for el in local.findall('geom'):
        label=el.get('name','')
        if kind.startswith('grille') and not label.startswith('tray'):continue
        if label=='table':continue
        patch_geom(el)
        el.set('name',name+'_'+label)
        base.append(el)

class Screw:
    def __init__(self,index,fork,*,shelf=False):
        self.shelf=shelf
        self.i=index
        self.name=f'm3_{index}'
        self.tool='PH1' if index<2 else 'HEX'
        self.origin=np.array(g.BOLTS[index])*.001
        self.park=np.array(g.PARK[index])*.001-self.origin
        self.mass=.00055 if index<2 else .0021
        self.limit=(.0031 if index<2 else .010)-DEFAULT.end_relief_mm*.001
        self.symmetry=pi/2 if index<2 else pi/3
        self.fork=fork
        self.in_nut=True
        self.off=False
        self.visited=False
        self.contact=False
        self.first_turn=None
        self.peak=0.
        self.press=0.
        self.obstruction=False
        self.phase_slip=False
        self.checked=False
        self.parked=False
        self.last=None
        self.keeper_n=0.

    def add(self,root):
        eq=root.find('equality')
        body=ET.SubElement(root.find('worldbody'),'body',name=self.name,pos=numbers(self.origin))
        inertia=1.65e-9 if self.i<2 else 3.2e-9
        ET.SubElement(body,'inertial',mass=str(self.mass),pos='0 0 0',diaginertia=numbers([inertia]*3))
        for j in range(4):
            attrs=dict(type='slide' if j<3 else 'hinge',axis=numbers(np.eye(3)[min(2,j)]),
                       name=self.name+str(j),frictionloss='0',damping='0',armature='0')
            if j==2:attrs.update(limited='true',range=f'{-self.origin[2] if self.shelf else self.park[2]} 1',solreflimit='.002 1',solimplimit='.995 .999 .0001')
            if j==3:attrs.update(limited='true',range='0 1000',damping='.001',solreflimit='.002 1',
                                 solimplimit='.995 .999 .0001')
            ET.SubElement(body,'joint',**attrs)
        for j in [0,1,3]:
            attr=dict(joint1=self.name+str(j),name=self.name+str(j),solref='.002 1',solimp='.995 .999 .0001')
            if j==3:attr.update(joint2=self.name+'2',polycoef=f'0 {1/LEAD} 0 0 0')
            ET.SubElement(eq,'joint',**attr)

    def bind(self,m,d):
        j=m.joint(self.name+'0')
        a=int(j.qposadr[0])
        b=int(j.dofadr[0])
        self.q=d.qpos[a:a+4]
        self.v=d.qvel[b:b+4]
        self.f=d.qfrc_applied[b:b+4]
        self.eqs=[m.eq(self.name+str(i)).id for i in [0,1,3]]
        self.body=m.body(self.tool).id
        self.force=np.zeros(m.nv)

    def interact(self,m,d,catch,seg):
        x,y,z,theta=self.q
        vx,vy,vz,omega=self.v
        bit=d.xpos[self.body]-g.TCP*.001*d.xmat[self.body,2::3]
        delta=bit-self.origin-self.q[:3]
        rel=np.zeros(3)
        if self.last is not None:rel=(bit-self.last)/m.opt.timestep-self.v[:3]
        self.last=bit
        phase=remainder(d.qpos[5]-theta,self.symmetry)
        gap=delta[2]-DEFAULT.preload_mm*.001
        near=hypot(*delta[:2])<=DEFAULT.alignment_mm*.001 and -.003<=gap<.002
        engaged=near and gap<=0 and abs(phase)<np.radians(DEFAULT.phase_window_deg)
        if near and gap<=0 and not engaged and abs(d.qvel[5])>.1:
            self.phase_slip=True
        if engaged:self.contact=True
        if self.in_nut and theta*LEAD>=self.limit and z>=self.limit-.00005:
            self.in_nut=False
            self.off=True
            d.eq_active[self.eqs]=False
        if not self.in_nut and engaged and d.qvel[5]<0 and omega<0 and hypot(x,y)<.00032 and abs(z-self.limit)<.00022 and abs(theta*LEAD-self.limit)<.00001:
            self.in_nut=True
            d.eq_active[self.eqs]=True
        k=DEFAULT.tool_stiffness_n_m
        damping=1.05*sqrt(self.mass*k)
        self.f[:]=0.
        drive=0.
        if near:
            pull=DEFAULT.bit_pull_n/(1+max(0,gap)/.0004)**2
            push=max(0.,-k*gap-damping*rel[2]) if gap<0 else 0.
            self.press=max(self.press,push)
            self.f[2]=pull-push
            if engaged:
                self.f[:2]=k*delta[:2]+damping*rel[:2]
                drive=np.clip(.6*phase,-.25,.25)
                self.peak=max(self.peak,abs(float(drive)))
            # The shaft and robot see the opposite wrench from the bit.
            self.force[:]=0
            mj.mj_applyFT(m,d,-self.f[:3],np.zeros(3),bit,self.body,self.force)
            d.qfrc_applied[:]+=self.force
            d.qfrc_applied[5]-=drive
        px,py,pz=self.park
        if abs(z-pz)<.0003 and hypot(x-px,y-py)<.0004:self.visited=True
        # The fork is stationary, open on -X. Only a head under the shelf
        # can receive a normal reaction. No dependency on path time/direction.
        if self.fork and hypot(x-px,y-py)<.009:
            u=max(0., -.002-(x-px),(x-px)-.004)
            v=max(0.,.0021-abs(y-py))
            head=.003 if self.i<2 else .00275
            if u*u+v*v<head*head and abs(y-py)<.004:
                penetration=z-pz-FORK["roof_gap_mm"]*.001
                if 0.<penetration<=.0005:
                    load=max(0.,FORK["roof_stiffness_n_m"]*penetration+.75*damping*vz)
                    self.f[2]-=load
                    self.keeper_n=max(self.keeper_n,load)
                elif .0005<penetration<.0036:self.obstruction=True
            if z-pz<.0003:
                self.f[:2]-=.12*damping*self.v[:2]
        if not self.in_nut and hypot(x,y)<.0006 and z<self.limit:
            self.f[2]+=max(0.,k*(self.limit-z)-damping*vz)
        drag=(DEFAULT.breakaway_nm if theta<.06 else DEFAULT.running_nm) if self.in_nut else 0.
        applied=drive+(self.f[2]-self.mass*9.80665)*LEAD
        self.f[3]=drive-max(-drag,min(drag,applied))

    def status(self):
        return dict(index=self.i,contact=bool(self.contact),left_nut=self.off,visited_park=self.visited,
                    threaded=self.in_nut,turns=round(float(self.q[3]/(2*pi)),4),
                    park_error_mm=round(float(np.linalg.norm(self.q[:3]-self.park)*1000),4),
                    installed_error_mm=round(float(np.linalg.norm(self.q[:3])*1000),4),
                    slip=self.phase_slip,peak_drive_Nm=round(float(self.peak),5),
                    peak_press_N=round(float(self.press),5),keeper_reaction_N=round(float(self.keeper_n),5))

class Station(LiftRig):
    """Stop when a measured operation fails. Never advance on the plan alone."""
    def __init__(self,plan):
        self.plan=plan
        self.screws=[Screw(i,plan.fork,shelf=plan.final) for i in range(4)]
        self.points=[]
        self.completed=[]
        self.stop=None
        self.checkpoint=0
        self.transit=0.
        self.closing=None

    def add(self,root):
        super().add(root)
        root.find("option").attrib.update(timestep='.001',impratio='3',iterations='55')
        # The coarse 61 guide boxes in the lift-only rig span the empty
        # stem sockets of 63. Keep the inner guide wall up to each socket.
        for key,sign in [('left_n',-1),('right_s',1)]:
            wall=root.find(f".//geom[@name='guideA_{key}']")
            wall.set('size',numbers([.001275,.007,.00395]))
            wall.set('pos',numbers((np.array(g.A)+[sign*51.025,-sign*41.25,3.95])*.001))
        for screw in self.screws:screw.add(root)
        for k in ('left','right'):_part(root,k,'post_'+k)
        _part(root,'grille_center' if self.plan.central else 'grille','jl92')

    def initialize(self,m,d,catch):
        super().initialize(m,d,catch)
        for screw in self.screws:screw.bind(m,d)
        self.names=('jl92','post_left','post_right','cassette','bar','fan')
        self.pieces=[m.body(k).id for k in self.names]
        self.base_forces=d.qfrc_applied.copy()

    def before(self,t,d,catch,seg):
        super().before(t,d,catch,seg)
        self.current_t=t
        d.qfrc_applied[:]=self.base_forces
        self.closing=None
        # In E the mesh contacts alone support and retain parked screws.
        if not self.plan.final:
            for fastener in self.screws:
                # Friction at a parked screw. Floors represent fixed, upright holes.
                if fastener.visited and fastener.q[2]-fastener.park[2]<.0003:
                    fastener.f[:2]-=.12*sqrt(fastener.mass*DEFAULT.tool_stiffness_n_m)*fastener.v[:2]
        if seg and isinstance(seg[1],int):
            action,key,_,_=seg
            if key<4:
                screw=self.screws[key]
                if catch.active==screw.tool:
                    screw.interact(self.m,d,catch,seg)
                    if screw.obstruction:self.stop=f'{action} {key} fork_collision'
                    if action=='remove' and screw.visited and screw.q[2]>screw.park[2]+.005:
                        self.stop=f'{action} {key} screw_not_released'
            elif key in (4,5,6):
                self.closing=key
        if self.checkpoint>=len(self.plan.intervals):return
        op,key,a,b=self.plan.intervals[self.checkpoint]
        if t<b-1e-6:return
        self.checkpoint+=1
        taking=op=='remove'
        error=None
        if isinstance(key,str):
            if not catch.events or catch.events[-1][:2]!=(op,key) or catch.events[-1][2]<a:
                error='lock_not_verified'
        elif key<4:
            state=self.screws[key].status()
            if state['slip']:error='bit_slip'
            elif taking:
                if not state['left_nut']:error='thread_not_free'
                elif not state['visited_park']:error='missed_park'
                elif state['park_error_mm']>.3:error='screw_not_released'
            elif not state['threaded'] or state['installed_error_mm']>.08 or abs(state['turns'])>.02:
                error='screw_not_seated'
        elif key<7:
            target=(*g.TRAY[:2],4.8) if key==4 else g.REST[key-5]
            if not taking:target=INITIAL[key]
            xyz=d.xpos[self.pieces[key-4]]*1000
            if np.linalg.norm(xyz-target)>.6:error='part_not_placed'
        else:
            target=np.array(g.B if taking else g.A)
            if np.max(abs(d.xpos[self.ids[1]]*1000-target))>.5:error='case_not_placed'
            if np.max(abs(d.xpos[self.ids[2]]*1000-target-[0.,0.,3.9]))>.5:error='fan_not_placed'
        if error:self.stop=f'{op} {key} {error}'
        else:self.completed.append([op,key])

    def preload(self,d,req,seg):
        if self.closing is not None and self.engaged:
            target=(2.29 if self.plan.central else 5.6) if self.closing==4 else 6.6
            # The torque controller closes both jaws through the 10 mm pinion.
            reference=self.plan.sample(self.current_t).fingers
            if reference<=target+.01:
                req[5]=(.05 if self.closing==4 else .002)-.04*d.qvel[5]

    def capture(self,t,m,d,catch):
        super().capture(t,m,d,catch)
        self.points.append([t,*np.concatenate([s.q for s in self.screws]),
                            *d.xpos[self.pieces].ravel(),*d.xquat[self.pieces].ravel(),
                            *d.qpos[self.jaws]*1000+10.6])

    def outcome(self,run):
        items={k:np.round(self.points[-1][17+3*j:20+3*j],7).tolist() for j,k in enumerate(self.names)}
        return dict(ok=not self.stop and not run.info['errors'] and len(self.completed)==len(self.plan.intervals),
            stop=self.stop,completed=self.completed,elapsed_s=run.info['duration_s'],
            screws=[s.status() for s in self.screws],positions_m=items,plant=run.info)

def attempt(plan=None,opts=Options(),*,until=None):
    plan=plan or Program(central=True)
    station=Station(plan)
    run=simulate(plan,opts,rig=station,until=until)
    return station.outcome(run),run,np.array(station.points)

