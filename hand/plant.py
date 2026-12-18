"""Forward dynamics for the six axes, master, three tool bodies and dock catches.

No robot I/O. Only initial joint positions are assigned. A servo tracks a reference
under gravity, using measured positions and speeds. The four constraints per
cycle (one catch per dock, one active bayonet) are conditional on *measured*
pose and twist. Local threads, moving part contacts and detent force are tested
against the resulting traces. These local solvers do not push back on this plant.
"""
from dataclasses import dataclass
from math import pi
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from . import geometry as g
from .program import Program, RACK_PARK
from .scene import quat, numbers

RATED = .980665
STALL = 3*RATED
OMEGA = 45*pi/30
TOOL = {'PH1':(.144,.1143), 'FR1':(.129,.1035), 'HEX':(.143,.1139)}
KEYS = tuple(TOOL)
DT = .002
# 0.4 Nm is a separate, *hypothetical* mechanical assist. Default zero.
@dataclass(frozen=True)
class Options:
    assistance: float = 0.
    rated_only: bool = False
    tool_mass_scale: float = 1.
    phase_bias: float = 0.
    dock_error_mm: float = 0.

def build(opts=Options(), rig=None):
    root=ET.parse(g.ASSETS/'so101/so101.xml').getroot()
    root.find('compiler').set('meshdir',str(g.ASSETS/'so101/assets'))
    root.find('option').attrib.update(timestep=str(DT),gravity="0 0 -9.80665",
        integrator="implicitfast",iterations="35",tolerance="1e-10")
    world=root.find('worldbody')
    world.find('body').set('pos',numbers(np.multiply(g.MOUNT,.001)))
    wr=world.find(".//body[@name='gripper']")
    for kid in list(wr):
        if kid.tag!='joint':
            wr.remove(kid)
    # The master mass includes the motor. Partition rotor inertia explicitly.
    ET.SubElement(wr,'inertial',mass='.161',pos='.007 -.0001 -.0419',
                  diaginertia='.00022 .00022 .00013')
    rot=ET.SubElement(wr,'body',name='drive')
    ET.SubElement(rot,'inertial',mass='.010',pos='0 0 -.03',
                  diaginertia='.000002 .000002 .000002')
    ET.SubElement(rot,'joint',name='tool_drive',axis='0 0 1',limited='false',
                  armature='.0007',damping='.002',frictionloss='0')
    # Use a separate geometry screen with actual visual meshes. Discard stock
    # convex finger proxies that fill the keyways and duplicate our payloads.
    for body in world.iter('body'):
        for geom in body.findall('geom'):
            body.remove(geom)
    for j in world.iter('joint'):
        if j.get('name')!='tool_drive':
            j.attrib.update(armature='.005',damping='.025',frictionloss='0')
    root.remove(root.find('actuator'))
    act=ET.SubElement(root,'actuator')
    for j in world.iter('joint'):
        ET.SubElement(act,'motor',name=j.get('name'),joint=j.get('name'),
                      ctrllimited='true',ctrlrange='-2.942 2.942')
    eq=ET.SubElement(root,'equality')
    for k,(mass,length) in TOOL.items():
        axis=g.rz(g.DOCKS[k])
        origin=g.dock_wrist(k)+axis @ [0.,opts.dock_error_mm,0.]
        tool=ET.SubElement(world,'body',name=k,pos=numbers(origin*.001),
                           quat=numbers(quat(g.rotation((0,-90,g.DOCKS[k])))))
        ET.SubElement(tool,'freejoint')
        # Translational inertia comes from estimated print and insert masses.
        ET.SubElement(tool,'inertial',mass=str(mass*opts.tool_mass_scale),
                      pos=f'0 0 {-length}',diaginertia='.00022 .00022 .00006')
        for side in ('rack','lock'):
            attrs=dict(name=side+k,body1=k,torquescale='.35',solref='.0045 1',
                       solimp='.999 .9999 .0001',active='true')
            if side=='lock':
                attrs.update(body2='gripper',relpose='0 0 0 1 0 0 0',active='false')
            else:
                attrs.update(body1='world',body2=k)
            ET.SubElement(eq,'weld',**attrs)
    if rig is not None:
        rig.add(root)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

def targets(plan,dt=.01):
    """Sample exact path at 100 Hz, preserving all integer turns of Q6."""
    ts=np.arange(0.,plan.duration+dt*.51,dt)
    rows=np.empty((len(ts),6))
    for j,t in enumerate(ts):
        a=plan.sample(t)
        rows[j,:5]=a.q
        rows[j,5]=a.drive
    return ts,rows

def intervals(plan,t):
    return next((v for v in plan.intervals if v[2]-1e-6<=t<v[3]-1e-6),None)


class Coupling:
    """Passive discrete detents. Advance through alignment and twist in order."""
    def __init__(self,m,opts):
        self.wrist=m.body('gripper').id
        self.racks={k:m.eq('rack'+k).id for k in KEYS}
        self.locks={k:m.eq('lock'+k).id for k in KEYS}
        self.tool_ids={k:m.body(k).id for k in KEYS}
        self.centres={k:m.body(k).pos*1000 for k in KEYS}
        self.axes={k:g.rz(g.DOCKS[k]) for k in KEYS}
        self.roll0=g.ik(*g.dock_wrist('PH1'),horizontal=True)[4]
        self.opts=opts
        self.begin=0.
        self.active=None
        self.seated=None
        self.events=[]


    def observe(self,d,k,op):
        dev=self.axes[k].T @ (1000*d.xpos[self.wrist]-self.centres[k])
        roll=np.degrees(d.qpos[4]-self.roll0)
        blade=np.degrees(d.qpos[5])+self.opts.phase_bias
        phase=(roll+blade+90)%180-90
        aligned=abs(phase)<2.09 and dev@dev<.5**2
        if self.active is None and op=='pick':
            if aligned and 42<roll<48:
                self.seated=k
            if self.seated==k and aligned and abs(roll)<.045:
                d.eq_active[self.racks[k]]=False
                d.eq_active[self.locks[k]]=True
                self.active=k
                self.seated=None
                self.events.append(('pick',k,round(float(d.time+self.begin),3)))
        elif self.active==k and op=='drop':
            if aligned and .045<roll<3 and self.seated is None:
                # The cradle supports the housing as the wrist turns inside it.
                d.eq_active[self.racks[k]]=True
                d.eq_active[self.locks[k]]=False
                self.seated=k
            if self.seated==k and aligned and 44.5<roll<50:
                self.active=None
                self.seated=None
                self.events.append(('drop',k,round(float(d.time+self.begin),3)))
        return dev,roll,blade

@dataclass
class Run:
    plan: Program
    time: np.ndarray
    joints: np.ndarray
    effort: np.ndarray
    velocity: np.ndarray
    tcp: np.ndarray
    bodies: np.ndarray
    held: np.ndarray
    info: dict

    def segment(self,op,key):
        _,_,a,b=next(i for i in self.plan.intervals if i[:2]==(op,key))
        return self.trace(a,b,key)

    def trace(self,a,b,key):
        idx=(self.time>=a-1e-6)&(self.time<=b+1e-6)
        t=self.time[idx]
        v=self.joints[idx,5]
        if key>=4:
            v=RACK_PARK-10.*(v-2*pi*np.rint(v[0]/(2*pi)))
        return np.column_stack((t-t[0],self.tcp[idx],v))

    def latch_trace(self,key,a,b):
        ix=(self.time>=a-1e-6)&(self.time<=b+1e-6)
        t=self.time[ix]
        x=(self.bodies[ix,0,:3]*1000-g.dock_wrist(key)) @ g.rz(g.DOCKS[key])
        x[:,1]-=self.info['dock_error_mm']
        zero=g.ik(*g.dock_wrist(key),horizontal=True)[4]
        roll=np.degrees(self.joints[ix,4]-zero)
        blade=np.degrees(self.joints[ix,5])+self.info['phase_bias_deg']
        return np.column_stack((t-t[0],x,roll,blade-360*round(blade[0]/360)))

def simulate(plan=None,opts=Options(),*,until=None,begin=0.,rig=None):
    """One continuous run. Servo feedforward uses the current arm and attached mass."""
    plan=plan or Program()
    m=build(opts,rig)
    d=mj.MjData(m)
    catch=Coupling(m,opts)
    catch.begin=begin
    ts,goals=targets(plan)
    ti=round(begin/.01)
    begin=ti*.01
    goals=goals[ti:]
    ts=ts[ti:]
    d.qpos[:6]=goals[0]
    mj.mj_forward(m,d)
    dt=m.opt.timestep
    n=round((min(until or plan.duration,plan.duration)-begin)/dt)+1
    stride=round(.01/dt)
    times=begin+np.arange(0,n,stride)*dt
    limits=m.jnt_range[:5].copy()
    log=np.empty((len(times),21))
    bodies=np.empty((len(times),4,7))
    who=np.zeros(len(times),np.int8)
    ids=[catch.wrist]+[catch.tool_ids[k] for k in KEYS]
    # The plant has finite motor torque and a linear DC speed envelope.
    # Gains and reflected inertia are hypotheses, not a calibration.
    kp=np.array([620.,850.,660.,310.,195.,41.])
    kd=np.array([4.1,4.,2.2,1.7,1.25,.285])
    rate=np.gradient(goals,.01,axis=0)
    feed=np.zeros(m.nv)
    mass_gravity={k:np.array([0.,0.,TOOL[k][0]*opts.tool_mass_scale*9.80665]) for k in KEYS}
    zeros=np.zeros(3)
    assistance=np.array([0.,-opts.assistance,0.,0.,0.,0.])
    d.qfrc_applied[:6]=assistance
    if rig is not None:rig.initialize(m,d,catch)
    stages=iter(v for v in plan.intervals if v[3]>begin+1.e-6)
    seg=next(stages)
    issues=[]
    sat=np.zeros(6,dtype=int)
    max_effort=np.zeros(6)
    max_speed=np.zeros(6)
    over=np.zeros(6,dtype=int)
    max_error=np.zeros(6)
    min_margin=1e3
    for i in range(n):
        t=i*dt+begin
        l,s=divmod(i,stride)
        mj.mj_step1(m,d)
        while seg and t>=seg[3]-1.e-6:
            op,key,_,_=seg
            if op in ('pick','drop'):
                if not catch.events or catch.events[-1][:2]!=(op,key) or catch.events[-1][2]<seg[2]:
                    issues.append(f"{op} {key} at {seg[2]:.2f}s: detent not reached")
                    catch.seated=None
            seg=next(stages,None)
        if seg and t>=seg[2]-1.e-6 and isinstance(seg[1],str):
            catch.observe(d,seg[1],seg[0])
        segment=seg if seg and t>=seg[2]-1e-6 else None
        if rig is not None:rig.before(t,d,catch,segment)
        q,v=d.qpos[:6],d.qvel[:6]
        if s and l+1<len(ts):
            f=s/stride
            goal=goals[l]*(1-f)+goals[l+1]*f
            speed=rate[l]*(1-f)+rate[l+1]*f
        else:
            goal=goals[l]
            speed=rate[l]
        # Feedforward cancels gravity, never moves a body. The locked tool
        # contributes through the measured position of the tool COM.
        feed[:]=d.qfrc_bias
        k=catch.active
        if k and not catch.seated:
            mj.mj_applyFT(m,d,mass_gravity[k],zeros,d.xipos[catch.tool_ids[k]],catch.wrist,feed)
        req=kp*(goal-q)+kd*(speed-v)+feed[:6]+m.dof_damping[:6]*speed-assistance
        cap=np.minimum(RATED if opts.rated_only else STALL,
                       STALL*np.maximum(0.,1.-v*np.sign(req)/OMEGA))
        cap[5]=min(cap[5],.05 if k=='FR1' else .25)
        if rig is not None and hasattr(rig,"preload"):
            rig.preload(d,req,segment)
        d.ctrl[:]=np.clip(req,-cap,cap)
        sat+=(abs(req)>cap+1e-6)
        max_effort=np.maximum(max_effort,abs(d.ctrl))
        max_speed=np.maximum(max_speed,abs(v))
        max_error=np.maximum(max_error,abs(goal-q))
        over+=abs(d.ctrl)>RATED+1e-6
        if not s:
            min_margin=min(min_margin,float(np.minimum(q[:5]-limits[:,0],limits[:,1]-q[:5]).min()))
            who[l]=KEYS.index(k)+1 if k else 0
            log[l,:6]=q
            log[l,6:12]=d.ctrl
            log[l,12:18]=v
            bodies[l,:,:3]=d.xpos[ids]
            bodies[l,:,3:]=d.xquat[ids]
            tcp_id=catch.tool_ids[k] if k else catch.wrist
            log[l,18:21]=1000*d.xpos[tcp_id]-g.TCP*d.xmat[tcp_id,2::3]
        mj.mj_step2(m,d)
        if rig is not None and not s:rig.capture(t,m,d,catch)
        if not s and rig is not None and getattr(rig,"stop",None):
            issues.append(rig.stop)
            times=times[:l+1]
            bodies=bodies[:l+1]
            log=log[:l+1]
            who=who[:l+1]
            break
        if d.warning.number.any() or abs(d.time-(t-begin+dt))>1.e-5:
            raise RuntimeError(f'MuJoCo numerical instability at {t:.3f} s')
    info=dict(duration_s=round(float(times[-1]-begin),3),steps=i+1,dt=dt,mujoco=mj.__version__,
              tool_order=KEYS,phase_bias_deg=opts.phase_bias,dock_error_mm=opts.dock_error_mm,
              assist_Nm=opts.assistance,rated_only=opts.rated_only,
              min_margin_deg=round(float(np.degrees(min_margin)),4),
              max_torque_Nm=max_effort.round(5).tolist(),seconds_over_nominal=(over*dt).round(3).tolist(),
              saturation_s=(sat*dt).round(3).tolist(),max_rpm=(max_speed*30/pi).round(4).tolist(),
              max_error_deg=np.degrees(max_error).round(4).tolist(),
              exchanges=catch.events,errors=issues)
    return Run(plan,times,log[:,:6],log[:,6:12],log[:,12:18],log[:,18:21],bodies,who,info)

