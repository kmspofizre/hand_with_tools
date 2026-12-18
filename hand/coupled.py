"""Two-way force test: Q1–Q6, three tools, moving jaw slides, loose bar,
cassette and fan share one MuJoCo solver while FR1 is picked, used and returned.
Starts after loosening all four screws. Does not assume the previous jobs passed.
"""
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from . import geometry as g, handling
from .scene import numbers
from .plant import Options, simulate
from .program import Program

def patch_geom(el):
    if el.get('type')=='mesh':
        return
    el.attrib.update(solref='.0042 1',solimp='.985 .999 .0001',friction='.35 .001 .0001',
                     condim='3')

class LiftRig:
    def add(self,root):
        from .handling import _transfer_model
        local=_transfer_model(as_xml=True).find('worldbody')
        w=root.find('worldbody')
        fr=w.find("body[@name='FR1']")
        inertial=fr.find('inertial')
        # Original 129 g includes two 23.1 g slide/TPU pad assemblies.
        inertial.set('mass','.0828')
        inertial.set('pos','0 0 -.0881')
        for child in list(local):
            if child.get('name')=='FR1':
                for jaw in child.findall('body'):
                    angle=jaw.attrib.pop('euler', '0 0 0')
                    if float(angle.split()[-1]):
                        jaw.set('quat','0 0 0 1')
                    jaw.set('pos',f'0 0 {-g.TCP*.001}')
                    name=jaw.get('name')
                    for geom in jaw.findall('geom'):
                        if geom.get('type')=='mesh':jaw.remove(geom)
                        else:patch_geom(geom)
                    # Reference q=0 at the park aperture. Mechanical transmission
                    # has 10 mm of travel per radian. Couple only when engaged.
                    jaw.set('pos',f'{.0106 if name=="right" else -.0106} 0 {-g.TCP*.001}')
                    jaw.find('joint').attrib.update(name=name,range='-.00915 .0104',
                                                    damping='1.5',frictionloss='0')
                    fr.append(jaw)
                    for locked in (True,False):
                        attr=dict(name=('gear' if locked else 'rest')+name,
                                joint1=name,active='false' if locked else 'true',
                                solimp='.999 .9999 .0001',solref='.0042 1')
                        if locked:attr.update(joint2='tool_drive',polycoef='0 -.01 0 0 0')
                        ET.SubElement(root.find('equality'),'joint',**attr)
                continue
            if child.get('type')=='mesh': continue
            x=np.fromstring(child.get('pos','0 0 0'),sep=' ')
            child.set('pos',numbers(x+np.array(g.A)*.001))
            if child.tag=='geom':patch_geom(child)
            for geom in child.findall('geom'):
                if geom.get('type')=='mesh':child.remove(geom)
                else:patch_geom(geom)
            w.append(child)
        # Contact tests use direct reduced surfaces; reference meshes remain
        # unchanged and rendered separately in the viewer.
        root.find("option").set("impratio","10")

    def initialize(self,m,d,catch):
        self.m=m
        self.ids=[m.body(k).id for k in ('bar','cassette','fan')]
        self.gears=[m.eq('gear'+k).id for k in ('right','left')]
        self.rest=[m.eq('rest'+k).id for k in ('right','left')]
        self.jaws=[m.joint(k).qposadr[0] for k in ('right','left')]
        self.pairs=[frozenset((m.geom(key+k).id,m.geom(tgt).id))
                    for key,tgt in [('toe_','head'),('hook_','beam')] for k in ('right','left')]
        self.samples=[]
        self.engaged=False
        self.forces=np.zeros(6)

    def before(self,t,d,catch,seg):
        active=catch.active=='FR1' and not catch.seated
        if bool(active)!=self.engaged:
            phase=np.rint(d.qpos[5]/(2*np.pi))*2*np.pi
            self.m.eq_data[self.gears,0]=phase*.01
            d.eq_active[self.gears]=active
            d.eq_active[self.rest]=not active
            self.engaged=bool(active)

    def capture(self,t,m,d,catch):
        points=d.xpos[self.ids]*1000.
        support=np.zeros(4)
        if -65<points[1,1]<40:
            for j,c in enumerate(d.contact):
                key=frozenset(c.geom)
                if key in self.pairs:
                    mj.mj_contactForce(m,d,j,self.forces)
                    support[self.pairs.index(key)]+=self.forces[0]
        self.samples.append([t,*points.ravel(),*support,
            np.min(d.xmat[self.ids,8]),*d.qpos[self.jaws]*1000+10.6])

    def result(self,mid):
        a=np.array(self.samples)
        crossings=[]
        for mask in (a[:,0]<mid,a[:,0]>mid):
            span=a[mask&(a[:,5]>-65)&(a[:,5]<40)]
            crossings.append(float(np.mean((span[:,10:14]>.18).all(axis=1)&(span[:,6]>28))) if len(span) else 0.)
        point=a[np.abs(a[:,0]-mid).argmin()]
        expect=np.array([*g.B[:2],16.,*g.A,*g.A[:2],g.A[2]+3.9])
        parked=np.array([*g.B[:2],g.B[2]+31.5,*g.B,*g.B[:2],g.B[2]+3.9])
        end=np.abs(a[-1,1:10]-expect).reshape(3,3)
        b=np.abs(point[1:10]-parked).reshape(3,3)
        tilt=np.degrees(np.arccos(np.clip(a[:,14].min(),-1,1)))
        checks=dict(both_crossings=min(crossings)>.9, released_B=b.max()<.6,
                    returned_A=end.max()<.5, level=tilt<3.)
        return dict(ok=bool(all(checks.values())),checks={k:bool(v) for k,v in checks.items()},
            supported_fractions=np.round(crossings,4).tolist(),lift_mm=float(a[:,6].max()-g.A[2]),
            max_tilt_deg=float(tilt),errors_B_mm=b.round(4).tolist(),errors_A_mm=end.round(4).tolist())

def trial(plan=None,opts=Options()):
    plan=plan or Program()
    i=next(i for i,v in enumerate(plan.intervals) if v[:2]==('remove',7))
    begin=plan.intervals[i-1][2]
    end=plan.intervals[i+2][3]
    rig=LiftRig()
    run=simulate(plan,opts,begin=begin,until=end,rig=rig)
    report=rig.result((plan.intervals[i][3]+plan.intervals[i+1][2])/2)
    report['plant']=run.info
    if run.info['errors']:report['ok']=False
    return report,run,np.array(rig.samples)

