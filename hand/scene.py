"""MuJoCo MJCF assembly. Original print meshes are transformed as rigid parts.
The full cycle prescribes grasp/lock states; see contact.py for a free lift.
"""
from __future__ import annotations
from collections import Counter
import math
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from . import bench_scene
from .geometry import (ASSETS, ARM_Z, DOCKS, MOUNT, TRAY, TCP, ZERO, FACE_MM, A, B,
                       read_print, rotation, rz, dock_origin, dock_wrist, fr1, PARK)
from .mechanism import master,driver,dock
from .program import GRILLE, LEFT, RIGHT, CASE, BAR, RACK_PARK

def numbers(a):
    return " ".join(f"{n:.12g}" for n in a)
def mm(x):
    return numbers(np.asarray(x)*.001)
def quat(r):
    q=np.zeros(4)
    mj.mju_mat2Quat(q,np.ascontiguousarray(r).reshape(9))
    return q
def col(c):
    return numbers([int(c[i:i+2],16)/255 for i in (0,2,4)]+[1])
def color(i):
    if i in (36,66,21,23,33):return "fba64b"
    if i in (17,18,62):return "26baa9"
    if i in (22,24,34,67):return "579def"
    if i in (8,9,10,19,20,63):return "b4cde0"
    if i in (61,68,64,12,11,13,14):return "536d85"
    if i in (4,5,39,58,59,65):return "283a4b"
    return "91a6b8"

def _docks(final, single):
    if single:
        if not final:
            raise ValueError("the single dock uses the final E layout")
        return {k:bench_scene.DOCKS["PH1"] for k in ("PH1","FR1")}
    return bench_scene.DOCKS if final else DOCKS


def build(*, final=False, single=False):
    docks = _docks(final, single)
    origin = bench_scene.origin if final else dock_origin
    parts=read_print()
    counts=Counter()
    root=ET.parse(ASSETS/'so101/so101.xml').getroot()
    root.set('model','SO101 Workshop E')
    root.find('compiler').attrib.update(meshdir="",inertiafromgeom="auto")
    root.find('option').set("timestep","0.002")
    vis=root.find('visual')
    ET.SubElement(vis,"global",offwidth="1280",offheight="800",fovy="36")
    ET.SubElement(vis,"quality",offsamples="2",shadowsize="1536",numslices="20")
    ET.SubElement(vis,"map",znear=".002",zfar="12",shadowscale="1.25")
    ET.SubElement(vis,"headlight",ambient=".46 .49 .54",diffuse=".44 .44 .44",specular=".15 .15 .15")
    ET.SubElement(root,"statistic",center=".1 .05 .2",extent="1")
    asset=root.find("asset")
    for x in asset.findall("mesh"):
        x.set("file",str(ASSETS/"so101/assets"/x.get("file")))
    for material in asset.findall("material"):
        material.set("rgba",col("232e40" if "sts32" in material.get("name") else "dee7ed"))
    for name,file in [(f"e{i}",p.path) for i,p in parts.items()]+[("sunon",ASSETS/"sunon.stl"),("jl92",ASSETS/"jl92.stl")]:
        ET.SubElement(asset,"mesh",name=name,file=str(file),scale=".001 .001 .001",inertia="shell")
    world=root.find('worldbody')
    world.find('body').set('pos',mm(MOUNT))
    wrist=world.find(".//body[@name='gripper']")
    for el in list(wrist):
        if el.tag not in ('inertial','joint'):wrist.remove(el)
    motor=ET.SubElement(wrist,'body',name="drive")
    ET.SubElement(motor,"inertial",pos="0 0 -.03",mass=".01",diaginertia=".000003 .000003 .000003")
    ET.SubElement(motor,'joint',name="tool_drive",type="hinge",axis="0 0 1",limited="false",**{"class":"sts3215"})
    last=root.find("actuator/position[@name='gripper']")
    last.attrib.update(name="tool_drive",joint="tool_drive",ctrllimited="false")
    del last.attrib['ctrlrange']
    # Preserve the first five axes, replace the original fixed gripper and its jaw.
    for el in list(world.iter('geom')):
        if el.get('class')=='collision':el.set("group","3")
    def geom(body,name,xyz=ZERO,rpy=ZERO,c='a0b8d0',group=1,**kw):
        return ET.SubElement(body,'geom',name=name,group=str(group),rgba=col(c),
                      pos=mm(xyz),quat=numbers(quat(rotation(rpy))),contype="0",conaffinity="0",mass="0",**kw)
    def mesh(body,name,p,group=1):
        i,x,r=p
        if group!=4:counts[i]+=1
        return geom(body,name,x,r,color(i),group,type='mesh',mesh=f'e{i}')
    def box(name,xyz,size,c,body=world):
        return geom(body,name,xyz,c=c,type="box",size=mm(np.array(size)/2))
    def cyl(body,name,xyz,r,h,c):
        return geom(body,name,xyz,c=c,type="cylinder",size=mm([r,h/2]))
    def movable(name):
        return ET.SubElement(world,"body",name=name,mocap="true")
    ET.SubElement(world,'light',pos=".36 -.42 1.24",dir="-.18 .25 -1",directional="true",diffuse=".58 .55 .52",specular=".25 .25 .25")
    ET.SubElement(world,'light',pos="-.45 .24 .83",dir=".65 -.35 -1",directional="true",diffuse=".29 .34 .38",castshadow="false")
    # Table, reference plinths and non-printed hardware are deliberately separate.
    ET.SubElement(asset,'texture',name='grid',type='2d',builtin='checker',width='256',height='256',
                  rgb1='.109 .149 .2',rgb2='.118 .16 .21')
    ET.SubElement(asset,'material',name='desk',texture='grid',texrepeat='10 10',texuniform='true',specular='.10')
    ET.SubElement(world,'geom',name='bench',type='plane',size='0 0 .025',material='desk',group="0",contype='0',conaffinity='0')
    if final:
        world.find("geom[@name='bench']").set("pos", mm((0, 0, -18)))
        bench_scene.board(box)
    else:
        box("pedestal",(-38,-30,ARM_Z/2),(140,140,ARM_Z),"34495d")
        box("datum",(-38,-30,ARM_Z+1.2),(103,129,2.4),"28c8b3")
    for k,item in enumerate(master()):
        mesh(motor if item[0]==5 else wrist,f"master_{k}",item)
    for key,deg in docks.items():
        shared = single and key == "FR1"
        anchor=ET.SubElement(world,"body",name=f"dock_{key}",pos=mm(origin("PH1" if shared else key)),quat=numbers(quat(rz(deg))))
        if final and not shared:
            box("riser_" + key, (25, 0, -70), (120, 160, 140), "d1a26d", anchor)
        for k,it in enumerate(dock(key)):
            # One wall, frame, pair of pads and riser. Two alternative pairs
            # of supporting columns are shown at different times.
            if not shared or it[0] in (37,38):
                mesh(anchor,f"dock_{key}_{k}",it)
        housing=movable(key)
        shaft=movable(key+"_shaft")
        for i,p in enumerate(fr1() if key=="FR1" else driver(key)):
            mesh(shaft if p[0] in (9,10,20,46,47,45) else housing,key+"_"+str(i),p)
        if key=="FR1":
            for j in ('plus','minus'):
                b=movable(j)
                mesh(b,j+"_jaw",(19,(0,0,-FACE_MM-24.6),(180,0,0)))
                mesh(b,j+"_finger",(67,(0,-9,-FACE_MM),(-90,0,0)))
        else:
            cyl(shaft,key+"_socket",(0,0,-FACE_MM-80),4.8,35,"718ca5")
            tip_diameter = (4.5 if key == "PH1" else 2.5 / math.cos(math.pi/6)) if final else 2.5
            cyl(shaft,key+"_bit",(0,0,-176.5),3.67 if final else 2.9,12,"9eaabb")
            cyl(shaft,key+"_tip",(0,0,-184.3),tip_diameter/2,3.6,"dde3ed")
    mesh(world,"nest",(61,(A[0],A[1],5),ZERO))
    for j in range(4):
        mesh(world,f"foot{j}",(65,(A[0]+(-53,53)[j//2],A[1]+(-53,53)[j%2],0),ZERO))
    mesh(world,"return",(68,(*B[:2],0),ZERO))
    mesh(world,"tray",(64,bench_scene.TRAY if final else TRAY,ZERO))
    rack=movable('cassette')
    mesh(rack,'caddy',(62,ZERO,ZERO))
    fan_body=movable('fan_body')
    geom(fan_body,'fan',c='1c2938',type='mesh',mesh='sunon')
    cyl(fan_body,'cap',(0,0,28.6),13.3,1,"697e91")
    mesh(movable("beam"),'bar',(66,(0,-6,24),(-90,0,0)))
    cover=movable("cover")
    if final:
        bench_scene.hardware(asset, fan_body, cover, geom)
    geom(cover,'grille',(0,0,48.8),(180,0,0),c="d4e0ea",type='mesh',mesh='jl92')
    for j in (0,1):
        mesh(movable(f'bridge{j}'),f'bridge{j}_body',(63,(59,-5.15,-26),(-90,0,0)))
    for i,point in enumerate(PARK):
        o=movable(f'bolt{i}')
        h,l=(2.4,6.) if i<2 else (3.,40.)
        head_r = (2.85 if final else 3.) if i<2 else 2.75
        cyl(o,f'head{i}',(0,0,-h/2),head_r,h,'fab355' if i<2 else '4aa9ff')
        cyl(o,f'screw{i}',(0,0,-h-l/2),1.5,l,'b2becd')
        if i<2:
            for j in (0,1):
                box(f'cross{i}_{j}',(0,0,.03),[3.8,.7,.13] if not j else [.7,3.8,.13],"2e3745",o)
        else:cyl(o,f'recess{i}',(0,0,.05),1.27,.12,'2e3745')
        if final:
            continue
        # Group 5 is only shown in the optional passive fork experiment.
        for sign in (-1,1):
            geom(world,f'fork_{i}_{sign}',(point[0]+1.,point[1]+sign*3.55,point[2]+.95),
                 c='e98737',group=5,type='box',size=mm([3.,1.45,.6]))
            geom(world,f'fork_post_{i}_{sign}',(point[0]+3.7,point[1]+sign*4.5,point[2]/2),
                 c='ba6835',group=5,type='box',size=mm([.7,.45,point[2]/2+.2]))
        # Separate non-printed storage reference block with an implied bore.
        if i>=2:
            for j,(dx,dy,w,h0) in enumerate([(5,0,5,15),(-5,0,5,15),(0,5,5,5),(0,-5,5,5)]):
                box(f'screw_seat{i}_{j}',(point[0]+dx,point[1]+dy,19.5),(w,h0,39),'63849a')
    # Pack a separate shelf for all 108 instances, including the 22 spare pieces.
    # Group 4 is shown alone from an independent camera, and has no collisions.
    x=y=row=0
    packed=[]
    for i,p in parts.items():
        w,h,_=p.maximum-p.minimum
        for copy in range(p.quantity):
            if x+w>820:x=0;y+=row+12;row=0
            packed.append((i,copy,x,y))
            x+=w+12
            row=max(row,h)
    for i,j,x,y0 in packed:
        pos=np.asarray([x-410.,(y+row)/2-y0,0.])-parts[i].minimum
        mesh(world,f"stock_{i}_{j}",(i,pos,ZERO),4)
    if sum(counts.values())!=(57 if single else 86) or any(counts[i]>p.quantity for i,p in parts.items()):
        raise ValueError(f"Incorrect part selection: {counts}")
    return root,counts

class Bench:
    def __init__(self, *, final=False, single=False):
        self.single = single
        self.final = final
        self.docks = _docks(final, single)
        root,self.used=build(final=final, single=single)
        self.xml=ET.tostring(root,encoding="unicode")
        self.m=mj.MjModel.from_xml_string(self.xml)
        self.d=mj.MjData(self.m)
        self.ids={self.m.body(i).name:int(self.m.body_mocapid[i])
                  for i in range(self.m.nbody) if self.m.body_mocapid[i]>=0}
        self.tcp=np.zeros(3)
        self.limits=self.m.jnt_range[:5].copy()
        if single:
            self.variants = {}
            for key in self.docks:
                bodies = [key,key+"_shaft"] + (["plus","minus"] if key=="FR1" else [])
                self.variants[key] = [i for i in range(self.m.ngeom)
                    if self.m.body(self.m.geom_bodyid[i]).name in bodies or
                    self.m.geom(i).name in (f"dock_{key}_4",f"dock_{key}_5")]

    def apply(self,p):
        d,m=self.d,self.m
        measured=getattr(p,'poses',{})
        if self.single:
            visible = "FR1" if p.demo=="combo" and not p.post_swap else "PH1"
            for key, ids in self.variants.items():
                m.geom_rgba[ids,3] = float(key==visible)
        d.qpos[:5]=p.q
        d.qpos[5]=p.drive
        d.ctrl[:]=d.qpos
        if np.any((p.q<self.limits[:,0])|(p.q>self.limits[:,1])):
            raise ValueError("Joint limit")
        mj.mj_kinematics(m,d)
        w=d.body('gripper')
        wrist=w.xpos*1000
        rot=w.xmat.reshape(3,3).copy()
        self.tcp=wrist-rot[:,2]*(TCP if p.tool else FACE_MM)
        def place(label,xyz,r=np.eye(3)):
            xyz,r=measured.get(label,(xyz,r))
            i=self.ids[label]
            d.mocap_pos[i]=np.asarray(xyz)*.001
            d.mocap_quat[i]=quat(r)
        for name,angle in self.docks.items():
            active=p.tool==name
            if name in measured:
                x, r = measured[name]
            elif active:
                x, r = wrist, rot @ rz(-p.counter_roll)
            else:
                r = rotation((0,-90,angle))
                x = (bench_scene.origin(name) + rz(angle) @ [-7.-FACE_MM,0.,100.]
                     if self.final else dock_wrist(name))
            place(name,x,r)
            s=p.fingers if active or (self.final and name == "FR1") else RACK_PARK
            phase=-math.degrees((s-RACK_PARK)/10) if name=="FR1" else (math.degrees(p.phase+p.counter_roll*math.pi/180) if active else 0.)
            place(name+"_shaft",x,r@rz(phase))
            if name=="FR1":
                for j,u in [('plus',r),('minus',r@rz(180))]:place(j,x+u[:,0]*s,u)
        place("cassette",p.items[CASE])
        place("fan_body",p.items[CASE])
        place("beam",p.items[BAR])
        place("cover",p.items[GRILLE])
        for i in (0,1):place(f"bridge{i}",p.items[LEFT+i],rz(180*i))
        for i in range(4):place(f"bolt{i}",p.items[i])
        mj.mj_forward(m,d)
        return self.tcp

