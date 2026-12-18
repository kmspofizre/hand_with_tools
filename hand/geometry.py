"""Print identity, transforms in mm / degrees and analytical SO-101 IK."""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from math import atan2, cos, sin, acos, radians, degrees, hypot, pi, sqrt
from pathlib import Path

import numpy as np
from .mechanism import FACE_MM

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
PRINT = ASSETS / "print_E"
ARCHIVE_SHA = "81af7e36a8ba7a961ca176e8fa490ef867a06fb1c68e1bfb4bce9e817da4b8c9"
MANIFEST_SHA = "8af62629d033173fd45a2fbfe607e5cc84169a19b3ff46fe56e1feb34a51b175"
# Standalone early experiments. The E runner and viewer set their own dock poses.
DOCKS = {"PH1": 31., "FR1": 65.5, "HEX": 100.}
ARM_Z = 140.
DOCK_RADIUS = 350.  # pan axis to centre of plate 12
PAN_Y = -30.
TCP = 186.1
MOUNT = (-38.8353, PAN_Y, ARM_Z+2.4)
ZERO = (0.,0.,0.)
A = (121.,70.,13.1)
B = (121.,-95.,3.2)
TRAY = (245.,-10.,0.)
# Nominal seated head top and lower thread end relative to the table.
BOLTS = ((79.75,111.25,52.1), (162.25,28.75,52.1),
         (162.25,111.25,45.0), (79.75,28.75,45.0))
PARK = ((90.,157.,8.4), (114.,151.,8.4),
        (92.,-180.,43.), (132.,-180.,43.))
BRIDGES = ((62.,111.25,34.),(180.,28.75,34.))
REST = ((60.,149.,20.68),(70.,-168.,20.68))

@dataclass(frozen=True)
class Item:
    num: int
    path: Path
    quantity: int
    profile: str
    minimum: np.ndarray
    maximum: np.ndarray

def read_print(root=PRINT):
    manifest=root/"MANIFEST.csv"
    if hashlib.sha256(manifest.read_bytes()).hexdigest()!=MANIFEST_SHA:
        raise ValueError("Expected the original revision E manifest")
    items={}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows=csv.reader(stream, delimiter=";")
        next(rows)
        for tag,profile,file,count,x,y,z,_,_,digest in rows:
            path=root/"STL"/profile/file
            binary=path.read_bytes()
            if hashlib.sha256(binary).hexdigest()!=digest:
                raise ValueError(f"STL hash mismatch: {file}")
            faces=np.frombuffer(binary, dtype=np.dtype('3f4,(3,3)f4,u2'),offset=84)
            v=faces['f1'].reshape((-1,3))
            if len(faces)!=int.from_bytes(binary[80:84],"little"):
                raise ValueError(file)
            if not np.allclose(v.max(0)-v.min(0),[float(k.replace(',','.')) for k in (x,y,z)],atol=.003):
                raise ValueError(f"Dimensions: {file}")
            items[int(tag)]=Item(int(tag),path,int(count),profile,v.min(0),v.max(0))
    if set(items)!=set(range(1,69)) or sum(i.quantity for i in items.values())!=108:
        raise ValueError("Incomplete E kit")
    if set((root/"STL").rglob("*.stl"))!={i.path for i in items.values()}:
        raise ValueError("Non-manifest STL in print set")
    return items

def rz(deg):
    a=radians(deg)
    return np.array([[cos(a),-sin(a),0],[sin(a),cos(a),0],[0,0,1.]])

def rotation(rpy):
    x,y,z=map(radians,rpy)
    return rz(degrees(z)) @ np.array([[cos(y),0,sin(y)],[0,1,0],[-sin(y),0,cos(y)]]) @ np.array(
        [[1.,0,0],[0,cos(x),-sin(x)],[0,sin(x),cos(x)]])

def dock_origin(tool):
    # A 0.1778 mm lateral offset is inherent to the calibrated pan axis.
    return rz(DOCKS[tool]) @ [DOCK_RADIUS - 25.,-.1778,0.] + np.array([0.,PAN_Y,0.])

def dock_wrist(tool,dx=0.,dz=0.):
    return dock_origin(tool) + rz(DOCKS[tool]) @ [-7.-FACE_MM+dx,0.,100.+dz]

def ik(x,y,z,axis_deg=0.,*,horizontal=False):
    """Vertical TCP (axis_deg = yaw), or horizontal wrist (axis_deg = roll).
    2-link planar reduction using link origins in assets/so101/so101.xml.
    """
    y -= PAN_Y
    r=sqrt(x*x+y*y-.1778**2)
    q1=atan2(-.1778,r)-atan2(y,x)
    R=r-30.3992-(61.1 if horizontal else 0)
    Z=z-MOUNT[2]-116.6+(0 if horizontal else TCP+61.1)
    l1,l2=hypot(112.57,28),hypot(134.9,5.2)
    d=acos((R*R+Z*Z-l1*l1-l2*l2)/(2*l1*l2))
    alpha=atan2(112.57,28)
    q2=alpha-atan2(Z,R)-atan2(l2*sin(d),l1+l2*cos(d))
    q3=d-alpha+atan2(5.2,134.9)
    q4=(0. if horizontal else pi/2)-q2-q3
    q5=radians(axis_deg)+(0. if horizontal else q1)+atan2(2*.0172091*.706897,.706897**2-.0172091**2)
    return np.array([q1,q2,q3,q4,(q5+pi)%(2*pi)-pi])

def fr1():
    # Tool origin is the centre of wrist roll. Each jaw travels independently
    # along X, with a second instance rotated by 180 degrees about the axis.
    return [(i,(0,0,z-FACE_MM), (0,0,a) if i==20 else (a,0,0)) for i,z,a in
            [(8,-5,0),(9,-7,0),(10,-4.2,180),(17,-32.4,0),(18,-32.4,180),(20,-31,-60)]]

