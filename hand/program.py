"""Reference trajectory with separate operation intervals for the physical plant.
Items are targets for the preview only. Shaft commands are continuous in radians.
"""
from bisect import bisect_right
from dataclasses import dataclass
from math import degrees, radians, pi
import csv
import numpy as np
from .geometry import (A, B, DOCKS, ASSETS, BOLTS, PARK, BRIDGES, REST, TRAY,
                       ik, dock_wrist)
from .toolchanger import DockSession

# Frame indices for objects. Heights of screws refer to the top of their heads.
GRILLE, LEFT, RIGHT, CASE, BAR = range(4,9)
HOME=(155.,-24.,115.)
RACK_PARK=10.6
INITIAL=np.array([*BOLTS, (121,70,48.8), *BRIDGES, A, (121,-95,16)],float)
TURN_MM=.5
# Nominal travel through the captive nuts, not total shank length.
THREADS=(7,7,20,20)
SECONDS_PER_TURN=3.0  # smoothstep peaks at 30 rpm

@dataclass
class Pose:
    q: np.ndarray
    items: np.ndarray
    tool: str | None
    fingers: float
    phase: float
    counter_roll: float
    cap: int
    tcp: tuple | None = None

    @property
    def drive(self):
        return self.phase-(self.fingers-RACK_PARK)/10 if self.tool=="FR1" else self.phase

def at(point,z): return (*point[:2],z)

def horizontal(tool,dx,dz,roll=0):
    return ik(*dock_wrist(tool,dx,dz),roll,horizontal=True)

def swing(azimuth):
    q=horizontal("FR1",-40,90)
    q[0]=-radians(azimuth)
    return q

# Commands for one operation. Action coordinates are reversed on assembly,
# including the approach, following the same pitch and axial path.
def bolt(i, fork=False, *, shelf=False):
    x,y,z=BOLTS[i]
    p=PARK[i]
    turns=THREADS[i]
    top=z+turns*TURN_MM
    lift=88. if i==3 else 103.
    finish=2*pi*turns
    def step(loc,d=1,spin=0,held=False):
        return (d,loc,0,RACK_PARK,spin,{i:loc} if held else {})
    yield step((x,y,lift))
    yield step((x,y,z),.85)
    yield step((x,y,top),turns*SECONDS_PER_TURN,finish,True)
    yield step((x,y,lift),.9,finish,True)
    if i==3:
        yield step((121.,y,lift),.7,finish,True)
    yield step((121.,y,105.),.7,finish,True)
    # Real slots open on +Y. The old diagnostic fork opened on -X.
    entry=(p[0],p[1]+8.,p[2]) if shelf else (p[0]-8.,*p[1:]) if fork else p
    yield step(at(entry,105.),2.,finish,True)
    yield step(entry,1.3,finish,True)
    if fork or shelf:
        yield step(p,.9,finish,True)
    yield step(at(p,92.),.95,finish)
    # Index the unloaded drive by its periodic phase before the next approach.

def grip_item(i, central=False, *, boss=False):
    grille=i==GRILLE
    a=INITIAL[i]
    b=(*TRAY[:2],4.8) if grille else REST[i-LEFT]
    offset=np.array([-41.25,-41.25,-1] if grille else [0,0,0])
    op,cl=(7.8,5.6) if grille else (8.,6.6)
    yaw=-45 if grille else 90
    if grille and central:
        offset=np.array([0.,0.,3.6] if boss else [7.778,-7.778,.85])
        op,cl=(8.,4.18) if boss else (5.,2.29)
        yaw=45
    def step(obj,s,held=False,dt=.8):
        return (dt,np.array(obj)+offset,yaw,s,0,{i:obj} if held else {})
    yield step(at(a,81),op,dt=1.2)
    if not grille:yield step(at(a,75),op)
    yield step(a,op)
    yield step(a,cl,dt=.4)
    if not grille:yield step(at(a,75),cl,True)
    yield step(at(a,81),cl,True)
    yield step(at(b,81),cl,True,1.65)
    yield step(b,cl,True,1.35)
    yield step(b,op,dt=.45)
    yield step(at(b,81),op,dt=1.1)

def transfer():
    with (ASSETS/"poses.csv").open(encoding="utf-8-sig") as src:
        c=csv.reader(src,delimiter=";")
        next(c)
        pts=[tuple(float(f.replace(',','.')) for f in r[2:5]) for r in c if r[0]=="Перенос"]
    if len(pts)!=14:raise ValueError("Expected 14 revision E transfer waypoints")
    # Tool tip Z relative to bearing surface: 15.8. The cassette sits on A
    # until both hooks are carrying the bar at 37 above the cassette floor.
    for i,pt in enumerate(pts):
        sec=[1.15,.65,.38,1.35,2.4,.86,.92,.62,1.,2.55,1.18,.68,.39,.9][i]
        opened=i<2 or i==13
        bar=INITIAL[BAR] if i<2 else (121.,-95.,34.7) if i>=11 else at(pt,pt[2]-15.8)
        case=A if i<8 else B if i>=10 else at(pt,pt[2]-52.8)
        yield sec,pt,0,(17. if opened else 10.6),0,{CASE:case,BAR:bar}
        if i in (1,12):
            yield .48,pt,0,(10.6 if i==1 else 17.),0,{}

class Program:
    def __init__(self, *, central=False, fork=False, final=False, single=None):
        self.final=final
        self.spin_ramp=0.
        if final:
            central=True
            if fork:raise ValueError("The E shelf replaces the diagnostic fork")
        self.fork=fork
        self.central=central
        self.stages=[]
        self.times=[0.]
        self.frames=[Pose(ik(*HOME), INITIAL.copy(),None,RACK_PARK,0.,0.,0,(*HOME,0))]
        self.swaps=DockSession()
        self.events=[]
        self.intervals=[]
        self.turn_offset=0.
        self.handover_s=None
        if single is not None:
            if not final or single not in ("ph1","combo"):
                raise ValueError("one dock needs the E shelf and a valid scenario")
            self._one_dock(single)
            self.duration=self.times[-1]
            return
        self.exchange("PH1")
        self.job("Винты решётки", bolt(0,fork,shelf=final),bolt(1,fork,shelf=final))
        self.exchange("FR1")
        self.job("Снять решётку", grip_item(GRILLE,central,boss=final))
        self.job("Снять опоры", grip_item(LEFT),grip_item(RIGHT))
        self.exchange("HEX")
        self.job("Винты вентилятора", bolt(2,fork,shelf=final),bolt(3,fork,shelf=final))
        self.exchange("FR1")
        self.job("Перенос А → Б", transfer())
        self.stage("Вентилятор снят")
        self.push(1.3,self.frames[-1])
        self.job("Возврат Б → А", transfer(), reverse=True)
        self.exchange("HEX")
        self.job("Закрепить вентилятор",bolt(2,fork,shelf=final),bolt(3,fork,shelf=final),reverse=True)
        self.exchange("FR1")
        self.job("Установить опоры",grip_item(LEFT),grip_item(RIGHT),reverse=True)
        self.job("Вернуть решётку",grip_item(GRILLE,central,boss=final),reverse=True)
        self.exchange("PH1")
        self.job("Закрепить решётку",bolt(0,fork,shelf=final),bolt(1,fork,shelf=final),reverse=True)
        self.exchange(None)
        self.duration=self.times[-1]

    def _one_dock(self, demo):
        # Both demos start with the fan, HEX screws and two bridges installed.
        self.frames[0].items[:2]=PARK[:2]
        if demo=="combo":
            self.frames[0].items[GRILLE]=(*TRAY[:2],4.8)
            self.exchange("FR1")
            self.job("Уложить решётку", grip_item(GRILLE,central=True,boss=True),reverse=True)
            self.exchange(None)
            self.stage("Сменить инструмент и опоры дока")
            self.push(1., self.frames[-1])
            self.handover_s=self.times[-1]
            self.push(1., self.frames[-1])
        self.exchange("PH1")
        for i in (1,0):
            self.job(f"Вкрутить винт {i+1}",bolt(i,shelf=True),reverse=True)
        self.exchange(None)

    def stage(self,title):
        self.stages.append(dict(name=title,start=self.times[-1]))

    def push(self,dt,pose):
        if dt<=1e-8:return
        self.times.append(self.times[-1]+dt)
        self.frames.append(pose)

    def joints(self,q,dt=1.,tcp=None):
        prev=self.frames[-1]
        self.push(dt,Pose(q,prev.items,prev.tool,RACK_PARK,self.turn_offset,0,prev.cap,tcp))

    def exchange(self,tool):
        current=self.swaps.active
        self.stage(" → ".join(x for x in [current,tool] if x) if current and tool else
                   f"Взять {tool}" if tool else f"Вернуть {current} в док")
        self.joints(swing(0 if self.final else -28),2.75)
        for key,pick in [(current,False),(tool,True)]:
            if key is None:continue
            if pick:
                self.joints(swing(DOCKS[key]),2.15)
                self.joints(horizontal(key,-40,80),.35)
            else:
                self.joints(swing(DOCKS[key]),2.15)
                self.joints(horizontal(key,0,90),1.)
                self.joints(horizontal(key,0,35),1.05)
            oldcap=self.swaps.cap_raw
            path=(self.swaps.pick if pick else self.swaps.drop)(key)
            begin=self.times[-1]
            prev=path[0]
            for s in path[1:]:
                q=horizontal(key,s.dx,s.dz,s.roll)
                if s.locked != prev.locked:
                    self.events.append((self.times[-1]+s.t-prev.t,key,s.locked))
                # Co-rotate the coupling blade while the socket is in the
                # keyway. Limit the FR1 search to the available clearance.
                blade = s.blade
                if s.dx >= -12. and s.dz < 1.:
                    search = max(-.8, min(0., s.blade+45.)) if key=="FR1" and pick else 0.
                    u = min(1., (12.+s.dx)/7.)
                    blade += u*u*(3-2*u)*(-s.roll+search-blade)
                angle=self.turn_offset+radians(blade)
                cap=(self.swaps.cap_raw if pick else oldcap) if s.locked else 0
                self.push(s.t-prev.t,Pose(q,self.frames[-1].items,key if s.locked else None,
                            RACK_PARK,angle,s.roll if s.locked else 0.,cap))
                prev=s
            self.intervals.append(("pick" if pick else "drop",key,begin,self.times[-1]))
            self.joints(swing(DOCKS[key]),.7)
        self.joints(swing(0 if self.final else -28),2.15)
        self.joints(ik(*HOME),2.75,(*HOME,0))

    def job(self,title,*ops,reverse=False):
        self.stage(title)
        for op in (ops[::-1] if reverse else ops):
            # Restore absolute screw rotation only inside this operation.
            begin=self.times[-1]
            snapshot=self.frames[-1].items.copy()
            op=list(op)
            if reverse:
                for *_,moved in op:
                    for n in moved:snapshot[n]=INITIAL[n]
            actions=[]
            for dt,p,yaw,s,angle,moved in op:
                for n,x in moved.items():snapshot[n]=x
                actions.append((dt,p,yaw,s,angle,snapshot.copy()))
            if reverse:
                # The source of a reversed motion is its *finished* object state.
                original=actions
                dts=[row[0] for row in original]
                actions=[(dts[k+1] if k+1<len(original) else 1.15,*original[k][1:])
                         for k in range(len(original)-1,-1,-1)]
                offset=actions[0][4]
                actions=[(dt,p,yaw,s,angle-offset,items) for dt,p,yaw,s,angle,items in actions]
            prev=self.frames[-1]
            item=min(i for *_,moved in op for i in moved)
            for dt,p,yaw,s,angle,items in actions:
                tcp=(*p,yaw)
                self.push(dt,Pose(ik(*tcp),items,prev.tool,s,self.turn_offset+angle,0.,prev.cap,tcp))
            end=self.frames[-1]
            self.turn_offset = end.phase
            if abs(end.phase/(2*pi)-round(end.phase/(2*pi)))>1e-6:
                raise ValueError("shaft index")
            self.push(1.25,Pose(ik(*HOME),end.items,end.tool,RACK_PARK,end.phase,0.,end.cap,(*HOME,0)))
            self.intervals.append(("install" if reverse else "remove",item,begin,self.times[-1]))

    def index(self,t):
        return max(0,bisect_right([x["start"] for x in self.stages],t)-1)

    def sample(self,t):
        j=bisect_right(self.times,t)
        if j==0 or j>=len(self.frames):return self.frames[0 if not j else -1]
        a,b=self.frames[j-1:j+1]
        dt=self.times[j]-self.times[j-1]
        f=(t-self.times[j-1])/dt
        ramp=self.spin_ramp
        if ramp and abs(b.phase-a.phase)>12:
            tt=t-self.times[j-1]
            v=1./(dt-ramp)
            if tt<ramp:f=v*tt*tt/(2*ramp)
            elif tt>dt-ramp:f=1.-v*(dt-tt)*(dt-tt)/(2*ramp)
            else:f=v*(tt-ramp*.5)
        elif dt>.03:f=f*f*(3-2*f)
        def mix(a,b):return a+(b-a)*f
        tcp=None
        if a.tcp is not None and b.tcp is not None:
            tcp=tuple(mix(np.array(a.tcp),np.array(b.tcp)))
            q=ik(*tcp)
        else:q=mix(a.q,b.q)
        return Pose(q,mix(a.items,b.items),a.tool,mix(a.fingers,b.fingers),
                    mix(a.phase,b.phase),mix(a.counter_roll,b.counter_roll),a.cap,tcp)

