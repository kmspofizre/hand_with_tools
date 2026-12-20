"""One seekable simulation shared by the browser and the ROS node."""
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import mujoco as mj
import numpy as np

from . import contact
from .program import Program
from . import replay
from .scene import Bench

CAMERAS = {
    # target (m), distance (m), azimuth, elevation
    "overview": ((.090,-.008,.103),1.25,165,-37),
    "work": ((.146,.006,.064),.580,149,-54),
    "docks": ((.012,-.025,.220),1.08,180,-29),
    "detail": ((0,0,0),.315,139,-33),
    "inventory": ((.0,0,.020),1.32,90,-88),
}

def finite(v):
    v=float(v)
    if not np.isfinite(v):raise ValueError("finite value required")
    return v

class Player:
    def __init__(self):
        self.lock=threading.RLock()
        self.trials = {k:replay.LABELS[k] for k in replay.available()}
        if not self.trials:
            raise RuntimeError('No complete replay; inspect report.json and rerun the simulation.')
        self.mode=next(iter(self.trials))
        self.plan=self.new_plan(self.mode)
        self.single=self.mode in replay.ONE_DOCK
        self.cameras=CAMERAS.copy()
        if self.single:
            self.scene=Bench(final=True, single=True)
            self.cameras['docks']=((-.063,.212,.211),.56,155,-24)
            # The separate fan lift test belongs to the three-dock experiment.
            self.report=None
        else:
            self.scene=Bench(final=self.mode in replay.FINAL)
            self.report=contact.run()
            if not self.report['ok']:raise RuntimeError(self.report)
        self.ros=False
        self.t=0.
        self.speed=1.
        self.playing=False
        self.view='overview'
        self.distance,self.az,self.el=self.cameras[self.view][1:]
        self.last=time.monotonic()
        self.renderer=None
        self.worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix="offscreen")
        self.last_key=None

    @staticmethod
    def new_plan(value):
        return Program(central=True) if value=="plan" else replay.Replay(value)

    @property
    def handover_s(self):
        return getattr(self.plan, 'handover_s', None)

    @property
    def awaiting_swap(self):
        return self.handover_s is not None and self.t == self.handover_s

    def seek(self, target):
        """Stop on the FR1 side of the swap, even on a seek or a slow frame."""
        gate = self.handover_s
        target = min(self.plan.duration, max(0., target))
        if gate is not None and (self.t <= gate <= target or target == gate):
            target = gate
            self.playing = False
        self.t = target

    def advance(self):
        now=time.monotonic()
        if self.playing:
            self.seek(self.t+(now-self.last)*self.speed)
            if self.t>=self.plan.duration:self.playing=False
        self.last=now

    def command(self,msg):
        if not isinstance(msg,dict):raise ValueError("expected object")
        a=msg["action"]; v=msg.get("value")
        with self.lock:
            self.advance()
            if a=="play":
                if self.t>=self.plan.duration:self.t=0
                self.playing=not self.awaiting_swap
            elif a=="confirm_swap":
                if self.awaiting_swap:
                    # The exact boundary still shows FR1. Cross only on explicit
                    # confirmation. Rewinding re-arms the boundary automatically.
                    self.t=float(np.nextafter(self.handover_s, np.inf))
                    self.playing=True
            elif a=="trial" and v in self.trials:
                self.plan=self.new_plan(v)
                self.mode=v
                self.t=0.
                self.playing=False
                self.last_key=None
            elif a=="pause":self.playing=False
            elif a=="reset":self.t=0.;self.playing=False
            elif a=="seek":self.seek(finite(v))
            elif a=="speed" and v in (.5,1,2,4,8,16):self.speed=float(v)
            elif a=="view" and v in self.cameras:
                self.view=v
                self.distance,self.az,self.el=self.cameras[v][1:]
            elif a=="orbit":
                dx,dy=finite(msg["dx"]),finite(msg["dy"])
                self.az=(self.az+dx)%360
                self.el=min(-2.,max(-89.5,self.el+dy))
            elif a=="zoom":self.distance=min(3.,max(.08,self.distance*finite(v)))
            else:raise ValueError("invalid action or value")
            return self.state()

    def state(self):
        with self.lock:
            self.advance()
            a=self.plan.sample(self.t)
            tcp=self.scene.apply(a)
            return dict(time=self.t,duration=self.plan.duration,playing=self.playing,speed=self.speed,
                        stage=self.plan.index(self.t),stages=self.plan.stages,tool=a.tool,
                        joints=np.rad2deg(self.scene.d.qpos).round(4).tolist(),tcp=tcp.round(3).tolist(),
                        ros=self.ros,view=self.view,cap_raw=a.cap,trial=self.mode,
                        single_dock=self.single,handover_s=self.handover_s,
                        awaiting_swap=self.awaiting_swap,post_swap=getattr(a,'post_swap',False),
                        trials=self.trials, source=getattr(self.plan,'source','plan'),
                        torque=round(abs(float(a.torque[1])),3) if hasattr(a,"torque") else None,
                        note=getattr(self.plan,"note","План без проверки контактов"),
                        passed=getattr(self.plan,"result",{}).get("ok"),
                        contact=None if self.report is None else dict(lift_mm=self.report['trial']['fan_hold_min_mm'],
                                     open_mm=self.report['open_fingers']['fan_hold_max_mm']))

    def _render(self):
        from PIL import Image

        # The OpenGL context belongs to a single thread, including destruction.
        if self.renderer is None:
            self.renderer=mj.Renderer(self.scene.m,height=600,width=960,max_geom=600)
        with self.lock:
            self.advance()
            key=(self.mode,self.t,self.view,self.az,self.el,self.distance)
            if key==self.last_key:return self.last_jpg
            tcp=self.scene.apply(self.plan.sample(self.t))
            cam=mj.MjvCamera()
            cam.type=mj.mjtCamera.mjCAMERA_FREE
            cam.lookat[:]=tcp*.001+[0,0,.037] if self.view=='detail' else self.cameras[self.view][0]
            cam.azimuth,cam.elevation,cam.distance=self.az,self.el,self.distance
            options=mj.MjvOption()
            options.geomgroup[:]=[1,0,0,0,1,0] if self.view=='inventory' else [1,1,1,0,0,int(self.mode=='fork')]
            self.renderer.update_scene(self.scene.d,camera=cam,scene_option=options)
        rgb=self.renderer.render()
        buf=io.BytesIO()
        Image.fromarray(rgb).save(buf,"JPEG",quality=89)
        self.last_key=key
        self.last_jpg=buf.getvalue()
        return self.last_jpg

    def frame(self):
        return self.worker.submit(self._render).result(timeout=20)

    def close(self):
        if self.renderer:self.worker.submit(self.renderer.close).result()
        self.worker.shutdown()

