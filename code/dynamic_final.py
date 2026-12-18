"""Signed reaction of the E36 bayonet in the full bench MuJoCo loop."""
import numpy as np
from hand import latch,plant
import mujoco as mj
import math,os,json
from pathlib import Path
class Reaction:
    def __init__(self):
        self.rate=float(os.getenv('SPRING','5'))
        self.mu=float(os.getenv('MU','0.12'))
        self.sub=1
        self.sync=int(os.getenv('SYNC','5'))
        self.enabled=bool(int(os.getenv('LINK','1')))
        self.traces=[]
        self.events=[]
        self.current=None
        self.lastseg=None
        self.aux=np.zeros(3)
        self.torque=0.
        self.last_ctrl=None
        self.mode='pd'
        self.reg=float(os.getenv('REG','0.025'))
        self.axial=float(os.getenv('PULL_G','1'))
        self.new=None
    def begin(self,m,c,act,key,angle,t):
        mass=plant.TOOL[key][0]*c.opts.tool_mass_scale
        mdl=latch._cam_model(mass,self.rate)
        mdl.opt.timestep=m.opt.timestep/self.sub
        mdl.geom_friction[mdl.geom_contype==1,0]=self.mu
        d=mj.MjData(mdl)
        d.qfrc_applied[1]=-mass*9.81*self.axial
        d.qpos[0]=-angle*latch.R
        d.qpos[1:]=0 if act=='pick' else .0003
        if act=='pick':d.qpos[1]=-.0004
        for _ in range(round(.036/mdl.opt.timestep)):
            d.qpos[0]=-angle*latch.R
            d.qvel[0]=0
            mj.mj_step(mdl,d)
        self.mdl,self.local,self.last=mdl,d,angle
        self.h=mdl.opt.timestep
        self.current=(act,key)
        self.new=len(self.traces)
        self.gtorque=np.zeros(m.nv)
    def end(self):
        if self.current is None:return
        a=np.array(self.traces[self.new:])
        op,key=self.current
        rec=dict(action=op,tool=key,begin=a[0,0],end=a[-1,0],dt=self.h,angle_start_deg=a[0,1],angle_end_deg=a[-1,1],
            avgstep_peak_Nm=np.max(abs(a[:,3])),micro_peak_Nm=np.max(a[:,4]),max_stroke_mm=a[:,5].max(),end_z_mm=a[-1,6],peak_phase_deg=np.max(abs(a[:,7])),peak_offset_mm=np.max(a[:,8]),
            peak_q5_Nm=np.max(abs(a[:,9])),peak_shoulder_Nm=np.max(abs(a[:,10])),peak_q5_error_deg=np.max(abs(a[:,11])),
            peak_other_joints_external_Nm=np.max(abs(a[:,12])),over_rated_s=np.sum(abs(a[:,9])>plant.RATED+1e-6)*self.h,
            work_J=np.sum(a[:,2]*a[:,3])*self.h, max_shoulder_error_deg=np.max(abs(a[:,13])))
        rec['crossed']=bool(.55<rec['max_stroke_mm']<3 and ((op=='pick' and abs(rec['angle_end_deg'])<.055 and abs(rec['end_z_mm']-.3)<.12) or (op=='drop' and rec['angle_end_deg']>18 and rec['end_z_mm']<.05)))
        print('COUPLED',op,key, {k:round(float(v),5) for k,v in rec.items() if k not in ('action','tool')},flush=True)
        self.events.append(rec)
        self.current=None
    def step(self,m,d,c,seg,t):
        self.torque=0.
        if not seg or seg[0] not in ('pick','drop') or c.seated!=seg[1]:
            if self.current:self.end()
            return
        act,k=seg[:2]
        tool=c.tool_ids[k]
        wrist=c.wrist
        a=d.xmat[wrist].reshape(3,3)
        b=d.xmat[tool].reshape(3,3)
        # Actual relative twist of the master and the cradle-supported tool.
        angle=math.atan2(b[:,1]@a[:,0],b[:,0]@a[:,0])
        if angle>math.radians(26):
            if self.current and act=='drop':self.end()
            return
        if self.current is None:self.begin(m,c,act,k,angle,t)
        mdl,local=self.mdl,self.local
        assert abs(self.h-m.opt.timestep)<1e-12 and abs(mdl.opt.timestep-self.h)<1e-12
        if self.new<len(self.traces):
            assert abs(self.traces[-1][0]+self.h-t)<1.e-8

        # Use actual relative angular velocity, including upstream joints,
        # without finite differencing positions or assuming a still dock.
        omega=0.
        for body,sign in ((wrist,1),(tool,-1)):
            vel=np.empty(6)
            mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,body,vel,0)
            omega+=sign*(vel[:3]@d.xaxis[4])
        avg=peak=0.
        for j in range(self.sub):
            local.qpos[0]=-latch.R*(self.last+(angle-self.last)*(j+1)/self.sub)
            local.qvel[0]=-latch.R*omega
            mj.mj_step(mdl,local)
            spring=np.sum(np.maximum(0.,self.rate*(latch.PRELOAD+1000*local.qpos[2:5]))) if local.qpos[1]>=0. or (local.ncon and np.any(local.contact.geom>=mdl.ngeom-3)) else 0.
            # Signed track force transforms by dx/dtheta=-R. Ball sliding drag
            # vanishes off the plungers. Use a smooth low-speed reversal.
            drag=self.mu*.029*spring*math.tanh(omega/self.reg)
            torque=-latch.R*local.qfrc_constraint[0]-drag
            peak=max(peak,abs(torque))
            avg+=torque/self.sub
        self.last=angle
        axis=d.xaxis[4]
        self.gtorque[:]=0.
        vec=avg*axis
        mj.mj_applyFT(m,d,self.aux,vec,d.xpos[wrist],wrist,self.gtorque)
        mj.mj_applyFT(m,d,self.aux,-vec,d.xpos[tool],tool,self.gtorque)
        assert abs(self.gtorque[4]-avg)<1e-8 and abs(self.gtorque[5])<1e-10
        if self.enabled:d.qfrc_applied[:]+=self.gtorque
        self.torque=avg
        phase=(math.degrees(angle+d.qpos[5])+90)%180-90
        dist=np.linalg.norm(d.xpos[wrist]-d.xpos[tool])*1000
        self.traces.append([t,math.degrees(angle),omega,avg,peak,1000*max(local.qpos[2:5]),1000*local.qpos[1],phase,dist,0.,0.,0.,max(np.abs(self.gtorque[:4])),0.])
    def record(self,d,goal):
        if self.current and self.traces:
            r=self.traces[-1]
            r[9]=d.ctrl[4];r[10]=d.ctrl[1];r[11]=math.degrees(goal[4]-d.qpos[4]);r[13]=math.degrees(goal[1]-d.qpos[1])
    def finish(self,name):
        self.end()
        np.savez_compressed(name+'-reaction.npz',samples=np.array(self.traces))
        return dict(rate_N_mm=self.rate,preload_mm=latch.PRELOAD,mu=self.mu,substeps=self.sync,feedback=self.enabled,mode=self.mode,reg=self.reg,pull_g=self.axial,events=self.events)
