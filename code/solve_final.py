"""Closed-loop solver for the final board with dynamic bayonet resistance."""
from math import pi
import mujoco as mj
import numpy as np
from hand import geometry as g
from hand.plant import (Options, Program, build, Coupling, targets, KEYS, TOOL,
                        RATED, STALL, OMEGA, Run)


def simulate(plan=None,opts=Options(),*,reaction,rig,until=None,begin=0.):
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
    ticks=0
    for i in range(n):
        t=i*dt+begin
        l,s=divmod(i,stride)
        sub=reaction.sync if catch.seated is not None else 1
        m.opt.timestep=dt/sub
        ticks+=sub
        if hasattr(rig, 'station'):
            rig.station.before_step(t,d,catch)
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
        # Observe() can transfer the housing from wrist to rack on this
        # servo tick. Refine the very first step too. mj_step1 does not advance time.
        if catch.seated is not None and sub==1 and reaction.sync>1:
            sub=reaction.sync
            ticks+=sub-1
            m.opt.timestep=dt/sub
            mj.mj_step1(m,d)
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
        # Zero-order-hold servo at 1 kHz. During contact use a common step
        # for the cam and the full arm. Equal/opposite wrenches go directly
        # to their real bodies, not the servo controller or its torque budget.
        if sub>1:base_load=d.qfrc_applied.copy()
        for subindex in range(sub):
            if subindex:
                mj.mj_step1(m,d)
                d.qfrc_applied[:]=base_load
            reaction.step(m,d,catch,segment,t+subindex*dt/sub)
            reaction.record(d,goal)
            mj.mj_step2(m,d)
            rig.after(m,d)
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
    info=dict(duration_s=round(float(times[-1]-begin),3),steps=ticks,servo_ticks=i+1,contact_dt=dt/reaction.sync,dt=dt,mujoco=mj.__version__,
              tool_order=KEYS,phase_bias_deg=opts.phase_bias,dock_error_mm=opts.dock_error_mm,
              assist_Nm=opts.assistance,rated_only=opts.rated_only,
              min_margin_deg=round(float(np.degrees(min_margin)),4),
              max_torque_Nm=max_effort.round(5).tolist(),seconds_over_nominal=(over*dt).round(3).tolist(),
              saturation_s=(sat*dt).round(3).tolist(),max_rpm=(max_speed*30/pi).round(4).tolist(),
              max_error_deg=np.degrees(max_error).round(4).tolist(),
              exchanges=catch.events,errors=issues)
    return Run(plan,times,log[:,:6],log[:,6:12],log[:,12:18],log[:,18:21],bodies,who,info)
