"""Cross-check full-resolution signed feedback vs motion logs without rerunning MuJoCo."""
import json,sys
from pathlib import Path
import numpy as np
def check(key):
    d=json.loads(Path(key+'.json').read_text())
    r=np.load(key+'.npz',allow_pickle=False)
    cp=d.get('coupled',{}); ev=cp.get('events',[])
    report={'key':key,'ops':len(d['completed']),'events':len(ev),'stop':d.get('stop')}
    tests={}
    def test(name,val): tests[name]=bool(val)
    def finish():
        report.update(passed=all(tests.values()),count=len(tests),failed=[k for k,v in tests.items() if not v])
        print(json.dumps(report,indent=2,default=lambda v:v.item()));return report['passed']
    test('feedback',cp.get('feedback',False))
    expected=[e for e in d['ops'] if e[0] in ('pick','drop')]
    count={'ph1':2, 'combo':4}.get(key,14)
    test(f'{count} expected exchanges',len(expected)==count and [[e['action'],e['tool']] for e in ev]==[e[:2] for e in expected])
    if not ev:return finish()
    y=np.load(key+'-reaction.npz',allow_pickle=False)['samples']
    test('finite nonempty traces',len(y)>500 and np.isfinite(y).all())
    p=d['plant'];dt=p.get('contact_dt',p['dt']);alltimes=y[:,0]
    test('chronological',np.all(np.diff(alltimes)>.9*dt))
    test('one trace per event',np.count_nonzero(np.diff(alltimes) >1.5*dt)+1==len(ev))
    servo=p['dt']
    synchronized='contact_dt' in p
    if synchronized:
        ratio=cp['substeps']
        test('contact dt matches arm substeps',abs(servo/dt-ratio)<1e-8)
        test('servo count',-1.e-7<=(p['servo_ticks']-1)*servo-p['duration_s']<.010001 and -1.e-7<=p['duration_s']-r['time'][-1]<.021)
        test('microstep count',p['servo_ticks']+(ratio-1)*len(y)/ratio-1<=p['steps']<=p['servo_ticks']*ratio and (ratio==1 or (p['steps']-p['servo_ticks'])%(ratio-1)==0))
        report['servo_dt_ms']=servo*1e3
        report['contact_dt_ms']=dt*1e3
        # The controller is sampled at servo ticks. It must not be reset or re-evaluated in sub-steps.
        index=np.floor(alltimes/servo+1e-7).astype(int)
        test('servo zero-order hold',not np.any((np.diff(index)==0)&np.any(np.abs(np.diff(y[:,9:11],axis=0))>1.e-9,axis=1)))
    js=np.rint(y[:,0]/dt).astype(np.int64)
    test('contact times on declared grid',np.max(abs(alltimes-js*dt))<1e-8)
    t=np.rint(r['time']/dt).astype(np.int64)
    _,ja,jb=np.intersect1d(js,t,return_indices=True)
    test('matching controls',len(ja)>=10*len(ev) and np.allclose(y[ja,9],r['effort'][jb,4],atol=1e-8) and np.allclose(y[ja,10],r['effort'][jb,1],atol=1e-8))
    qzero=np.degrees(np.arctan2(2*.0172091*.706897,.706897**2-.0172091**2))
    test('actual rotation',np.max(abs(y[ja,1]-(np.rad2deg(r['joints'][jb,4])-qzero)))<.5)
    test('Q5 under declared limit',np.max(abs(y[:,9]))<=(.98067 if p['rated_only'] else 2.50071))
    test('reacted within profile',np.max(abs(y[:,3])-y[:,4])<1e-7)
    def axes(q):
        w,x,y,z=q.T
        return np.column_stack((1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w))),np.column_stack((2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+x*w)))
    report['peak_roll_reconstruction_deg']=0.
    report['peak_angular_increment_error_rad']=0.
    for i,(v,op) in enumerate(zip(ev,expected)):
        a,b=v['begin'],v['end']
        w=y[(alltimes>=a-1e-7)&(alltimes<=b+1e-7)]
        test(f'window {i}',op[2]<=a<b<=op[3] and len(w)>40 and abs((len(w)-1)*dt-(b-a))<1e-6)
        if 'dt' in v:test(f'local dt {i}',abs(v['dt']-dt)<1e-12)
        sampled=(alltimes[ja]>=a-1e-8)&(alltimes[ja]<=b+1e-8)
        test(f'replay samples {i}',sampled.sum()>=10)
        if sampled.any():
            q=r['bodies'][jb[sampled],:,3:]
            wx,_=axes(q[:,0]);tx,ty=axes(q[:,1+p['tool_order'].index(v['tool'])])
            est=np.degrees(np.arctan2(np.sum(wx*ty,axis=1),np.sum(wx*tx,axis=1)))
            peak=np.max(abs(est-y[ja[sampled],1]))
            test(f'reconstructed twist {i}',peak<.00001)
            report['peak_roll_reconstruction_deg']=max(report['peak_roll_reconstruction_deg'],float(peak))
        test(f'crossing stroke {i}',v['crossed'] and .55<w[:,5].max()<3)
        test(f'seat {i}',w[0,1]>18 and abs(w[-1,1])<.055 and abs(w[-1,6]-.3)<.12 if op[0]=='pick' else abs(w[0,1])<.055 and w[-1,1]>18 and w[-1,6]<.05)
        # Compare the work computed from a *signed* torque and actual angle increments.
        dx=np.deg2rad(np.diff(w[:,1]))
        err=np.max(abs(dx-w[1:,2]*dt))
        report['peak_angular_increment_error_rad']=max(report['peak_angular_increment_error_rad'],float(err))
        test(f'angle derivative {i}',err<1e-6)
        test(f'nonzero dt {i}',np.all(abs(np.diff(w[:,0])-dt)<1e-8))
        work=np.dot(w[1:,3],dx)
        test(f'net resistive {i}',work<0 and np.dot(w[:,2],w[:,3])<0)
        estimate=np.dot(w[:,2],w[:,3])*dt
        test(f'matching work {i}',abs(estimate-v['work_J'])<1e-7)
        if abs(estimate-v['work_J'])>1e-7:
            report.setdefault('work_ratio',{})[i]=round(float(v['work_J']/estimate),4)
        test(f'no misalignment {i}',np.max(abs(w[:,7]))<2.09 and np.max(w[:,8])<.50)
    report.update(observed_feedback_ms=round(len(y)*dt*1000,3),total_resistive_J=round(float(-np.dot(y[:,2],y[:,3])*dt),6),peak_shoulder_at_twist_Nm=round(float(np.max(abs(y[:,10]))),6),peak_angular_error_deg=round(float(np.max(abs(y[:,11]))),6),peak_Q5_at_twist_Nm=round(float(np.max(abs(y[:,9]))),6),peak_substep_reaction_Nm=round(float(np.max(y[:,4])),6),peak_step_reaction_Nm=round(float(np.max(abs(y[:,3]))),6),peak_T5_gt_rated_ms=round(float(np.count_nonzero(abs(y[:,9])>.980666)*dt*1e3),5))
    at_limit=abs(y[:,9])>=.980665-1e-6
    above=abs(y[:,3])>.980665
    def longest(mask):
        indices=np.flatnonzero(mask)
        if not len(indices):return 0.
        runs=np.split(indices,np.flatnonzero(np.diff(js[indices])>1)+1)
        return round(max(map(len,runs))*dt*1e3,6)
    report.update(Q5_feedback_at_rating_ms=round(at_limit.sum()*dt*1e3,6),Q5_longest_at_rating_ms=longest(at_limit),
                  reaction_above_rating_ms=round(above.sum()*dt*1e3,6),reaction_longest_above_rating_ms=longest(above))
    return finish()
if __name__=='__main__':sys.exit(0 if check(sys.argv[1]) else 1)
