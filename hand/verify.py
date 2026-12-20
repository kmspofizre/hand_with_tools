"""Shared evidence writers, latch audit and optional early diagnostic bench.

The CLI runs the E bench. Pass --legacy to reproduce the original experiments.
"""
from pathlib import Path
import argparse
import csv
import json
import os

import mujoco as mj
import numpy as np
from . import geometry, threads, handling, coupled, world, latch
from .program import Program
from .plant import simulate, RATED, Options, KEYS

def _save(path, value):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)

def _replay(path,run,items):
    tmp=path.with_suffix('.partial')
    # 50 FPS, including the last possibly odd sample. Poses are outputs of
    # mj_step. Neither the browser nor the ROS node write to the simulation.
    ix=np.unique(np.r_[np.arange(0,len(run.time),2),len(run.time)-1])
    with tmp.open('wb') as f:
        np.savez_compressed(f,time=run.time[ix],joints=run.joints[ix],effort=run.effort[ix],
                            held=run.held[ix],bodies=run.bodies[ix],items=items[ix])
    os.replace(tmp,path)

def evaluate_arm(run, *, expected_exchanges=14):
    result=[]
    seq=[]
    for action,key,a,b in run.plan.intervals:
        if action in ('pick','drop'):
            seq.append((action,key))
            evidence=latch.exchange(key,action,run.latch_trace(key,a,b))
            mask=(run.time>=a)&(run.time<=b)
            tool=run.bodies[mask,1+KEYS.index(key),:3]*1000
            start=geometry.dock_wrist(key)
            near,far=(tool[0],tool[-1]) if action=='pick' else (tool[-1],tool[0])
            errors=[round(float(np.linalg.norm(near-start)),4),round(float(far[2]-start[2]),4)]
            evidence['housing_seat_error_and_lift_mm']=errors
            evidence['ok']=bool(evidence['ok'] and errors[0]<.5 and errors[1]>30)
            result.append(evidence)
    changes=[tuple(v[:2]) for v in run.info['exchanges']]
    ok=(len(seq)==expected_exchanges and changes==seq and not run.info['errors'] and not run.held[-1]
        and all(x['ok'] for x in result) and run.info['min_margin_deg']>0)
    return dict(ok=bool(ok),exchanges=result,plant=run.info)

def _jobs(r,folder):
    with open(folder/'stages.csv','w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,delimiter=';')
        writer.writerow(['Этап','Старт, с','Конец, с','Пик плеча, Н·м','Пик локтя, Н·м',
                         'Пик Q6, об/мин','Выше номинала на плече, с'])
        for i,s in enumerate(r.plan.stages):
            stop=r.plan.stages[i+1]['start'] if i+1<len(r.plan.stages) else r.plan.duration
            ix=(r.time>=s['start'])&(r.time<stop)
            peak=np.max(abs(r.effort[ix]),axis=0)
            values=[s['start'],stop,*peak[1:3],np.max(abs(r.velocity[ix,5]))*30/np.pi,
                    np.sum(abs(r.effort[ix,1])>RATED)*.01]
            writer.writerow([s['name']]+[f'{x:.4f}'.replace('.',',') for x in values])

def isolated(r):
    # Failures do not reset any part to a success pose. Explicit, separate
    # experiments run both legs in the same local MjData for each part.
    screws=[]
    for i in range(4):
        pair=threads.cycle(i,r.segment('remove',i),r.segment('install',i),
                           keeper='fork' if r.plan.fork else False)
        pair.pop('trajectory',None)
        screws.append(pair)
    tests={}
    for i,kind,n in [(4,'grille_center',2.5),(5,'left',.10),(6,'right',.10)]:
        a,b=r.segment('remove',i),r.segment('install',i)
        tests[kind]=handling.roundtrip(a,b,kind,preload_n=n)
        if i==4:
            dz=np.array([0.,0.,0.,.1,0.])
            tests['height_error_0.1mm']=handling.roundtrip(a+dz,b+dz,kind,preload_n=n)
    return dict(screws=screws,parts=tests)

def verify(folder):
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    kit=geometry.read_print()
    summary=dict(ok=False,revision='E',stl=len(kit),prints=sum(v.quantity for v in kit.values()),
                 mujoco=mj.__version__,rated_Nm=RATED,results={})
    for name in ('stock','fork','lift'):
        print('coupled',name,flush=True)
        if name=='lift':
            result,r,items=coupled.trial(Program(central=True))
        else:
            result,r,items=world.attempt(Program(central=True,fork=name=='fork'))
        summary['results'][name]=result
        print(name,result['ok'],result.get('stop'),flush=True)
        _replay(folder/(name+'.npz'),r,items)
        _save(folder/(name+'.json'),result)
    for name in ('stock','fork'):
        print('diagnostic',name,flush=True)
        r=simulate(Program(central=True,fork=name=='fork'))
        if name=='stock':
            _jobs(r,folder)
            summary['arm']=evaluate_arm(r)
            print('locked/returned',sum(v['ok'] for v in summary['arm']['exchanges']),flush=True)
        tests=isolated(r) if name=='stock' else {'screws':[]}
        if name=='fork':
            for i in range(4):
                t=threads.cycle(i,r.segment('remove',i),r.segment('install',i),keeper='fork')
                t.pop('trajectory',None)
                tests['screws'].append(t)
        summary[name+'_local']=tests
        _save(folder/'diagnostics.json',summary)
    print('nominal torque trials',flush=True)
    for key,assist in [('rated',0.),('ideal_assist',.4)]:
        probe=simulate(Program(central=True),Options(assistance=assist,rated_only=True),until=19.)
        summary[key]=probe.info
        summary[key]['carried_out']=bool(probe.held[-1] and np.linalg.norm(
            probe.bodies[-1,0,:3]-probe.bodies[-1,1,:3])<.001 and
            probe.bodies[-1,1,2]>.155 and probe.info['max_error_deg'][1]<1)
    summary['ok']=accepted(summary)
    _save(folder/'report.json',summary)
    return summary

def accepted(report):
    """Only the no-extra-parts, measured end-to-end attempt can qualify."""
    base=report['results']['stock']
    return bool(base['ok'] and not base['stop'] and len(base['completed'])==30
        and report['results']['lift']['ok'] and report['arm']['ok']
        and max(base['plant']['max_torque_Nm'])<=RATED
        and all(s['ok'] for s in report['stock_local']['screws'])
        and all(report['stock_local']['parts'][i]['ok'] for i in ('grille_center','left','right')))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('out/legacy'))
    parser.add_argument('--strict',action='store_true',help='exit 2 on physical failure')
    args=parser.parse_args()
    verdict=verify(args.out)
    print('PASS' if verdict['ok'] else 'BLOCKED',args.out/'report.json',flush=True)
    if args.strict and not verdict['ok']:raise SystemExit(2)

if __name__=="__main__":
    import sys
    if "--legacy" in sys.argv:
        sys.argv.remove("--legacy")
        main()
    else:
        from repeat import main as final_check
        if "--strict" in sys.argv:
            sys.argv.remove("--strict")  # E always fails on a rejected trial.
        sys.exit(final_check())
