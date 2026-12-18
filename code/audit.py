"""Read-only cross-check of the 30-step SO101 E bench run.
Usage: python3 code/audit.py results/nominal [--geometry]
The geometry option requires the evidence produced by repeat.py.
No simulation modules imported or run. All positions are in mm.
"""
import hashlib,json,subprocess,sys,zipfile
from pathlib import Path
import numpy as np
BOLTS=np.array([[79.75,111.25,52.1],[162.25,28.75,52.1],[162.25,111.25,45.],[79.75,28.75,45.]])
PARK=np.array([[96.,-178.,57.4],[111.,-178.,57.4],[126.,-178.,58.],[141.,-178.,58.]])
HOME=np.array([[121,70,48.8],[62,111.25,34],[180,28.75,34],[121,70,13.1],[121,-95,16],[121,70,17]])
REST=np.array([[-8,125,4.8],[60,149,20.68],[70,-168,20.68],[121,-95,3.2],[121,-95,34.7],[121,-95,7.1]])
SESSIONS=[('PH1','remove',[0,1]),('FR1','remove',[4,5,6]),('HEX','remove',[2,3]),('FR1','remove',[7]),('FR1','install',[7]),('HEX','install',[3,2]),('FR1','install',[6,5,4]),('PH1','install',[1,0])]
CYCLE=[]
for i,(tool,op,targets) in enumerate(SESSIONS):
    if i==0 or SESSIONS[i-1][0]!=tool:CYCLE.append(['pick',tool])
    CYCLE.extend([[op,k] for k in targets])
    if i==len(SESSIONS)-1 or SESSIONS[i+1][0]!=tool:CYCLE.append(['drop',tool])
TOOLS=['PH1','FR1','HEX']
def norm(x):return np.linalg.norm(x,axis=-1)
def angle(a,b):return np.rad2deg(2*np.arccos(np.clip(abs(np.sum(a*b,axis=-1)),0,1)))
PROFILES={'nominal':(5.,.12),'resistance':(6.,.15)}

def valid_profile(name,d):
    p,c=d['plant'],d['coupled']
    return (name in PROFILES and (c['rate_N_mm'],c['mu'])==PROFILES[name]
            and abs(c['preload_mm']-1.95)<1e-10 and c['feedback'] is True
            and (c['substeps'],c['mode'],c['reg'],c['pull_g'])==(5,'pd',.025,1.)
            and (p['dt'],p['contact_dt'],p['phase_bias_deg'],p['dock_error_mm'])==(.001,.0002,0.,0.)
            and p['rated_only'] is True and p['seconds_over_nominal']==[0.]*6
            and max(p['max_torque_Nm'][:5])<=.98067
            and d['return_trim_mm']==[0.16,-.19] and d.get('release_height_mm')==.08
            and d.get('settle_s')==0.06 and d['rings_mm']==[7,3.2,1.]
            and abs(d['extra_mass_kg']-2*7850*np.pi*(.0035**2-.0016**2)*.001)<1e-12
            and np.allclose(d['nominal'],[4.5,2.5/np.cos(np.pi/6),4.9,.76],rtol=0,atol=1e-10))

def valid_events(d):
    ops=d['ops']
    if ([x[:2] for x in ops]!=CYCLE or d['completed']!=CYCLE
            or any(not 0<=a<b<=d['elapsed_s'] for _,_,a,b in ops)
            or any(x[3]>y[2] for x,y in zip(ops,ops[1:]))):
        return False
    lock=d['all_checks']
    swaps=[x for x in ops if isinstance(x[1],str)]
    events=d['coupled']['events']
    if not (lock['ok'] is True and lock['plant']==d['plant']
            and len(swaps)==len(events)==len(lock['exchanges'])==14):
        return False
    for (action,tool,start,end),event,local in zip(swaps,events,lock['exchanges']):
        if not (all((e['action'],e['tool'])==(action,tool) for e in (event,local))
                and local['ok'] is True and local['failures']==[] and event['crossed'] is True
                and start<=event['begin']<event['end']<=end and event['dt']==d['plant']['contact_dt']):
            return False
    screws=[x for x in ops if type(x[1]) is int and x[1]<4]
    if len(d['results'])!=8 or len(screws)!=8 or len(d['screws'])!=4:
        return False
    for (action,i,_,end),(actual,k,time,state) in zip(screws,d['results']):
        installed=action=='install'
        if not ((actual,k,state['index'])==(action,i,i) and abs(time-end-d['plant']['dt'])<1e-8
                and all(state[s] is True for s in ('contact','left_nut','visited_park'))
                and state['slip'] is False and state['threaded'] is installed
                and 0<state['keeper_reaction_N']
                and abs(state['turns']-(0 if installed else 7 if i<2 else 20))<.02
                and (0<=state['installed_error_mm']<.08 if installed else 0<=state['park_error_mm']<.3)):
            return False
    return all(d['liftstats']['checks'][k] is True for k in ('both_crossings','released_B','returned_A','level'))

def valid_stops(rows,t,positions,quats):
    """Conservative bounding-box screen. Only a support on its own stop may touch."""
    fingers={(j,side,side+'_finger') for side in ('plus','minus') for j in (1,2)}
    supports={(j,f'bridge{j-1}',f'bridge{j-1}_body') for j in (1,2)}
    seen=set()
    parked=np.flatnonzero((t>140)&(t<480))
    for row in rows:
        j=row['stop']
        pair=(j,row['body'],row['name'])
        if j not in (1,2) or pair in seen or not 0<=row['time_s']<=t[-1]:
            return False
        seen.add(pair)
        if pair in supports:
            # At t=0 both supports are upright. Reconstruct the supporting plane
            # over all four corners of each stop, as defined in stops.py.
            w,x,y,z=quats[parked,j].T
            normal=np.column_stack([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])
            tilt=np.degrees(np.arccos(np.clip(normal[:,2],-1,1)))
            top=[(77.75,149.,29.6),(52.25,-168.,29.6)][j-1]
            depth=np.sum((top-positions[parked,j])*normal,axis=1)+np.abs(normal[:,:2])@[4.,5.]-9.05
            centre=positions[parked[len(parked)//2],j]
            if not (0<row['box_touches']<=len(t) and row['min_box_gap_mm']==0
                    and row['park_mm']==np.round(centre,3).tolist() and norm(centre-REST[j])<.6
                    and row['park_tilt_deg']==np.round([tilt.min(),tilt.max()],4).tolist()
                    and row['support_max_overlap_plane_mm']==round(float(depth.max()),5)):
                return False
        elif row['box_touches']!=0 or not 0<row['min_box_gap_mm']<=12:
            return False
    return (fingers|supports)<=seen

def valid_feedback(key,report,events):
    """Recompute every feedback metric so a previous run's verdict cannot substitute for the trace."""
    cmd=[sys.executable,'-B',str(Path(__file__).with_name('reactions.py')),key]
    fresh=json.loads(subprocess.run(cmd,check=True,capture_output=True,text=True).stdout)
    if Path(report['key']).name!=Path(key).name:
        return False
    # These two residuals are unrounded; libm and BLAS may differ in their last bits.
    # The limits themselves are checked independently by reactions.py.
    report=dict(report,key=key)
    for metric in ('peak_roll_reconstruction_deg','peak_angular_increment_error_rad'):
        if abs(report.pop(metric)-fresh.pop(metric))>1e-12:
            return False
    with np.load(key+'-reaction.npz',allow_pickle=False) as trace:
        samples=trace['samples']
    windows=np.split(samples,np.flatnonzero(np.diff(samples[:,0])>1.5*events[0]['dt'])+1)
    peaks={'avgstep_peak_Nm':3,'micro_peak_Nm':4,'peak_q5_Nm':9,'peak_shoulder_Nm':10,
           'peak_q5_error_deg':11,'peak_other_joints_external_Nm':12,'max_shoulder_error_deg':13}
    if len(windows)!=len(events):
        return False
    for w,event in zip(windows,events):
        values={k:np.max(abs(w[:,col])) for k,col in peaks.items()}
        values.update(begin=w[0,0],end=w[-1,0],angle_start_deg=w[0,1],angle_end_deg=w[-1,1],
                      max_stroke_mm=w[:,5].max(),end_z_mm=w[-1,6],peak_phase_deg=np.max(abs(w[:,7])),
                      peak_offset_mm=w[:,8].max())
        if any(value!=event[k] for k,value in values.items()):
            return False
    return (fresh==report and fresh['passed'] is True and fresh['failed']==[]
            and fresh['stop'] is None and fresh['ops']==30 and fresh['events']==14)

def valid_alignment(summary,axes,solid,envelope):
    axis_times=(0.,16.5,23.,43.98,65.9,95.,508.08,517.,552.4,570.,597.,617.5)
    mesh_times=axis_times[:9]+(574.48,596.56,617.5)
    if sorted((r['i'],r['t']) for r in axes)!=[(i,t) for i in (1,2) for t in axis_times]:
        return False
    expected=[(i,t) for i in range(1,5) for t in mesh_times if i<=2 or t==0 or t>=508]
    if sorted((r.get('post',r.get('screw')),r['time_s']) for r in solid)!=expected:
        return False
    if sorted((r['screw'],r['phase']) for r in envelope)!=[(i,p) for i in range(1,5) for p in ('after','start')]:
        return False
    errors=[r['46.8']['axis_error_mm'] for r in axes if r['t']==617.5]
    posts=[r for r in solid if 'post' in r]
    overlap=[r['volumes_mm3']['nominal_M3'] for r in posts if r['time_s']==617.5]
    volumes=[v for r in posts for v in (r['volumes_mm3']['nominal_M3'],r['screw_vs_grille_mm3'],r['washer_vs_screw_mm3'])]
    volumes.extend(r['volumes_mm3'][name] for r in solid if 'screw' in r for name in ('nest','cassette','fan'))
    short=[r for r in envelope if r['screw']<=2]
    thread=[r['peak_nut_mm'] for r in short]+[r['entry_mismatch_mm'] for r in short if r['phase']=='after']
    eyes=[r['peak_eye_mm'] for r in short]
    fan=[r['peak_fan_hole_mm'] for r in envelope if r['screw']>2]
    return (summary['independent_alignment_check']=='no_interference_found' and all(r['n']>0 for r in envelope)
            and errors==summary['final_PH1_axis_deviation_mm'] and min(errors)>=0 and max(errors)<=.32
            and overlap==summary['final_PH1_intersection_support_mm3'] and len(overlap)==2
            and min(volumes)>=0 and max(volumes)==summary['screw_overlap_mm3']<=1e-5
            and min(thread)>=0 and max(thread)==summary['worst_thread_error_mm']<=.32
            and min(eyes)>=0 and max(eyes)==summary['worst_eye_error_mm']<=.75
            and min(fan)>=0 and max(fan)==summary['worst_fan_error_mm']<=.65)

def valid_summary(a,d,t):
    p=d['plant']
    return (all(a[k] is True for k in ('simulation_pass_including_geo','shaft_ok','washers_clear',
                                        'fixed_axis_script_pass','arm_ok')) and a['hardware_verified'] is False
            and a['stop'] is None and a['arm_assistance_Nm']==0 and (a['meshes'],a['count'])==(68,108)
            and a['samples']==len(t) and a['duration_s']==t[-1]==p['duration_s']==d['elapsed_s']==617.5
            and a['steps']==p['steps'] and a['transfer']==d['liftstats']
            and a['max_torque_Nm']==p['max_torque_Nm'] and a['saturated_s']==p['saturation_s']
            and a['ops_completed']==a['expected']==30 and a['exchanges_passed']==14
            and a['fastener_passes']==a['table_screws_recovered']==len(a['fasteners'])==4
            and all(s['screw']==i+1 and s['ok'] is True and s['thread'] is True and s['slip'] is False
                    and s['final_turns']==d['screws'][i]['turns'] and abs(s['final_turns'])<.02
                    and 0<=s['final_error_mm']<.08 and 0<=s['worst_storage_error_mm']<.3
                    and 0<s['parked_s']<s['recaptured_s']<s['assembled_s']<=t[-1]
                    for i,s in enumerate(a['fasteners'])))

def run(path,geo=False):
    try:
        return _run(path,geo)
    except (OSError,ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError,
            EOFError,zipfile.BadZipFile,subprocess.CalledProcessError) as err:
        print(json.dumps(dict(key=str(path),passed=False,geometry_requested=geo,
                              failed=[f'invalid evidence: {err}'])))
        return False

def _run(path,geo):
    key=str(path)
    if key.endswith(('.npz','.json')):key=key.rsplit('.',1)[0]
    def data(suffix=''):
        values=json.loads(Path(key+suffix+'.json').read_text())
        json.dumps(values,allow_nan=False)
        return values
    d=data()
    checks={}; stats={}
    def test(name,passed):checks[name]=bool(passed)
    def done():
        report={'key':key,'passed':all(checks.values()),'failed':[k for k,v in checks.items() if not v],'checked':len(checks),'geometry_requested':geo,'measures':stats}
        print(json.dumps(report,indent=2,default=lambda v:v.item()))
        return report['passed']
    items=d['ops']; plant=d['plant']; events=plant['exchanges']
    test('reference job sequence',[x[:2] for x in items]==CYCLE)
    test('completed jobs',d['completed']==CYCLE and d['ok'] is True and d['stop'] is None and plant['errors']==[])
    test('no arm assist',plant['assist_Nm']==0)
    test('full tool sequence',[e[:2] for e in events]==[x for x in CYCLE if isinstance(x[1],str)])
    test('all three tools',plant['tool_order']==TOOLS)
    test('board layout',np.allclose(PARK,d['park']))
    stats['stop']=d['stop']; stats['ops_completed']=len(d['completed'])
    stats['max_error_deg']=plant['max_error_deg']; stats['max_torque_Nm']=plant['max_torque_Nm'];stats['saturation_s']=plant['saturation_s'];stats['over_nominal_s']=plant['seconds_over_nominal']
    test('joint bounds',plant['min_margin_deg']>0)
    test('simulated speed ceiling',max(plant['max_rpm'])<45.01)
    test('axes 1-4 under nominal',max(plant['max_torque_Nm'][:4])<=.98067)
    test('drive protective limit',plant['max_torque_Nm'][5]<=.25001)
    test('roll nominal limit',plant['max_torque_Nm'][4]<=.98067)
    if not all(checks[k] for k in ('reference job sequence','completed jobs','full tool sequence','all three tools')):return done()
    r=np.load(key+'.npz',allow_pickle=False)
    test('finite logs',all(np.isfinite(r[k]).all() for k in r))
    t=r['time']; b=r['bodies']; p=b[:,:,:3]*1e3; q=b[:,:,3:]; h=r['held']; u=r['items']; joints=r['joints']; effort=r['effort']
    dt=np.diff(t); dtmax=dt.max()
    test('complete sampled run',t[0]==0 and t[-1]>=items[-1][-1] and abs(t[-1]-d['elapsed_s'])<.02 and dt.max()<=.021 and dt.min()>0 and np.allclose(t,u[:,0]))
    test('translational continuity wrist/tools',np.max(norm(np.diff(p,axis=0))/dt[:,None])<1000)
    test('sampled effort bound',np.all(np.max(abs(effort),axis=0)<=np.array(plant['max_torque_Nm'])+.00001))
    test('sampled wrist turnover speed',np.max(abs(np.diff(joints,axis=0))/dt[:,None])*30/np.pi<45.01)
    test('unit quaternions',np.max(abs(norm(q)-1))<1e-5)
    test('all tools returned',not h[0] and not h[-1])
    changes=np.flatnonzero(np.diff(h)!=0)+1
    test('actual state changes',len(changes)==14)
    test('change times',len(changes)==14 and all(abs(t[i]-e[2])<=dtmax+.0011 for i,e in zip(changes,events)))
    test('wrist tooling check',d.get('lock') and len(d['all_checks']['exchanges'])==14 and all(x['ok'] for x in d['all_checks']['exchanges']))
    z_lifts=[];peaks=[];edges=[];ne=0;l=None
    for i,(op,k,a,e) in enumerate(items):
        mask=(t>=a)&(t<e); ids=np.flatnonzero(mask);first,last=ids[[0,-1]]
        if isinstance(k,str):
            idx=1+TOOLS.index(k)
            test(f'{op} {k} {i} transition',a<=events[ne][2]<=e and (h[first],h[last])==((0,idx) if op=='pick' else (idx,0)))
            ne+=1
            lifted,docked=(last,first) if op=='pick' else (first,last)
            z_lifts.append(p[lifted,idx,2]-p[0,idx,2])
            test(f'{op} {k} {i} tool coordinates',norm(p[docked,idx]-p[0,idx])<.5 and angle(q[docked,idx],q[0,idx])<.5 and norm(p[lifted,idx]-p[lifted,0])<.5 and z_lifts[-1]>30)
            test(f'{op} {k} {i} wrist withdrawn',norm(p[docked,idx]-p[docked,0])>18)
            if op=='pick':l=last
            else:
                test(f'carried {i} by wrist',l is not None and (h[l:first+1]==idx).all())
                carried=slice(l,first+1)
                peaks.append(norm(p[carried,idx]-p[carried,0]).max())
                edges.append(angle(q[carried,idx],q[carried,0]).max());l=None
        else:
            idx=1 if k<2 else 3 if k<4 else 2
            test(f'tool matches operation {i}',(h[mask]==idx).all())
    stats.update(min_swap_lift_mm=min(z_lifts),peak_carried_offset_mm=max(peaks),peak_carried_angle_deg=max(edges))
    test('carried tool agrees with wrist',max(peaks)<.5 and max(edges)<.5)
    for idx,tool in enumerate(TOOLS,1):
        m=h!=idx
        test(f'nonactive {tool} stays docked',norm(p[m,idx]-p[0,idx]).max()<.5 and angle(q[m,idx],q[0,idx]).max()<.5)
    def seg(i,op):return next((a,b) for name,k,a,b in items if k==i and op==name)
    positions=u[:,17:35].reshape(-1,6,3)*1e3
    test('initial pieces',norm(positions[0]-HOME).max()<.01)
    test('workpiece continuity',np.max(norm(np.diff(positions,axis=0))/dt[:,None])<500)
    final=norm(positions[-1]-HOME)
    stats['last_error_mm_grille_L_R_case_bar_fan']=np.round(final,5).tolist()
    test('final pieces',final.max()<.6)
    for idx in range(6):
        code=4+min(idx,3); a,b1=seg(code,'remove');c,e=seg(code,'install')
        xyz=positions[:,idx]
        parked=(t>b1)&(t<c)
        test(f'part {idx} released at rest location',parked.sum()>2 and norm(xyz[parked]-REST[idx]).max()<.6)
        for msg,lo,hi in [('out',a,b1),('back',c,e)]:
            lifted=xyz[(t>lo)&(t<hi),2].max()-max(HOME[idx,2],REST[idx,2])
            test(f'part {idx} {msg} elevated',lifted>20)
    trans=d['liftstats']
    test('both sides support and placement',trans['ok'] and min(trans['supported_fractions'])>.9 and trans['max_tilt_deg']<3)
    stats['support_fractions']=trans['supported_fractions']
    stats['fasteners']=[]
    for i in range(4):
        tool=1 if i<2 else 3
        w,x,y,z=q[:,tool].T
        axis=np.stack([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)],axis=1)
        tip=p[:,tool]-186.1*axis
        xyz=u[:,1+4*i:4+4*i]*1e3
        turns=u[:,4+4*i]/(2*np.pi); screw=xyz+BOLTS[i]
        a,b1=seg(i,'remove'); c,e=seg(i,'install')
        m=(t>=b1)&(t<c)
        n=7 if i<2 else 20
        perr=norm(screw-PARK[i]);s=d['screws'][i]
        test(f'screw {i} full sequence',s['index']==i and s['contact'] and s['left_nut'] and s['visited_park'] and s['threaded'] and not s['slip'])
        test(f'screw {i} continuity',(norm(np.diff(screw,axis=0))/dt).max()<500 and (np.abs(np.diff(turns))/dt).max()<1.)
        test(f'screw {i} seated',(norm(xyz[t<a]).max()<.08 and norm(xyz[t>=e]).max()<.08 and np.max(abs(turns[t>=e]))<.02))
        test(f'screw {i} rests on slot',perr[m].max()<.3 and np.max(abs(turns[m]-n))<.02 and norm(tip[m]-screw[m]).max()>50)
        test(f'screw {i} did contact both lips',s['keeper_reaction_N']>0 and all(d['contacts'].get(f'board_lip{i}{sign} bolt{i}cap',0)>0 for sign in (-1,1)))
        pitcherr=[]; lateral=[]
        for name,lo,hi in [('remove',a,b1),('install',c,e)]:
            msk=(t>lo)&(t<hi)
            thread=msk&(turns>.1)&(turns<(6 if i<2 else 19.8))
            travel=msk&(norm(xyz[:,:2])>2)&(perr>2)
            test(f'screw {i} {name} full turns',np.ptp(turns[msk])>n-.02 and abs(np.ptp(joints[msk,5])/2/np.pi-n)<.02)
            test(f'screw {i} {name} pitch observed',thread.sum()>200 and travel.sum()>30)
            if not thread.any() or not travel.any():return done()
            pitcherr.append(np.max(abs((turns*.5-xyz[:,2])[thread])))
            test(f'screw {i} {name} threaded movement',pitcherr[-1]<.05 and norm(xyz[thread,:2]).max()<.32)
            test(f'screw {i} {name} carried above lip',np.any(travel&(screw[:,2]>PARK[i,2]+25)&(screw[:,1]>PARK[i,1]+7.5)))
            lateral.append(norm((tip-screw)[travel|thread,:2]).max())
            test(f'screw {i} {name} bit follows head',lateral[-1]<.32 and np.max(abs((tip-screw)[travel|thread,2]))<.3)
        stats['fasteners'].append({'screw':i+1,'slot_max_mm':round(perr[m].max(),5),'thread_pitch_error_mm':round(max(pitcherr),5),'side_error_mm':round(max(lateral),5),'turns':round(turns[m].mean(),5),'final_mm':round(norm(xyz[-1]),5)})
    if geo:
        name=Path(key).name
        test('named bench profile',valid_profile(name,d))
        test('operation and event agreement',valid_events(d))
        test('signed reaction trace',valid_feedback(key,data('-feedback'),d['coupled']['events']))
        part_names=('jl92','post_left','post_right','cassette','bar','fan')
        test('reported final positions',[d['positions_m'][k] for k in part_names]==np.round(positions[-1]/1000,7).tolist())
        test('dock layout',np.allclose(p[0,1:],[[-51.416162,149.954518,240],[-51.757987,-209.856501,240],
                                              [75.960612,-201.047466,240]],rtol=0,atol=1e-6))
        quats=u[:,35:59].reshape(-1,6,4)
        test('workpiece orientations',np.max(abs(norm(quats)-1))<1e-5)
        test('stop clearance and support contact',valid_stops(data('-stops'),t,positions,quats))
        a=data('-verified')
        test('separate geometry checks',valid_summary(a,d,t))
        test('alignment and solid evidence',valid_alignment(a,data('-alignment'),data('-stl'),data('-envelope')))
        wash=data('-washclear')
        test('washer recording',Path(wash['run']).name==name and wash['frames']==len(t)
             and wash['recording_sha256']==hashlib.sha256(Path(key+'.npz').read_bytes()).hexdigest()
             and wash['start_s']==t[0] and wash['end_s']==t[-1] and wash['outer_inner_height_mm']==d['rings_mm']
             and wash['simulation_ok'] is True and wash['simulation_stop'] is None
             and wash['other_intrusions']==[] and wash['other_min_margin_mm']>=0.)
        shafts=data('-shaft')
        test('8 shaft moves sampled',sorted((s['i'],s['phase']) for s in shafts)==[(i,op) for i in range(1,5) for op in ('install','remove')] and all(s['sample_count']==len(s['samples'])>=10 for s in shafts))
        test('actual shaft overlap',all(set(parts)==({'support','grille'} if s['i']<=2 else {'nest','case','fan'})
              and all(0<=v<=1e-5 for v in parts.values()) for s in shafts for time,parts in s['samples']))
        stats['shaft_samples']=sum(s['sample_count'] for s in shafts)
        test('shaft evidence agrees',a['shaft_samples']==stats['shaft_samples']
             and all(s['peak_mm3']==max(sum(parts.values()) for _,parts in s['samples']) for s in shafts)
             and max(s['peak_mm3'] for s in shafts)==a['peak_shaft_overlap_mm3']<=1e-5)
    return done()
if __name__=='__main__':sys.exit(0 if run(sys.argv[1],'--geometry' in sys.argv) else 1)
