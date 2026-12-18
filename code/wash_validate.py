"""Cross-check measured state logs, independent of the stage outcomes. Units mm, seconds."""
import os,sys,json,math
from pathlib import Path
import numpy as np
from hand.geometry import read_print, BOLTS, TCP
src=Path(os.environ['S'])
key=sys.argv[1]
def out(msg):
 print(msg,flush=True)
d=json.loads((src/(key+'.json')).read_text())
r=np.load(src/(key+'.npz'),allow_pickle=False)
t=r['time']; b=r['bodies']; items=r['items']
def tip(i):
 j=1 if i<2 else 3
 w,x,y,z=b[:,j,3:].T
 axis=np.stack([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)],axis=1)
 return 1000*b[:,j,:3]-TCP*axis
report=[]
for i in range(4):
 def window(a):return next((x,y) for act,k,x,y in d['ops'] if act==a and k==i)
 left,put=window('remove')
 back,end=window('install')
 park=np.array(d['park'][i])
 bolt=items[:,1+4*i:4+4*i]*1e3+np.array(BOLTS[i])
 driver=tip(i)
 orth=np.linalg.norm(bolt-driver,axis=1)
 travel=np.linalg.norm(bolt-np.array(BOLTS[i]),axis=1)
 pe=np.linalg.norm(bolt-park,axis=1)
 seat=(t>=put-.01)&(t<=min(t[-1],back))
 leg=(t>=back)&(t<end)
 leave=(t>put-1.6)&(t<put-.65)&(pe<.3)&(driver[:,2]>park[2]+20.)
 retrieve=leg&(bolt[:,2]>park[2]+25)&(bolt[:,1]>park[1]+7.5)&(orth<.32)
 s=d['screws'][i]
 a=int(np.argmax(seat))
 result=dict(screw=i+1,size='M3x6 PH1' if i<2 else 'M3x40 HEX 2.5',parked_s=round(float(t[np.argmax(leave)]),3) if leave.any() else None,
  worst_storage_error_mm=round(float(np.max(pe[seat])),5) if seat.any() else None,held_for_at_least_s=round(float(np.ptp(t[seat])),2) if seat.any() else None,
  recaptured_s=round(float(t[np.argmax(retrieve)]),3) if retrieve.any() else None,
  assembled_s=round(end,3) if t[-1]+.01>=end else None,
  final_error_mm=round(float(travel[-1]),5),final_turns=s['turns'],roof_force_peak_one_side_N=s['keeper_reaction_N'],
  thread=s['threaded'],slip=s['slip'])
 result['ok']=bool(t[-1]+.01>=end and leave.any() and seat.any() and np.max(pe[seat])<.3 and retrieve.any() and travel[-1]<.08 and s['threaded'] and abs(s['turns'])<.02 and not s['slip'])
 report.append(result)
 out(result)
kit=read_print()
checks=d.get('all_checks',{}).get('exchanges',[])
record={'meshes':len(kit),'count':sum(e.quantity for e in kit.values()),'samples':len(t),'duration_s':float(t[-1]),'steps':d['plant']['steps'],'stop':d['stop'],'arm_assistance_Nm':d['plant']['assist_Nm'],'ops_completed':len(d['completed']),'expected':len(d['ops']),'fasteners':report,'fastener_passes':sum(a['ok'] for a in report),'exchanges_passed':sum(c['ok'] for c in checks),'arm_ok':d.get('lock',False),'transfer':d.get('liftstats'),'full_pass':bool(d['ok'] and d.get('lock',False) and d.get('liftstats',{}).get('ok') and all(a['ok'] for a in report)),'saturated_s':d['plant']['saturation_s'],'max_torque_Nm':d['plant']['max_torque_Nm']}
# Cross-check the ideal thread constraint against actual support motion.
record['fixed_axis_script_pass']=record.pop('full_pass')
record['table_screws_recovered']=sum(r['recaptured_s'] is not None for r in report)
record['independent_alignment_check']='not_run'
record['full_assembly_confirmed']=False
al=src/(key+'-alignment.json')
stl=src/(key+'-stl.json')
alignment_ok=False
if al.exists() and stl.exists() and t[-1]>=617.50:
 final_axes=[v for v in json.loads(al.read_text()) if v['t']==617.5]
 final_posts=[v for v in json.loads(stl.read_text()) if v['time_s']==617.5 and 'post' in v]
 errors=[v['46.8']['axis_error_mm'] for v in final_axes]
 intersections=[v['volumes_mm3']['nominal_M3'] for v in final_posts]
 record['final_PH1_axis_deviation_mm']=errors
 record['final_PH1_intersection_support_mm3']=intersections
 alignment_ok=(sorted(v['i'] for v in final_axes)==sorted(v['post'] for v in final_posts)==[1,2]
               and all(0<=v<=.32 for v in errors) and all(0<=v<=.01 for v in intersections))
if t[-1]>=617.5:
 env=json.loads((src/(key+'-envelope.json')).read_text())
 exact=json.loads(stl.read_text())
 v=max([x['volumes_mm3']['nominal_M3'] for x in exact if 'post' in x]+[x.get(k,0.) for x in exact for k in ('screw_vs_grille_mm3','washer_vs_screw_mm3')]+[n for x in exact if 'screw' in x for n in x['volumes_mm3'].values()])
 check=json.loads((src/(key+'-washclear.json')).read_text())
 record['washers_clear']=bool(not check['other_intrusions'] and check['other_min_margin_mm']>=0.)
 record['screw_overlap_mm3']=v
 record['worst_thread_error_mm']=max(max(x.get('peak_nut_mm',0.),x.get('entry_mismatch_mm',0.)) for x in env)
 record['worst_eye_error_mm']=max(x.get('peak_eye_mm',0.) for x in env)
 record['worst_fan_error_mm']=max(x.get('peak_fan_hole_mm',0.) for x in env)
 record['peak_roll_Nm_separate']=max(x['metrics']['peak_roll_nm'] for x in checks)
 record['independent_alignment_check']='no_interference_found' if (alignment_ok and 0<=v<=.00001
  and 0<=record['worst_thread_error_mm']<=.32 and 0<=record['worst_eye_error_mm']<=.75
  and 0<=record['worst_fan_error_mm']<=.65) else 'failed'
 record['full_assembly_confirmed']=bool(record['fixed_axis_script_pass'] and record['independent_alignment_check']=='no_interference_found' and record['washers_clear'])
record['simulation_pass_including_geo']=record.pop('full_assembly_confirmed')
shaft=src/(key+'-shaft.json')
if shaft.is_file():
 stages=json.loads(shaft.read_text())
 record['shaft_samples']=sum(x['sample_count'] for x in stages)
 record['peak_shaft_overlap_mm3']=max((x['peak_mm3'] for x in stages),default=None)
 record['shaft_ok']=len(stages)==8 and record['peak_shaft_overlap_mm3']<=.00001
 record['simulation_pass_including_geo']=record['simulation_pass_including_geo'] and record['shaft_ok']
else:
 record['shaft_ok']=None
 record['simulation_pass_including_geo']=False
record['hardware_verified']=False
record['note']='Встроенный тест резьбы использует фиксированные координаты. Отдельно проверены оси гаек и пересечения в исходных STL. Захват винта с доски и попадание в гайку проверяются раздельно.'
out({k:v for k,v in record.items() if k!='fasteners'})
(src/(key+'-verified.json')).write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8')

