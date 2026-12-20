"""Read back actual MuJoCo samples. Rendering never feeds the physics solver."""
from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import mujoco as mj
import numpy as np
from .geometry import ROOT, BOLTS, rz
from .program import Program, INITIAL, RACK_PARK, CASE, BAR, GRILLE, LEFT, RIGHT
from .plant import KEYS

FINAL = {'nominal': 'Стенд E · штатный замок', 'resistance': 'Стенд E · повышенное сопротивление'}
ONE_DOCK = {'ph1': 'PH1 · два винта', 'combo': 'FR1 + PH1 · решётка и два винта'}
SCHEMA = 'SO101-E-290-v1'
ONE_DOCK_SCHEMA = 'SO101-E-OneDock-v1'
OUT = Path(os.environ.get("HAND_RESULTS",ROOT / "out"))
REFERENCE = ROOT / 'reference'
LABELS = {**FINAL, **ONE_DOCK, 'stock':'Ранний комплект', 'fork':'Опыт с вилкой', 'lift':'Перенос А → Б → А',
          'plan':'Ранний план движений'}


def single_dock():
    return os.getenv('HAND_SINGLE_DOCK') == '1'


def report_folder():
    """Keep local results and references isolated by bench configuration."""
    schema = ONE_DOCK_SCHEMA if single_dock() else SCHEMA
    for root in (OUT, REFERENCE):
        folder = root / 'one_dock' if single_dock() else root
        path = folder / 'report.json'
        if path.is_file() and json.loads(path.read_text()).get('schema') == schema:
            return folder
    return None


def verification():
    folder = report_folder()
    if folder is None:
        return {'ok': False, 'status': 'no E verification'}
    result = json.loads((folder/'report.json').read_text())
    result['source'] = 'reference' if folder in (REFERENCE, REFERENCE / 'one_dock') else 'local'
    return result


REASONS = {
    'screw_not_released':'Магнитная бита унесла винт из места хранения',
    'part_not_placed':'Деталь не попала на место',
    'thread_not_free':'Винт остался в резьбе',
    'missed_park':'Винт не дошёл до места хранения',
    'lock_not_verified':'Замок не подтвердил смену насадки',
    'bit_slip':'Бита вышла из зацепления',
    'fork_collision':'Головка винта упёрлась в вилку',
}

def available():
    if not single_dock() and os.getenv('HAND_LEGACY') == '1':
        return [k for k in ('stock','fork','lift','plan') if k == 'plan' or
                all((OUT/(k+ext)).is_file() for ext in ('.json','.npz'))]
    folder = report_folder()
    if not folder:
        if single_dock():
            raise RuntimeError("Missing one-dock recordings. Restore reference/one_dock/ or rerun the demos.")
        raise RuntimeError("Missing Rev E recordings. Restore reference/ or run repeat.py.")
    trials = verification()['trials']
    modes = ONE_DOCK if single_dock() else FINAL
    return [k for k in modes if k in trials and all(
        (folder/(k+ext)).is_file() and ext in trials[k]['sha256'] for ext in ('.json','.npz'))]


def matrix(quaternion):
    out=np.empty(9)
    mj.mju_quat2Mat(out,quaternion)
    return out.reshape(3,3)

@dataclass
class Frame:
    q: np.ndarray
    drive: float
    tool: str | None
    fingers: float
    cap: int
    items: np.ndarray
    poses: dict
    torque: np.ndarray
    phase: float=0.
    counter_roll: float=0.
    demo: str | None=None
    post_swap: bool=False

class Replay:
    def __init__(self,key):
        if key=='plan' or key not in available():raise ValueError("unavailable trial")
        self.key=key
        self.demo=key if key in ONE_DOCK else None
        self.handover_s=None
        recorded = key in FINAL or key in ONE_DOCK
        folder = report_folder() if recorded else OUT
        self.source = 'local'
        if recorded:
            report = verification()
            self.source = report['source']
            check = report['trials'][key]
            for ext in ('.json', '.npz'):
                digest = hashlib.sha256((folder/(key+ext)).read_bytes()).hexdigest()
                if digest != check['sha256'][ext]:
                    raise ValueError(f'Corrupt or mixed recording: {key}{ext}')
        self.result=json.loads((folder/f'{key}.json').read_text())
        with np.load(folder/f'{key}.npz',allow_pickle=False) as arrays:
            self.data={k:arrays[k] for k in arrays}
        time=self.data['time']
        self.duration=float(time[-1]-time[0])
        if recorded:
            # Timestamps of the 36 rpm experiment, including the actual swaps.
            self.steps = self.result['stages']
            if list(KEYS) != self.result['plant']['tool_order']:
                raise ValueError("Unexpected order of recorded tool bodies")
            self.result['ok'] = bool(self.result['ok'] and check['ok'])
            if self.demo:
                marker = self.result['handover_s']
                if key == 'combo':
                    if not isinstance(marker, (float, int)) or not 0 < marker < self.duration:
                        raise ValueError("Missing or invalid manual handover time")
                    self.handover_s = float(marker)
                    # The next sample can already contain PH1 in the shared dock.
                    self._before_swap = int(np.searchsorted(time - time[0], marker, side='right')) - 1
                elif marker is not None:
                    raise ValueError("Unexpected manual handover in PH1 recording")
        else:
            self.steps=Program(central=True,fork=key=='fork').stages
        first=bisect_right([x["start"] for x in self.steps],time[0])-1
        self.stages=[dict(name=x["name"],start=max(0.,float(x["start"]-time[0])))
                     for x in self.steps[first:] if x["start"]<time[-1]-.001]
        if key=='lift':
            self.stages[0]['name']='Взять FR1'
            self.stages[-1]['name']='Вернуть FR1'
        reason=(self.result.get('stop') or '').split()
        if self.demo and self.result.get('ok'):
            operations, exchanges = check['operations'], check['exchanges']
            unit = 'операции' if operations == 4 else 'операций'
            self.note = f"{operations} {unit} · {exchanges} стыковки"
        elif key in FINAL and self.result.get('ok'):
            self.note = f"{check['operations']}/30 операций · {check['exchanges']}/14 стыковок"
        elif recorded and not reason:
            self.note = 'Проверка не пройдена · см. отчёт /verification'
        elif self.result.get('ok'):
            self.note='Проверен отдельный перенос' if key=='lift' else 'Прогон завершён'
        elif reason:
            self.note=REASONS.get(reason[-1],self.result['stop'])
        else:self.note='Проверка не пройдена'

    def index(self,t):
        return max(0,bisect_right([x['start'] for x in self.stages],t)-1)

    def sample(self,t):
        ts=self.data['time']
        j=min(len(ts)-1,int(np.searchsorted(ts,ts[0]+t)))
        post_swap = self.handover_s is not None and t > self.handover_s
        if self.handover_s is not None:
            j = max(j, self._before_swap + 1) if post_swap else min(j, self._before_swap)
        joints=self.data['joints'][j]
        flag=self.data['held'][j]
        tool=KEYS[flag-1] if flag else None
        row=self.data['items'][j]
        bodies=self.data['bodies'][j]
        poses={k:(xyz[:3]*1000,matrix(xyz[3:])) for k,xyz in zip(KEYS,bodies[1:])}
        xyz=INITIAL.copy()
        fingers=RACK_PARK
        if self.key=='lift':
            xyz[CASE]=row[4:7]
            xyz[BAR]=row[1:4]
            for k in ['cover','bridge0','bridge1',*(f'bolt{i}' for i in range(4))]:
                poses[k]=(np.array([0.,0.,-2000.]),np.eye(3))
            poses['fan_body']=(row[7:10]-[0,0,3.9],np.eye(3))
            fingers=float(row[15:17].mean())
        else:
            for i in range(4):
                x=row[1+4*i:5+4*i]
                xyz[i]=np.array(BOLTS[i])+1000*x[:3]
                poses[f'bolt{i}']=(xyz[i],rz(np.degrees(x[3])))
            for i,k in enumerate(('cover','bridge0','bridge1','cassette','beam','fan_body')):
                pos=row[17+i*3:20+i*3]*1000
                rot=matrix(row[35+i*4:39+i*4])
                if i==0:rot=rot@rz(-45.)
                if i in (1,2):rot=rot@rz(-90.)
                if i==5:pos=pos-rot[:,2]*3.9
                poses[k]=(pos,rot)
            fingers=float(row[-2:].mean())
            if self.key in FINAL or self.demo:
                pos, rot = poses['FR1']
                poses['plus'] = (pos + rot[:,0] * row[-2], rot)
                poses['minus'] = (pos - rot[:,0] * row[-1], rot @ rz(180.))
        return Frame(joints[:5],float(joints[5]),tool,fingers,17 if tool=='FR1' else 85 if tool else 0,
                     xyz,poses,self.data['effort'][j],float(joints[5]),demo=self.demo,post_swap=post_swap)

