"""Recompute the two single-dock demonstrations or audit existing evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from repeat import ROOT, PROFILES

# Arguments to bench_final: R, H, PH1, FR1, HEX (off-board), tray X and Y.
LAYOUT = [290, 140, 106, 106, -66, -8, 125]
SCHEMA = 'SO101-E-OneDock-v1'


def execute(folder, name, profile, audit_only):
    spring, mu = PROFILES[profile]
    env = dict(os.environ, S=str(folder), PYTHONPATH=str(ROOT),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
               MU=str(mu), SPRING=str(spring), SYNC='5', LINK='1', REG='0.025',
               PULL_G='1', PH='4.5', TOP='4.9', UNTIL='999')

    def run(module, *args, log):
        print(f'{name} / {module}', flush=True)
        with (folder / (name+log)).open('w', encoding='utf8') as stream:
            return subprocess.run([sys.executable, '-B', '-u', str(ROOT/'code'/(module+'.py')), *args],
                                  env=env, cwd=folder, stdout=stream).returncode

    def read(suffix=''):
        return json.loads((folder / f'{name}{suffix}.json').read_text(encoding='utf8'))

    result = dict(ok=False, spring_N_mm=spring, friction=mu)
    try:
        if not audit_only and run('bench_final', *map(str, LAYOUT), name, log='.log'):
            raise ValueError('bench_final.py failed')
        actual = read()
        feedback = run('reactions', name, log='-feedback.json')
        audit = run('check_single', name, '--geometry', log='-cycle.json')
        a, b = read('-feedback'), read('-cycle')
        result.update(duration_s=actual['elapsed_s'], operations=len(actual['completed']),
                      exchanges=len(actual['coupled']['events']), stop=actual.get('stop'),
                      handover_s=actual['handover_s'], mujoco=actual['plant']['mujoco'],
                      failed=a['failed']+b['failed'], checks=b['checked'], feedback_checks=a['count'],
                      shoulder_at_lock_Nm=a.get('peak_shoulder_at_twist_Nm'),
                      wrist_at_lock_Nm=a.get('peak_Q5_at_twist_Nm'),
                      wrist_at_limit_ms=a.get('Q5_feedback_at_rating_ms'))
        result['ok'] = (not feedback and not audit and a['passed'] and b['passed'] and
                        b['geometry_requested'] and actual['ok'] and actual['lock'] and
                        actual['demo']==name and actual['coupled']['feedback'] and
                        actual['coupled']['rate_N_mm']==spring and actual['coupled']['mu']==mu and
                        (result['operations'],result['exchanges'])==((4,2) if name=='ph1' else (7,4)))
    except (OSError, KeyError, TypeError, ValueError) as err:
        result['failure'] = str(err)
    result['sha256'] = {ext:hashlib.sha256((folder/(name+ext)).read_bytes()).hexdigest()
                        for ext in ('.npz','.json','-reaction.npz') if (folder/(name+ext)).is_file()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Root directory. Writes one_dock/ inside.')
    parser.add_argument('--profile', choices=tuple(PROFILES), default='nominal')
    parser.add_argument('--audit-only', action='store_true', help='Read previously computed traces')
    args = parser.parse_args()
    if args.audit_only and not args.out:
        parser.error('--audit-only requires --out')
    folder = (args.out or Path(tempfile.mkdtemp(prefix='one-dock-'))).resolve() / 'one_dock'
    if not args.audit_only and folder.exists():
        parser.error('choose a new output directory to avoid mixing runs')
    if args.audit_only and not folder.is_dir():
        parser.error('missing recordings in one_dock/')
    folder.mkdir(exist_ok=True, parents=True)
    print('Results:',folder,flush=True)
    report = dict(schema=SCHEMA, profile=args.profile, dock_deg=106, radius_mm=290, riser_mm=140,
                  tray_mm=LAYOUT[-2:], trials={})
    for key in ('ph1','combo'):
        trial = execute(folder, key, args.profile, args.audit_only)
        report['trials'][key] = trial
        print(key, 'PASS' if trial['ok'] else 'FAIL', trial.get('failure') or trial.get('failed'),flush=True)
    report['ok'] = all(r['ok'] for r in report['trials'].values())
    path = folder / 'report.json'
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    tmp.replace(path)
    return 0 if report['ok'] else 2


if __name__ == '__main__':
    sys.exit(main())
