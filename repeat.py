"""Reproduce the full E assembly cycle. No access to serial devices."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PROFILES = {'nominal': (5, .12), 'resistance': (6, .15)}
# Radius in mm, riser height, tool azimuths (degrees), grille tray centre.
LAYOUT = [290, 140, 106, -106, -66, -8, 125]
SCHEMA = 'SO101-E-290-v1'


def execute(folder, name, audit_only=False):
    spring, mu = PROFILES[name]
    env = dict(os.environ, S=str(folder), PYTHONPATH=str(ROOT),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', MU=str(mu), SPRING=str(spring), SYNC='5',
               LINK='1', DX_R='0.16', DX_L='-0.19', REG='0.025', PULL_G='1',
               PH='4.5', TOP='4.9', UNTIL='999')

    def run(module, *args, log):
        print(f'{name} / {module}', flush=True)
        with (folder / log).open('w') as stream:
            subprocess.run([sys.executable, '-B', '-u', str(ROOT/'code'/(module+'.py')), *args],
                           env=env, cwd=folder, stdout=stream, check=True)

    def read(suffix=''):
        return json.loads((folder / f'{name}{suffix}.json').read_text())

    result = {'ok': False, 'spring_N_mm': spring, 'friction': mu}
    try:
        if not audit_only:
            run('bench_final', *map(str, LAYOUT), name, log=f'{name}.log')
        actual = read()
        result.update(duration_s=actual['elapsed_s'], operations=len(actual['completed']),
                      exchanges=len(actual['coupled']['events']), stop=actual.get('stop'),
                      mujoco=actual['plant']['mujoco'])
        if not actual['ok'] or result['operations'] != 30:
            result['failure'] = 'incomplete cycle'
            return result
        for module in ('wash_align', 'wash_stl', 'wash_shaft', 'washclear', 'wash_validate', 'stops'):
            run(module, name, log=f'{name}-{module}.log')
        run('reactions', name, log=f'{name}-feedback.json')
        run('audit', name, '--geometry', log=f'{name}-cycle.json')
        reaction, audit = read('-feedback'), read('-cycle')
        result.update(checks=audit['checked'], feedback_checks=reaction['count'],
                      shoulder_at_lock_Nm=reaction['peak_shoulder_at_twist_Nm'],
                      wrist_at_lock_Nm=reaction['peak_Q5_at_twist_Nm'],
                      wrist_at_limit_ms=reaction['Q5_feedback_at_rating_ms'])
        result['ok'] = (audit['passed'] and audit['geometry_requested'] and reaction['passed']
                        and result['exchanges'] == 14 and actual['coupled']['feedback']
                        and actual['coupled']['rate_N_mm'] == spring and actual['coupled']['mu'] == mu)
    except subprocess.CalledProcessError as err:
        module = Path(err.cmd[3]).stem
        result['failure'] = f'{module}.py exited with {err.returncode}'
        if module in ('audit', 'reactions'):
            try:
                checks = read('-cycle' if module == 'audit' else '-feedback')
                if checks.get('failed'):
                    result['failed'] = checks['failed']
            except (OSError, ValueError):
                pass  # The underlying process failure remains in the report.
    except (OSError, KeyError, TypeError, ValueError) as err:
        result['failure'] = str(err)
    finally:
        result['sha256'] = {ext: hashlib.sha256((folder / (name+ext)).read_bytes()).hexdigest()
                            for ext in ('.npz', '.json') if (folder / (name+ext)).is_file()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='New directory for evidence and report.json')
    parser.add_argument('--audit-only', action='store_true', help='Repeat checks on existing arrays in --out')
    parser.add_argument('trials', nargs='*', metavar='nominal|resistance')
    args = parser.parse_args()
    trials = args.trials or list(PROFILES)
    if len(set(trials)) != len(trials) or not set(trials) <= PROFILES.keys():
        parser.error('expected nominal and/or resistance, without duplicates')
    if args.audit_only and not args.out:
        parser.error('--audit-only requires --out containing the recorded data')
    folder = (args.out or Path(tempfile.mkdtemp(prefix='repeat-'))).resolve()
    if args.out and not args.audit_only and folder.exists():
        parser.error('choose a new output directory to avoid mixing runs')
    folder.mkdir(exist_ok=True, parents=True)
    print('Results:', folder, flush=True)
    report = dict(schema=SCHEMA, os=platform.system(), arch=platform.machine(),
                  python=platform.python_version(), layout=LAYOUT, audit_only=args.audit_only,
                  trials={}, ok=False)
    for name in trials:
        res = execute(folder, name, args.audit_only)
        report['trials'][name] = res
        print(name, 'PASS' if res['ok'] else 'BLOCKED', res, flush=True)
    report['ok'] = all(r['ok'] for r in report['trials'].values())
    path = folder / 'report.json'
    path.with_suffix('.tmp').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    path.with_suffix('.tmp').replace(path)
    return 0 if report['ok'] else 2


if __name__ == '__main__':
    sys.exit(main())
