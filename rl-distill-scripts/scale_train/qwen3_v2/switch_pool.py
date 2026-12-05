"""Move QUEUED (never started) rule-OPD runs to the other borrowing pool.

For each run id in the OPD plan directory: flip --allow-borrowing in the launch and supervisor argv and dry-run the new launch.
With --launch it then stops the run's supervisor (STOP file), cancels its queued job by id, archives the supervisor files to
<run>/prev-<pool>-<ts>/, starts a fresh supervisor and records the switch in run.json (pool_history). Without --launch it stops
after the dry-run and prints the job it would cancel. Refuses runs that are not QUEUED. --launch needs --authorization TEXT (who
approved the switch and when), which is recorded in the pool_history entry.
Usage: switch_pool.py RUN_ID [RUN_ID ...] [--launch --authorization TEXT]"""
import json, os, shutil, subprocess, time
from datetime import datetime, timezone

import plan_dirs as P

HERE = P.plan_dir('opd')


def alive(pid):
    try: os.kill(pid, 0); return True
    except OSError: return False


def main():
    P.usage(__doc__)
    auth = P.launch_authorization()
    for rid in P.positionals():
        d = HERE / 'opd-runs' / rid; run = json.loads((d / 'run.json').read_text()); st = json.loads((d / 'state.json').read_text())
        if st.get('status') != 'QUEUED':
            print('SKIP not queued', rid, st.get('status')); continue
        borrow = not run['allow_borrowing']
        i = run['supervisor_argv'].index('--')
        launch = [a for a in run['launch_argv'] if a != '--allow-borrowing'] + (['--allow-borrowing'] if borrow else [])
        sup = run['supervisor_argv'][:i] + ['--'] + launch
        dr = subprocess.run(launch + ['--dry-run'], cwd=P.ROOT, capture_output=True, text=True)   # before anything is stopped or cancelled
        assert dr.returncode == 0 and 'dry-run: not launching ScaleTrain job' in dr.stdout + dr.stderr, rid
        if auth is None:
            print('DRY', rid, 'would cancel', st.get('job_id'), 'and restart with borrowing ->', borrow); continue
        (d / 'STOP').touch()
        for _ in range(60):
            if not alive(run['supervisor_pid']): break
            time.sleep(2)
        assert not alive(run['supervisor_pid']), rid
        job = json.loads((d / 'state.json').read_text()).get('job_id')
        for _ in range(5):   # the ScaleTrain API sometimes drops the connection; retry before giving up
            out = subprocess.run(['scale-train', 'cancel', 'job', job], capture_output=True, text=True).stdout
            if 'Result: True' in out: break
            time.sleep(20)
        assert 'Result: True' in out, (rid, out[-200:])
        ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        arc = d / f'prev-{"borrow" if run["allow_borrowing"] else "noborrow"}-{ts}'; arc.mkdir()
        for f in ('state.json', 'launch.log', 'monitor.log', 'supervisor.out', 'pod-logs', 'STOP'):
            if (d / f).exists(): shutil.move(str(d / f), str(arc / f))
        p = subprocess.Popen(sup, cwd=P.ROOT, stdout=open(d / 'supervisor.out', 'ab'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True, env=P.supervisor_env())
        run.setdefault('pool_history', []).append({'at': ts, 'from_borrowing': run['allow_borrowing'], 'cancelled_job': job, 'authorization': auth})
        run.update(launch_argv=launch, supervisor_argv=sup, allow_borrowing=borrow, supervisor_pid=p.pid)
        (d / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
        print('SWITCHED', rid, 'borrowing ->', borrow, 'cancelled', job, 'pid', p.pid)


if __name__ == '__main__':
    os.umask(0o077)
    main()
