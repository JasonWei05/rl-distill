"""Move a QUEUED x32 eval job to the other borrowing pool.

Flips --allow-borrowing in the plan's launch argv and dry-runs the new launch. With --launch it then stops the batch supervisor
(STOP file), cancels its queued job by id (with retries), archives BATCH_DIR to BATCH_DIR-prev-<pool>-<ts>, starts a fresh
supervisor (same manifest and completion markers; the evaluator skips finished tasks) and records the switch in the plan
(pool_history). Without --launch it stops after the dry-run and prints the job it would cancel. Refuses a job that is not QUEUED.
--launch needs --authorization TEXT (who approved the switch and when), which is recorded in the pool_history entry.
Usage: eval_switch.py PLAN_JSON BATCH_DIR [--launch --authorization TEXT]"""
import json, os, shutil, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

import plan_dirs as P


def alive(pid):
    try: os.kill(pid, 0); return True
    except OSError: return False


def main():
    P.usage(__doc__)
    auth = P.launch_authorization()
    plan_p, d = (Path(a).resolve() for a in P.positionals())
    plan = json.loads(plan_p.read_text()); st = json.loads((d / 'state.json').read_text())
    assert st.get('status') == 'QUEUED', st.get('status')
    was = '--allow-borrowing' in plan['launch_argv']
    launch = [a for a in plan['launch_argv'] if a != '--allow-borrowing'] + ([] if was else ['--allow-borrowing'])
    i = plan['supervisor_argv'].index('--'); sup = plan['supervisor_argv'][:i] + ['--'] + launch
    dr = subprocess.run(launch + ['--dry-run'], cwd=P.ROOT, capture_output=True, text=True)   # before anything is stopped or cancelled
    assert dr.returncode == 0 and 'dry-run: not launching ScaleTrain job' in dr.stdout + dr.stderr
    if auth is None:
        print('DRY', d.name, 'would cancel', st.get('job_id'), 'and restart with borrowing ->', not was); return
    (d / 'STOP').touch()
    for _ in range(60):
        if not alive(plan['supervisor_pid']): break
        time.sleep(2)
    assert not alive(plan['supervisor_pid'])
    job = json.loads((d / 'state.json').read_text())['job_id']
    for _ in range(5):
        out = subprocess.run(['scale-train', 'cancel', 'job', job], capture_output=True, text=True).stdout
        if 'Result: True' in out: break
        time.sleep(20)
    assert 'Result: True' in out, out[-200:]
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    shutil.move(str(d), str(d.parent / f'{d.name}-prev-{"borrow" if was else "noborrow"}-{ts}')); d.mkdir()
    p = subprocess.Popen(sup, cwd=P.ROOT, stdout=open(d / 'supervisor.out', 'ab'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, env=P.supervisor_env())
    plan.setdefault('pool_history', []).append({'at': ts, 'from_borrowing': was, 'cancelled_job': job, 'authorization': auth})
    plan.update(launch_argv=launch, supervisor_argv=sup, supervisor_pid=p.pid)
    plan_p.write_text(json.dumps(plan, indent=2) + '\n')
    print('SWITCHED', d.name, 'borrowing ->', not was, 'cancelled', job, 'pid', p.pid)


if __name__ == '__main__':
    os.umask(0o077)
    main()
