"""Launch the top-3 x32 eval batches (prepare_opd_evals.py) of the rule-teacher OPD students as their runs finish.

With --launch: every 5 min, per dataset group (r3 = medium + hard, r4 = easy + extreme): launch a batch on the borrowing pool when
the group has >= MIN_RUNS finished-but-unevaluated OPD runs, or any such runs once every run of the group has finished (for r4
also once the seed pipeline has written PIPELINE_DONE). At most MAX_JOBS batches of this directory run at once. Finished
seed-teacher OPD runs (ids with -s43-t / -s44-t) are evaluated first: all of them go into one batch of their own, on the
borrowing-false pool (not preemptible) and outside the MAX_JOBS cap. Exits when every planned OPD run is evaluated and the seed
pipeline is done. The planner gets this watcher's --authorization text.
State (plan-b<N>.json, b<N>/, watcher_heartbeat.json) is in the OPD-evals plan directory. Stop: touch STOP_WATCHER there.
Without --launch: one pass that starts nothing and writes nothing; it prints the planner commands a --launch pass would start.
Usage: watch_opd_evals.py [--launch --authorization TEXT]"""
import json, subprocess, time, traceback
from datetime import datetime, timezone
from pathlib import Path

import plan_dirs as P

HERE = P.plan_dir('opd_evals')
OPDDIR = P.plan_dir('opd')
SEEDDONE = P.plan_dir('seeds') / 'PIPELINE_DONE'
GROUP = {'hard': 'r3', 'very_hard': 'r3', 'easy': 'r4', 'extreme': 'r4'}
MAX_JOBS, MIN_RUNS = 4, 3
def is_prio(rid): return '-s43-t' in rid or '-s44-t' in rid
def log(m): print(datetime.now(timezone.utc).isoformat(), m, flush=True)


def tick(auth):
    """One pass; True when every planned OPD run is evaluated and the seed pipeline is done. auth: the --authorization text passed
    on to the planner; None = dry pass, which prints the planner commands and starts nothing."""
    def start(what, argv):
        if auth is None:
            log('WOULD RUN ' + ' '.join(argv)); return
        r = subprocess.run(argv + ['--authorization', auth], cwd=P.ROOT, capture_output=True, text=True)
        log(f'{what}: rc={r.returncode} {(r.stdout + r.stderr).strip()[-400:]}')
    plans = {int(p.stem[6:]): json.loads(p.read_text()) for p in HERE.glob('plan-b*.json')}
    launched = {n: p for n, p in plans.items() if P.launched(HERE / f'b{n}', HERE / f'plan-b{n}.json')}
    running = [n for n in launched if not P.status(HERE / f'b{n}').startswith('COMPLETED')]
    planned = {r['run_id'] for p in launched.values() for r in p['runs']}
    runs = json.loads((OPDDIR / 'opd_plan.json').read_text())['runs']
    pend, unfinished, prio = {}, {}, []
    for r in runs:
        g = GROUP[r['difficulty']]
        if r['id'] in planned: continue
        if P.status(Path(r['run_dir'])).startswith('COMPLETED'):
            if is_prio(r['id']): prio.append(r['id']); continue
            pend[g] = pend.get(g, 0) + 1
        else: unfinished[g] = unfinished.get(g, 0) + 1
    if prio:                                   # all seed runs are extreme -> group r4
        n = max(plans, default=0) + 1
        start(f'PRIORITY launch b{n} {prio}', [P.PYTHON, str(P.CODE / 'prepare_opd_evals.py'), '--group', 'r4', '--launch-batch', str(n),
                                                '--launch', '--only', ','.join(prio)])
        plans[n] = {}
    if auth is not None:
        (HERE / 'watcher_heartbeat.json').write_text(json.dumps({'at': datetime.now(timezone.utc).isoformat(), 'running_batches': running,
                                                                 'pending': pend, 'unfinished': unfinished}))
    for g, n_p in sorted(pend.items(), key=lambda kv: -kv[1]):
        if len(running) >= MAX_JOBS: break
        if n_p >= MIN_RUNS or (not unfinished.get(g) and (g == 'r3' or SEEDDONE.exists())):
            n = max(plans, default=0) + 1
            start(f'launch b{n} group {g} pending {pend}', [P.PYTHON, str(P.CODE / 'prepare_opd_evals.py'), '--group', g, '--launch-batch', str(n),
                                                            '--launch', '--borrow'])
            plans[n] = {}; running.append(n)
    return not running and not pend and not unfinished and SEEDDONE.exists()


def main():
    P.usage(__doc__)
    auth = P.launch_authorization()
    if auth is None:
        tick(None); return
    while not (HERE / 'STOP_WATCHER').exists():
        try:
            if tick(auth):
                log('all rule OPD runs evaluated; exiting'); break
        except Exception:
            log('TICK_ERROR ' + traceback.format_exc()[-800:])
        time.sleep(300)


if __name__ == '__main__':
    main()
