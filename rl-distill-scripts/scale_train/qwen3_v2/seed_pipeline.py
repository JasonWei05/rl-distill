"""Follow-up pipeline of the extreme small-batch seed reruns (plan dir `seeds`, 4 runs).

With --launch: every 15 min, for each rerun that has finished:
  1) rule x32 evals of its rule checkpoints: prepare_rule.py --group seeds --only <run> --tag rule-seeds-<size>-<seed> --launch;
  2) 4B runs only: rule-teacher OPD into 1.7B at 32 prompts/step: launch_opd.py --seed <run> --launch. The OPD students' top-3
     x32 evals are picked up by watch_opd_evals.py from the shared opd_plan.json.
Both use the borrowing pool unless --no-borrow-pool is given, and get this pipeline's --authorization text. Writes PIPELINE_DONE
into the seeds plan directory when all runs are handled (watch_opd_evals.py waits for it), and pipeline_heartbeat.json on every
pass. Stop: touch STOP_PIPELINE there.
Without --launch: one pass that starts nothing and writes nothing; it prints the planner commands a --launch pass would start.
Usage: seed_pipeline.py [--no-borrow-pool] [--launch --authorization TEXT]"""
import json, subprocess, sys, time, traceback
from datetime import datetime, timezone

import plan_dirs as P

HERE = P.plan_dir('seeds')
EVD = P.plan_dir('rule_evals')
OPDR = P.plan_dir('opd')
def log(m): print(datetime.now(timezone.utc).isoformat(), m, flush=True)


def tick(borrow, auth):
    """One pass over the reruns; True when none is left to handle. auth: the --authorization text passed on to the planners;
    None = dry pass, which prints the planner commands and starts nothing."""
    def start(what, tail, argv):
        if auth is None:
            log('WOULD RUN ' + ' '.join(argv)); return
        r = subprocess.run(argv + ['--authorization', auth], cwd=P.ROOT, capture_output=True, text=True)
        log(f'{what} rc={r.returncode} {(r.stdout + r.stderr).strip()[-tail:]}')
    todo = 0
    for rd in sorted((HERE / 'runs').iterdir()):
        rid = rd.name; size, sd = rid.split('-')[1], rid.rsplit('-', 1)[1]
        st = P.status(rd)   # '' for a run that is prepared but not launched
        tag = f'rule-seeds-{size}-{sd}'
        pe = EVD / f'plan-{tag}.json'
        ev_done = pe.exists() and (P.launched(EVD / tag, pe) or json.loads(pe.read_text()).get('n_tasks') == 0)
        opd_done = size != '4b' or any(f'-{sd}-t' in r['id'] for r in json.loads((OPDR / 'opd_plan.json').read_text())['runs'])
        if ev_done and opd_done:
            continue
        todo += 1
        if not st.startswith('COMPLETED'):
            continue
        if not ev_done:
            start(f'{rid}: rule x32 evals', 300,
                  [P.PYTHON, str(P.CODE / 'prepare_rule.py'), '--group', 'seeds', '--only', rid, '--tag', tag, '--launch'] + borrow)
        if not opd_done:
            start(f'{rid}: rule-teacher OPD', 400, [P.PYTHON, str(P.CODE / 'launch_opd.py'), '--seed', rid, '--launch'] + borrow)
    if auth is not None:
        (HERE / 'pipeline_heartbeat.json').write_text(json.dumps({'at': datetime.now(timezone.utc).isoformat(), 'todo': todo}))
    return todo == 0


def main():
    P.usage(__doc__)
    auth = P.launch_authorization()
    borrow = [] if '--no-borrow-pool' in sys.argv else ['--borrow']
    if auth is None:
        tick(borrow, None); return
    while not (HERE / 'STOP_PIPELINE').exists():
        try:
            if tick(borrow, auth):
                (HERE / 'PIPELINE_DONE').write_text(datetime.now(timezone.utc).isoformat() + '\n'); log('all seed reruns handled; exiting'); break
        except Exception:
            log('TICK_ERROR ' + traceback.format_exc()[-800:])
        time.sleep(900)


if __name__ == '__main__':
    main()
