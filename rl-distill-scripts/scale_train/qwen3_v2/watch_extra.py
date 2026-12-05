"""Launch the rule x32 evals of the runs outside the main sweep as they finish: the smallest group-16 rung (plan dir `smallrung`)
and the 8B extreme run (plan dir `extreme_8b`).

With --launch: every 15 min, each finished run without a launched plan gets one `prepare_rule.py --group extra --launch --borrow`
(4 GPUs, borrowing pool), tag rule-extra-<run id>, with this watcher's --authorization text. Exits once every run has a launched
(or nothing-to-do) plan. Plans and the heartbeat (watch_extra_heartbeat.json) are in the rule-evals plan directory. Stop: touch
STOP_WATCH_EXTRA there.
Without --launch: one pass that starts nothing and writes nothing; it prints the planner commands a --launch pass would start.
Usage: watch_extra.py [--launch --authorization TEXT]"""
import json, subprocess, time, traceback
from datetime import datetime, timezone

import plan_dirs as P

HERE = P.plan_dir('rule_evals')
DIRS = [P.plan_dir('smallrung'), P.plan_dir('extreme_8b')]
def log(m): print(datetime.now(timezone.utc).isoformat(), m, flush=True)


def tick(auth):
    """One pass over the runs; True when none is left to handle. auth: the --authorization text passed on to the planner; None =
    dry pass, which prints the planner commands and starts nothing."""
    todo = 0
    for D in DIRS:
        for rd in sorted((D / 'runs').glob('q3-*')):
            tag = f'rule-extra-{rd.name}'; pp = HERE / f'plan-{tag}.json'
            if pp.exists() and (P.launched(HERE / tag, pp) or json.loads(pp.read_text()).get('n_tasks') == 0):
                continue
            todo += 1
            if not P.status(rd).startswith('COMPLETED'):   # also a run that is prepared but not launched
                continue
            argv = [P.PYTHON, str(P.CODE / 'prepare_rule.py'), '--group', 'extra', '--run-dir', str(D), '--only', rd.name, '--tag', tag,
                    '--launch', '--borrow']
            if auth is None:
                log('WOULD RUN ' + ' '.join(argv)); continue
            r = subprocess.run(argv + ['--authorization', auth], cwd=P.ROOT, capture_output=True, text=True)
            log(f'{rd.name}: rc={r.returncode} {(r.stdout + r.stderr).strip()[-300:]}')
    if auth is not None:
        (HERE / 'watch_extra_heartbeat.json').write_text(json.dumps({'at': datetime.now(timezone.utc).isoformat(), 'todo': todo}))
    return todo == 0


def main():
    P.usage(__doc__)
    auth = P.launch_authorization()
    if auth is None:
        tick(None); return
    while not (HERE / 'STOP_WATCH_EXTRA').exists():
        try:
            if tick(auth):
                log('all extra runs handled; exiting'); break
        except Exception:
            log('TICK_ERROR ' + traceback.format_exc()[-800:])
        time.sleep(900)


if __name__ == '__main__':
    main()
