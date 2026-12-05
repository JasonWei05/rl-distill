"""Race watcher for pods queued twice, once per capacity pool (borrowing and dedicated): every POLL seconds, when one copy
of a pair has started (its pod Running, or its supervisor's last status IN_PROGRESS or COMPLETED_RECEIPTS), stop the
other's supervisor and cancel its job by id; if both started, keep the earlier and cancel the later (pack.py first syncs
to S3 after 300 s, so the later copy has written nothing). A copy that ran and was preempted is queued again and has not
started. A copy still being submitted (a state dir but no job id yet) is waited for.

The sweep's twins (drivers/ev_sweep.py): pairs are the active pods of <state dir>/driver_state.json that name each other
as twin; decisions go to <state dir>/race_decisions.json (loser -> winner), which the driver reads; this script never
writes driver_state.json. Log: <state dir>/racer.log. Exits when <state dir>/DONE exists.

    python drivers/racer.py --state-dir DIR [--launch]

The pairs of a split or a wave (drivers/split_pods.py, drivers/opd_waves.py): <prefix>g<k> (borrowing) against
<prefix>d<k> (dedicated), k < --pairs; on a tie the borrowing copy is kept; a copy that was never launched (no state
dir) loses without a cancel. Left out: a pair neither copy of which was launched, and a pair with a STOP file in a
copy's state dir (it was decided by an earlier watcher, or stopped by hand), so a watcher started again for a prefix
cancels nothing of the pairs already decided. Log: <state dir>/race_<prefix>.log. Exits when every pair is decided.

    python drivers/racer.py --state-dir DIR --prefix chess-opd-b3s0- --pairs 12 [--launch]

Without --launch it prints each pair's decision as it stands (one kubectl read) and exits: nothing is cancelled or
written. The scripts that start a watcher pass --launch.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers import pods  # noqa: E402
from files import read_json, write_json  # noqa: E402

POLL = 30


def decide(a, b, sa, sb, up):
    """(winner, loser, why) of the copies a and b, or None while neither has started. sa, sb: their pods.supervisor();
    up: the tags of the Running pods. Started: the pod runs or the supervisor's last status says so (an IN_PROGRESS
    earlier in the log is a run that was preempted). Both started: the earlier first IN_PROGRESS wins, a on a tie."""
    on_a, on_b = (t in up or s[2] in ("IN_PROGRESS", "COMPLETED_RECEIPTS") for t, s in ((a, sa), (b, sb)))
    if on_a and on_b:
        win, lose = (a, b) if (sa[1] or "9") <= (sb[1] or "9") else (b, a)
        return win, lose, f"both started; keeping the earlier copy, {win}"
    if on_a or on_b:
        win, lose = (a, b) if on_a else (b, a)
        return win, lose, f"{win} started first"
    return None


def settle(a, b, up, log, absent_loses=False):
    """Decide the pair if it can be decided now: cancel the copy that started second and return (loser, winner). None
    while neither has started, or while the loser cannot be cancelled yet: it is being submitted (no job id), or was
    not launched (no state dir; with absent_loses it loses without a cancel)."""
    sa, sb = pods.supervisor(a), pods.supervisor(b)
    decision = decide(a, b, sa, sb, up)
    if not decision:
        return None
    win, lose, why = decision
    job, _, _, d = sa if lose == a else sb
    if d and not job or not d and not absent_loses:
        return None
    if d:
        log(f"cancel {lose} ({job}): {why} -> {pods.cancel(lose, job, d)}")
    return lose, win


def twins(st, dec):
    """The undecided pairs of the sweep's state: both copies queued or running."""
    act = lambda t: t in st["pods"] and st["pods"][t]["state"] in ("queued", "running") and t not in dec
    return sorted({tuple(sorted((t, pd["twin"]))) for t, pd in st["pods"].items() if pd.get("twin") and act(t) and act(pd["twin"])})


def watch_sweep(d):
    log = lambda m: pods.log(f"{d}/racer.log", m)
    log("start")
    while not os.path.exists(f"{d}/DONE"):
        try:
            st = read_json(f"{d}/driver_state.json")
            dec = read_json(f"{d}/race_decisions.json") if os.path.exists(f"{d}/race_decisions.json") else {}
            pairs = twins(st, dec)
            up = pods.running() if pairs else set()
            for a, b in pairs:
                done = settle(a, b, up, log)
                if done:
                    dec[done[0]] = done[1]
                    write_json(f"{d}/race_decisions.json", dec)
        except Exception as e:  # a state file between two passes of the driver, or a kubectl hiccup: try again next poll
            log(f"error {type(e).__name__}: {str(e)[:160]}")
        time.sleep(POLL)
    log("DONE exists: exiting")


def pairs_of(prefix, n):
    """k -> the pair <prefix>g<k>, <prefix>d<k> to watch: at least one copy was launched (has a state dir) and neither
    was stopped (STOP in its state dir: pods.cancel's, or one written by hand)."""
    pairs = {k: (f"{prefix}g{k}", f"{prefix}d{k}") for k in range(n)}
    dirs = {k: [d for d in (pods.supervisor(t)[3] for t in p) if d] for k, p in pairs.items()}
    return {k: p for k, p in pairs.items() if dirs[k] and not any(os.path.exists(f"{d}/STOP") for d in dirs[k])}


def watch_pairs(d, prefix, n):
    log = lambda m: pods.log(f"{d}/race_{prefix.rstrip('-')}.log", m)
    left = pairs_of(prefix, n)
    log(f"start, {n} pairs" + (f", {n - len(left)} of them not launched or stopped" if len(left) < n else ""))
    while left:
        up = pods.running()
        for k, (g, dd) in list(left.items()):
            if settle(g, dd, up, log, absent_loses=True):
                del left[k]
        time.sleep(POLL)
    log("all pairs decided")


def show(d, prefix, n):
    """Print each pair's decision as it stands; nothing is cancelled or written."""
    if prefix:
        pairs = list(pairs_of(prefix, n).values())
    else:
        dec = read_json(f"{d}/race_decisions.json") if os.path.exists(f"{d}/race_decisions.json") else {}
        pairs = twins(read_json(f"{d}/driver_state.json"), dec)
    up = pods.running() if pairs else set()
    for a, b in pairs:
        decision = decide(a, b, pods.supervisor(a), pods.supervisor(b), up)
        print(f"{a} / {b}: " + (f"{decision[2]}; {decision[1]} would be cancelled" if decision else "neither has started"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dir", required=True, help="the sweep's state dir, or the dir a split's race log goes to; must exist")
    ap.add_argument("--prefix", help="watch the pairs <prefix>g<k> / <prefix>d<k> instead of the sweep's twins")
    ap.add_argument("--pairs", type=int, help="with --prefix: the number of pairs")
    ap.add_argument("--launch", action="store_true", help="watch and cancel (default: print the decisions as they stand)")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.state_dir):
        ap.error(f"--state-dir {a.state_dir} is not a directory")
    if (a.prefix is None) != (a.pairs is None):
        ap.error("--prefix and --pairs go together")
    d = os.path.abspath(a.state_dir)
    if not a.prefix and not os.path.exists(f"{d}/driver_state.json"):
        ap.error(f"no driver_state.json in {d}: not a sweep's state dir")
    if not a.launch:
        show(d, a.prefix, a.pairs)
    elif a.prefix:
        watch_pairs(d, a.prefix, a.pairs)
    else:
        watch_sweep(d)


if __name__ == "__main__":
    main()
