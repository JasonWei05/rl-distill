"""Relaunch queued multi-GPU pods as one-GPU pods: each pod plan is split into its GPU groups (consecutive jobs whose
shares sum to 1) and every group is queued twice, <prefix>g<k> on borrowed and <prefix>d<k> on dedicated capacity;
racer.py cancels the copy that starts second. The old pods must already be cancelled.

    python drivers/split_pods.py --state-dir DIR --code-ref SHA --prefix chess-opd-b3s0- [--stem b3s0]
                                 [--deadline-hours 120] [--launch] plan.json [plan.json ...]

Without --launch it prints the groups and writes nothing. With it: the group plans to DIR/plans/<stem>-p<k>.json (stem:
the prefix without "chess-opd-" and its last "-" unless given), the pods, then a racer.py for the pairs (its output in
DIR/race_<stem>.out, its log DIR/race_<prefix>.log). Group plans that exist, or a supervisor state dir of one of the
tags, are a split already launched: --launch refuses before it writes anything (the launcher would replace the
supervisors of the same tags). It exits non-zero naming the tags the launcher did not accept; when it accepted none, the
group plans are removed and no racer.py is started. The splits that ran: ledgers/README.md.
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers import paths, pods  # noqa: E402
from files import read_json, write_json  # noqa: E402


def gpu_groups(plan, name="plan"):
    """A pod plan's jobs cut into GPU groups: consecutive jobs whose shares sum to 1."""
    groups, g, s = [], [], 0.0
    for j in plan["jobs"]:
        g.append(j)
        s += j["share"]
        if s > 0.999:
            groups.append(g)
            g, s = [], 0.0
    assert not g, f"{name}: the last group's shares sum to {s}"
    return groups


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plans", nargs="+", help="the cancelled pods' plan files")
    ap.add_argument("--state-dir", required=True, help="where the group plans and the race log go; must exist")
    ap.add_argument("--code-ref", required=True, help="the commit of the main checkout the pods run")
    ap.add_argument("--prefix", required=True, help="the new pods' tags are <prefix>g<k> and <prefix>d<k>")
    ap.add_argument("--stem", help="the group plans' file names are <stem>-p<k>.json")
    ap.add_argument("--deadline-hours", type=int, help="the pods' deadline (default: the launcher's)")
    ap.add_argument("--launch", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.state_dir):
        ap.error(f"--state-dir {a.state_dir} is not a directory")
    d, stem = os.path.abspath(a.state_dir), a.stem or a.prefix.rstrip("-").split("chess-opd-")[-1]
    groups = [(plan["data"], g) for path in a.plans for plan in [read_json(path)] for g in gpu_groups(plan, path)]
    print(f"{a.prefix}: {sum(len(g) for _, g in groups)} runs in {len(groups)} one-GPU pod pairs")
    if not a.launch:
        return
    if os.path.exists(f"{d}/plans/{stem}-p0.json"):
        sys.exit(f"{d}/plans/{stem}-p0.json exists: this split was launched from this state dir")
    known = pods.known([f"{a.prefix}{side}{k}" for k in range(len(groups)) for side in "gd"])
    if known:
        sys.exit(f"{' '.join(known)} were launched before (a supervisor state dir exists): use another --prefix")
    os.makedirs(f"{d}/plans", exist_ok=True)
    failed = []
    for k, (data, g) in enumerate(groups):
        plan = f"{d}/plans/{stem}-p{k}.json"
        write_json(plan, {"data": data, "jobs": g})
        for side, borrow in (("g", True), ("d", False)):
            rc, line = pods.launch(f"{a.prefix}{side}{k}", plan, 1, borrow, a.code_ref, a.deadline_hours)
            print(" ", line[:90])
            if rc:
                failed.append(f"{a.prefix}{side}{k}")
    if len(failed) == 2 * len(groups):  # nothing to watch: without its plans the split can be launched again
        for k in range(len(groups)):
            os.remove(f"{d}/plans/{stem}-p{k}.json")
        sys.exit(f"no pod was submitted ({' '.join(failed)})")
    with open(f"{d}/race_{stem}.out", "w") as out:
        subprocess.Popen(["setsid", "nohup", sys.executable, os.path.join(paths.SYNTH, "drivers", "racer.py"), "--state-dir", d,
                          "--prefix", a.prefix, "--pairs", str(len(groups)), "--launch"], stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    print("race watcher started")
    if failed:
        sys.exit(f"not submitted: {' '.join(failed)}")


if __name__ == "__main__":
    main()
