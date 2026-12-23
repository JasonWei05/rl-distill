"""The 500-token ladders' largest batches continued to twice their rollouts (user 2026-12-23: "double the amount of
rollouts ... we dont need to rerun from scratch, only resume"; "just do three batches for all of these"): of a
drivers/t5_ladder.py ledger (plain or --matched), every run at its size's three largest batch sizes (rl_scale_plan.T5_TOP
down to a quarter of it: the 10m 4,096 ... 16,384 rollouts per update, the 20m 2,048 ... 8,192, the 50m 1,024 ... 4,096,
the 100m 512 ... 2,048), both rates. All of them ran their size's standard budget (T5_BUDGET) at a constant rate, so a
run is resumed in place from its ckpt.pt: the same run dir, flags and W&B id, --steps doubled (fastrl checks --steps
on a resume only with --lr-decay), --val-rollouts as it was (the old budget: a validation there, done, and at the new
end) and three more --val-at budgets between the two, 5/4, 6/4 and 7/4 of the old budget, as F_AT spaces them. The 10m
goes through its band's 2^20 puzzles a second time, in a new order (fastrl's Sampler draws a permutation per epoch).

Each job is its first launch's, read from the ladder's pod plans (the ledger's "path"s) and changed only in those
flags. Pods chess-<word>x2-<band>-p<k> (word: t5, or the matched ladder's, t5m / t5w) on borrowed capacity, packed as
the ladder's: the two-GPU runs (10m, 20m, 50m) two to a pod, a batch size's two rates together, then the 100m's
one-GPU runs four to a pod; the bands in turn, a band's pods longest first.

    python drivers/t5_double.py --state-dir DIR --ladder LADDER/t5_ladder.json --cache CACHE [--cap 180] [--also LEDGER.jsonl] [--launch]

A call is one pass. Without --launch it prints the pods and what a pass would launch, and writes and moves nothing.
With it, the first pass writes the pod plans to DIR/plans/ and the ledger DIR/t5_ladder.json (t5_ladder.py's format,
with "double": true and the ladder's code ref, which the pods run; the rows' budgets are the doubled ones); every pass
then launches, in ledger order, the pods not launched yet while the GPUs in use stay within --cap (in use: this
ledger's pods and the --also pods whose supervisor is up). Before a pod is launched each of its runs' COMPLETE.json
is moved aside on S3, to COMPLETE_<old budget>.json (pack.py skips a job whose done marker is there), with the
profile that may delete, and removed from --cache (the mirror the pages and drivers/rnd_opd.py read: a run that
is running again is not done, so the teacher picks its new validations can change stay open until it ends); a pod with
a run that is neither finished nor moved aside, or whose move failed, waits for the next pass. A pod is launched
once: a tag with a supervisor state dir is taken as launched. --state-dir is this driver's own, not the ladder's.
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers import pack_ladder as K, paths, pods  # noqa: E402
from drivers.rnd_ladder import in_use, on_s3  # noqa: E402
from files import read_json, write_json  # noqa: E402
from plans import rl_scale_plan as P  # noqa: E402

CAP, RUNGS = 180, 3  # borrowed GPUs (user 2026-12-21); a size's largest batch sizes that continue
MORE = (5, 6, 7)  # the new validations between the old budget and twice it, in quarters of the old budget


def chosen(row):
    """Whether the ladder row's run continues: one of its size's RUNGS largest batch sizes."""
    return row["B"] >= P.T5_TOP[row["size"]] >> (RUNGS - 1)


def flag(cmd, name):
    return cmd.index(name) + 1


def doubled(job, budget):
    """The ladder job (one fastrl command to `budget` rollouts) to twice the budget: --steps doubled and --val-at with
    MORE added; everything else, the run dir and W&B id among it, as it was."""
    (cmd,) = job["cmds"]
    assert cmd[0] == "fastrl.py" and "--lr-decay" not in cmd and "--teacher" not in cmd, cmd
    per = int(cmd[flag(cmd, "--batch")]) * int(cmd[flag(cmd, "--n")])  # rollouts per step
    steps, end = int(cmd[flag(cmd, "--steps")]), cmd.index("--val-n")
    assert steps * per == budget == int(cmd[flag(cmd, "--val-rollouts")]) and cmd.index("--val-at") < end, (cmd, budget)
    more = [budget * q // 4 for q in MORE]
    assert all(x % per == 0 for x in more), (more, per)
    new = [*cmd[:end], *map(str, more), *cmd[end:]]
    new[flag(new, "--steps")] = str(2 * steps)
    return {**job, "cmds": [new]}


def pack(d, ladder, band):
    """One band's pods in launch order: the chosen two-GPU runs two to a pod, then the one-GPU runs four to a pod, each
    kind by the hours of its first launch's pod, longest first, a batch size's rates together."""
    word, rs, packed = ladder.get("word", "t5m") if ladder.get("matched") else "t5", [], []
    for pod in ladder["pods"]:
        if pod["band"] != band:
            continue
        jobs = {j["run"].rsplit("/", 1)[1]: j for j in read_json(pod["path"])["jobs"]}
        for row in filter(chosen, pod["rows"]):
            assert row["budget"] == P.T5_BUDGET[row["size"]], row
            rs.append({"h": pod["h"], "gpus": row.get("gpus", 1), "job": doubled(jobs[row["run"]], row["budget"]),
                       "row": {**row, "budget": 2 * row["budget"]}})
    for gpus in (2, 1):
        kind = sorted((r for r in rs if r["gpus"] == gpus), key=lambda r: (-r["h"], r["row"]["size"], r["row"]["B"], r["row"]["lr"]))
        for i in range(0, len(kind), K.GPUS // gpus):
            g, tag = kind[i:i + K.GPUS // gpus], f"chess-{word}x2-{band}-p{len(packed)}"
            packed.append({"tag": tag, "band": band, "path": f"{d}/plans/{tag}.json", "gpus": sum(r["gpus"] for r in g),
                           "h": max(r["h"] for r in g), "plan": {"data": [P.t5_data(band)], "jobs": [r["job"] for r in g]},
                           "rows": [r["row"] for r in g]})
    return packed


def packs(d, ladder):
    """The pods in launch order: the ladder's bands in turn, a band's pods longest first."""
    return [pod for turn in itertools.zip_longest(*(pack(d, ladder, band) for band in ladder["bands"])) for pod in turn if pod]


def markers(band, row):
    """The run's S3 dir and which of its markers are there: (run, moved aside, COMPLETE.json)."""
    run = f"runs/{P.t5_data(band)}/rls/{row['run']}"
    aside = f"{run}/COMPLETE_{row['budget'] // 2}.json"
    return run, aside, on_s3(aside), on_s3(f"{run}/COMPLETE.json")


def reopen(band, row, cache):
    """Move the run's COMPLETE.json aside on S3 (COMPLETE_<old budget>.json) and out of the cache; False if the run
    has neither marker (it did not finish) or the move failed. A run moved aside by an earlier pass is left as it is."""
    run, aside, moved, complete = markers(band, row)
    if not moved:
        if not complete:
            return False
        if subprocess.run(["aws", "s3", "mv", f"{paths.S3}/{run}/COMPLETE.json", f"{paths.S3}/{aside}", "--only-show-errors"],
                          env=pods.env(AWS_PROFILE="ml-worker")).returncode:
            return False
    local = os.path.join(cache, P.t5_data(band), "rls", row["run"], "COMPLETE.json")
    if os.path.exists(local):
        os.remove(local)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dir", required=True, help="where the plans and the ledger go; must exist, and not be the ladder's")
    ap.add_argument("--ladder", required=True, help="drivers/t5_ladder.py's ledger: the runs' first launch")
    ap.add_argument("--cache", required=True, help="the local mirror of S3 runs/ (the pages' and rnd_opd.py's --cache)")
    ap.add_argument("--cap", type=int, default=CAP, help="GPUs in use at most, with the --also pods")
    ap.add_argument("--also", action="append", default=[], help="a jsonl ledger of other pods that count towards the cap")
    ap.add_argument("--launch", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.state_dir):
        ap.error(f"--state-dir {a.state_dir} is not a directory")
    d, source = os.path.abspath(a.state_dir), os.path.abspath(a.ladder)
    if os.path.dirname(source) == d:
        ap.error(f"--state-dir {a.state_dir} is the ladder's own")
    ladder = read_json(source)
    if ladder.get("double") or any(not pod["launched"] for pod in ladder["pods"]):
        ap.error(f"--ladder {a.ladder} is not a fully launched t5_ladder.py ledger")
    path, packed = f"{d}/t5_ladder.json", []
    if os.path.exists(path):
        ledger = read_json(path)
        if ledger.get("source") != source:
            sys.exit(f"{path} continues {ledger.get('source')}, not {source}")
    else:
        packed = packs(d, ladder)
        ledger = {**{k: ladder[k] for k in ("code", "bands", "matched", "word") if k in ladder}, "double": True, "source": source,
                  "pods": [{**{k: v for k, v in pod.items() if k != "plan"}, "launched": None} for pod in packed]}
    if a.launch and packed:
        os.makedirs(f"{d}/plans", exist_ok=True)
        for pod in packed:
            write_json(pod["path"], pod["plan"])
        write_json(path, ledger)
    also = [(row["tag"], row["gpus"]) for name in a.also for row in map(json.loads, open(name))]
    used, failed = in_use(ledger, also), []
    print(f"{sum(len(pod['rows']) for pod in ledger['pods'])} runs in {len(ledger['pods'])} pods, "
          f"{sum(bool(pod['launched']) for pod in ledger['pods'])} launched; {used} of {a.cap} GPUs in use")
    for pod in ledger["pods"]:
        if pod["launched"]:
            continue
        if a.launch and pods.known([pod["tag"]]):  # launched by an earlier pass that did not get to write the ledger
            pod["launched"] = "before"
            continue
        what = f"  {pod['tag']}: {pod['gpus']} GPUs, {len(pod['rows'])} runs, ~{pod['h']:.0f} h"
        if used + pod["gpus"] > a.cap:
            print(f"{what}: waits for GPUs")
            continue
        used += pod["gpus"]
        if not a.launch:
            print(f"{what}: would launch")
            continue
        # every run finished first: a pod that waits for one moves nothing
        if not all(any(markers(pod["band"], row)[2:]) for row in pod["rows"]) or not all(reopen(pod["band"], row, a.cache) for row in pod["rows"]):
            print(f"{what}: waits for its runs' completion markers")
            used -= pod["gpus"]
            continue
        rc, line = pods.launch(pod["tag"], pod["path"], pod["gpus"], True, ledger["code"], K.DEADLINE)
        print(f"  {pod['tag']}: {line[:100]}")
        if rc:
            failed.append(pod["tag"])
            used -= pod["gpus"]
        else:
            pod["launched"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    if a.launch:
        write_json(path, ledger)
    if failed:
        sys.exit(f"not submitted: {' '.join(failed)}: the next pass tries them again")


if __name__ == "__main__":
    main()
