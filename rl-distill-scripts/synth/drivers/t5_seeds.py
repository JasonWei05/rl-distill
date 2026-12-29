"""More seeds of the 500-token ladders (user 2026-12-29: "I want 3 seeds of all batch sizes" ... "for just one lr, the
smaller one" ... "we want to match the current budget we did. new seeds should change the puzzle order"): of a
drivers/t5_ladder.py ledger (plain or --matched), every run at its size's smaller rate (rl_scale_plan.T5_LRS), all ten
batch sizes, again from its base with fastrl --seed S (the order of the train puzzles and the sampling both follow
it; the ladder ran seed 0), to the budget seed 0 has now: the size's three largest batch sizes to twice the standard
budget in one run (drivers/t5_double.py's flags: --steps doubled, validations at 5/4, 6/4 and 7/4 of the old budget
added, so every seed validates at seed 0's rollout counts), the others as first launched.

Each job is its first launch's, read from the ladder's pod plans (the ledger's "path"s), changed only in the seed, those
flags and its name: <run>_s<S>_lv for <run>_lv (its run dir, --out and W&B id), next to seed 0's run. Pods
chess-<word>sd<S>-<band>-p<k> (word: t5, or the matched ladder's, t5m / t5w) on borrowed capacity, at the ladder's code
ref; two GPUs a pod (small pods are admitted sooner on a busy cluster): a two-GPU run alone, the one-GPU runs two to
a pod; the seeds and bands in turn, each one's pods longest first.

    python drivers/t5_seeds.py --state-dir DIR --ladder LADDER/t5_ladder.json --seeds 1 2 [--cap 180] [--also LEDGER.jsonl] [--launch]

A call is one pass. Without --launch it prints the pods and what a pass would launch, and writes nothing. With it, the
first pass writes the pod plans to DIR/plans/ and the ledger DIR/t5_ladder.json (t5_ladder.py's format, with "seeds",
the source ledger and the ladder's code ref, which the pods run; a row has its "seed" and the budget it runs to); every
pass then launches, in ledger order, the pods not launched yet while the GPUs in use stay within --cap (in use: this
ledger's pods and the --also pods whose supervisor is up). A pod is launched once: a tag with a supervisor state dir is
taken as launched. --state-dir is this driver's own, not the ladder's.
"""
import argparse
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers import pack_ladder as K, pods, t5_double as X2  # noqa: E402
from drivers.rnd_ladder import in_use  # noqa: E402
from files import read_json, write_json  # noqa: E402
from plans import rl_scale_plan as P  # noqa: E402

CAP, POD_GPUS = 180, 2  # borrowed GPUs (user 2026-12-21); GPUs of a pod


def name(run, seed):
    """The run's name at another seed."""
    assert run.endswith("_lv") and "_s" not in run.rsplit("_lr", 1)[1], run
    return f"{run[:-3]}_s{seed}_lv"


def seeded(job, row, seed):
    """The ladder job (one fastrl command at seed 0) at `seed`: named name(run, seed) everywhere (run dir, --out, W&B
    id), --seed set, and, for a run t5_double.py continued, its doubled flags."""
    run = row["run"]
    if X2.chosen(row):
        job = X2.doubled(job, row["budget"])
    new = json.loads(json.dumps(job).replace(run, name(run, seed)))
    (cmd,) = new["cmds"]
    assert cmd[X2.flag(cmd, "--seed")] == "0" and new["run"].endswith("/" + name(run, seed)), cmd
    cmd[X2.flag(cmd, "--seed")] = str(seed)
    return new


def pack(d, ladder, band, seed):
    """One band's pods of one seed in launch order: the smaller-rate runs, the two-GPU ones alone, then the one-GPU
    ones two to a pod, each kind longest first (the hours of its first launch's pod, twice them for a doubled run)."""
    word, rs, packed = ladder.get("word", "t5m") if ladder.get("matched") else "t5", [], []
    for pod in ladder["pods"]:
        if pod["band"] != band:
            continue
        jobs = {j["run"].rsplit("/", 1)[1]: j for j in read_json(pod["path"])["jobs"]}
        for row in pod["rows"]:
            if row["lr"] != min(P.T5_LRS[row["size"]]):
                continue
            x2 = 2 if X2.chosen(row) else 1
            rs.append({"h": x2 * pod["h"], "gpus": row.get("gpus", 1), "job": seeded(jobs[row["run"]], row, seed),
                       "row": {**row, "run": name(row["run"], seed), "seed": seed, "budget": x2 * row["budget"]}})
    for gpus in (2, 1):
        kind = sorted((r for r in rs if r["gpus"] == gpus), key=lambda r: (-r["h"], r["row"]["size"], r["row"]["B"]))
        for i in range(0, len(kind), POD_GPUS // gpus):
            g, tag = kind[i:i + POD_GPUS // gpus], f"chess-{word}sd{seed}-{band}-p{len(packed)}"
            packed.append({"tag": tag, "band": band, "path": f"{d}/plans/{tag}.json", "gpus": sum(r["gpus"] for r in g),
                           "h": max(r["h"] for r in g), "plan": {"data": [P.t5_data(band)], "jobs": [r["job"] for r in g]},
                           "rows": [r["row"] for r in g]})
    return packed


def packs(d, ladder, seeds):
    """The pods in launch order: the seeds and the ladder's bands in turn, each one's pods longest first."""
    each = [pack(d, ladder, band, seed) for band in ladder["bands"] for seed in seeds]
    return [pod for turn in itertools.zip_longest(*each) for pod in turn if pod]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dir", required=True, help="where the plans and the ledger go; must exist, and not be the ladder's")
    ap.add_argument("--ladder", required=True, help="drivers/t5_ladder.py's ledger: the runs' first launch (seed 0)")
    ap.add_argument("--seeds", nargs="+", type=int, required=True, help="the new seeds (not 0)")
    ap.add_argument("--cap", type=int, default=CAP, help="GPUs in use at most, with the --also pods")
    ap.add_argument("--also", action="append", default=[], help="a jsonl ledger of other pods that count towards the cap")
    ap.add_argument("--launch", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.state_dir):
        ap.error(f"--state-dir {a.state_dir} is not a directory")
    if 0 in a.seeds or min(a.seeds) < 0 or len(set(a.seeds)) != len(a.seeds):
        ap.error("--seeds: distinct positive seeds (the ladder ran seed 0)")
    d, source = os.path.abspath(a.state_dir), os.path.abspath(a.ladder)
    if os.path.dirname(source) == d:
        ap.error(f"--state-dir {a.state_dir} is the ladder's own")
    ladder = read_json(source)
    if ladder.get("double") or ladder.get("seeds") or ladder.get("word") == P.T5K or any(not pod["launched"] for pod in ladder["pods"]):
        ap.error(f"--ladder {a.ladder} is not a fully launched t5_ladder.py ledger of the 2^20-puzzle bands")
    path, packed = f"{d}/t5_ladder.json", []
    if os.path.exists(path):
        ledger = read_json(path)
        if ledger.get("source") != source or ledger.get("seeds") != a.seeds:
            sys.exit(f"{path} is seeds {ledger.get('seeds')} of {ledger.get('source')}, not {a.seeds} of {source}")
    else:
        packed = packs(d, ladder, a.seeds)
        ledger = {**{k: ladder[k] for k in ("code", "bands", "matched", "word") if k in ladder}, "seeds": a.seeds, "source": source,
                  "pods": [{**{k: v for k, v in pod.items() if k != "plan"}, "launched": None} for pod in packed]}
    if a.launch and packed:
        os.makedirs(f"{d}/plans", exist_ok=True)
        for pod in packed:
            write_json(pod["path"], pod["plan"])
        write_json(path, ledger)
    also = [(row["tag"], row["gpus"]) for name_ in a.also for row in map(json.loads, open(name_))]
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
