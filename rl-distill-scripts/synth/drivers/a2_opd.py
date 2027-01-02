"""The approach-2 comparison's distillations, in passes under a GPU cap (user 2027-01-02): for each of five compute
budgets, is a student better off spending it all on its own RL, or on a teacher's RL followed by distillation?

A level (2, 3, 4) and band hold the RL ladders of drivers/a2_ladder.py: the 10m, 20m and 50m from the level's
fine-tuned bases and the 20m and 50m from its start-matched ones, three seeds each. Eight teacher -> student pairs,
in three kinds (the code in a run's name):

    ""   base           20m -> 10m, 50m -> 10m, 50m -> 20m      every model from its fine-tuned base
    "m"  start-matched  20m -> 10m, 50m -> 10m, 50m -> 20m      the 20m and 50m from their start-matched bases
    "p"  size-matched   20m -> 20m, 50m -> 50m                  fine-tuned teacher, start-matched student of its size

Budgets: the student's RL rollout budget over BUDGETS (64, 16, 4, 2, 1). At a budget the RL arm is the student's
cell (batch size) with the best pass@1, mean over the three seeds, at exactly those rollouts (a kept validation of every
run that reaches them), and the budget's compute C is the training TFLOPs that cell had spent there (seed mean). The
detour has to fit in C: for a distillation setting (MB prompts a step at 4x the student's RL rate or the student's
smaller batch at 2x, rnd_opd.rate; 500, 1,000, 1,500 or 2,000 steps) its estimated cost (COST TFLOPs a step, measured
on the 500-token study, times MARGIN) leaves C - cost for the teacher, whose checkpoint is the kept validation, latest
within that compute of each of its cells, with the best seed-mean pass@1 (its base when no validation fits; a setting
that costs more than C is left out). Settings that pick the same checkpoint and batch are one run, to the most steps
among them, from each of the three seeds' checkpoints at that step: the detour's score is the mean over the three
students, at the best validation whose total (the teacher's TFLOPs + the distillation's so far) is within C.

A budget of a pair is picked once, when it can no longer change: every student cell that reaches the budget has
validated there at every seed (or ended before), and every teacher cell has validated past the compute its checkpoint
may use (or ended). The picks are kept in the ledger (a later pass never picks a budget again).

Runs opd_a2l<L><code><band>_<teacher>_<cell>_r<rollouts>_to_<student>_rkl<x>x[_mb<prompts>]_s<steps> under
runs/chess_rl5_<band>/opd/ (rnd_opd.py's names, a seed other than 0 in the cell), rnd_opd.job's command from the
approach-2 bases; PER runs to a one-GPU pod chess-a2l<L>opd-<band>-g<k> on borrowed capacity.

    python drivers/a2_opd.py --state-dir DIR --code-ref SHA --cache MIRROR [--levels 2 3 4] [--bands b1 b2 b3]
        [--cap 80] [--also LEDGER.jsonl] [--no-sync] [--launch]

A call is one pass: per level and band it mirrors the RL records, picks the budgets that are ready, and launches the
picked runs not launched yet while the GPUs in use (this ledger's live pods and --also's) stay within --cap. Without
--launch it prints what it would do and writes nothing (but the mirror). Ledger DIR/a2_opd.json (the code ref, "picks",
"pods", "runs": run -> pod); DIR/a2_opd_pods.jsonl (lines of {"tag", "gpus"}: other drivers' --also).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers import a2_ladder as A, pods, rnd_opd as RO  # noqa: E402
from drivers.opd_waves import groups  # noqa: E402
from files import read_json, write_json  # noqa: E402
from plans import rl_scale_plan as P  # noqa: E402
from plans.opd_plan import KV_GB, VAL_EVERY  # noqa: E402
from reports import curves  # noqa: E402

PAIRS = {"": (("20m", "10m"), ("50m", "10m"), ("50m", "20m")), "m": (("20m", "10m"), ("50m", "10m"), ("50m", "20m")),
         "p": (("20m", "20m"), ("50m", "50m"))}  # kind code: (teacher size, student size)
STEPS = (500, 1000, 1500, 2000)
# training TFLOPs of a distillation step, (teacher, student, prompts a step): the 500-token study's medians (B1-B3, 2027-01-02)
COST = {("20m", "10m", 128): 18.6, ("20m", "10m", 32): 4.0, ("50m", "10m", 128): 26.4, ("50m", "10m", 32): 6.0,
        ("50m", "20m", 128): 34.6, ("50m", "20m", 32): 7.7, ("20m", "20m", 128): 26.7, ("20m", "20m", 32): 5.8,
        ("50m", "50m", 128): 67.0, ("50m", "50m", 16): 7.8}
MARGIN = 1.1  # the estimate's head room: a run that costs more still counts up to its last validation within the budget
FROM_STEP = 4  # a teacher checkpoint has taken 16 updates (the pages' RL frontiers start there)


def is_matched(code, size, teacher):
    """Whether the pair's teacher (or student) of this size starts from its start-matched base."""
    return code == "m" if teacher else code == "p" or (code == "m" and size != "10m")


def kind(level, code):
    return f"a2l{level}{code}"


def cell_mean(rls, run):
    """The seed mean of an RL cell (curves.seed_mean of its seed-0 name), with "done": every seed's run has ended."""
    m = curves.seed_mean(rls, run, A.SEEDS)
    return m and {"score": {st: 100 * v for st, v in m["history"]}, "tf": dict(map(tuple, m["tflops"])),
                  "done": all(curves.done(rls, curves.seeded(run, seed)) for seed in A.SEEDS)}


def rl_arm(rls, level, band, size, matched, over):
    """The student's RL at the budget (its rollout budget / over): (pass@1, TFLOPs, rollouts per update) of its best
    cell there, seed means; None while a cell that reaches the budget has not validated there at every seed."""
    rollouts, arms = P.T5_BUDGET[size] // over, []
    for b in A.QUARTER[size] + A.FULL[size]:
        if A.budget(size, b) < rollouts:
            continue
        m, step = cell_mean(rls, A.name(size, level, matched, band, b)), rollouts // (P.MINIBATCHES * b)
        if not m or (step not in m["tf"] and not m["done"]):
            return None
        if step in m["tf"]:
            arms.append((m["score"][step], m["tf"][step], b))
    return max(arms, key=lambda x: (x[0], -x[1])) if arms else None


def teacher_pick(rls, level, band, size, matched, allow):
    """The teacher's checkpoint within `allow` TFLOPs: (run, rollouts, TFLOPs, pass@1) of the cell whose latest kept
    validation within it has the best seed-mean pass@1 (run: the cell's seed-0 name); ("BASE", 0, 0.0, None) when no
    validation fits; None while a cell has not validated past `allow` at every seed (and has not ended)."""
    best = None
    for b in A.QUARTER[size] + A.FULL[size]:
        run = A.name(size, level, matched, band, b)
        m = cell_mean(rls, run)
        if not m or not (m["done"] or any(tf > allow for tf in m["tf"].values())):
            return None
        steps = [st for st, tf in m["tf"].items() if st >= FROM_STEP and tf <= allow]
        if steps:
            st = max(steps)
            if best is None or (m["score"][st], -m["tf"][st]) > (best[3], -best[2]):
                best = (run, st * P.MINIBATCHES * b, m["tf"][st], m["score"][st])
    return best or ("BASE", 0, 0.0, None)


def batches(student):
    """The prompts a step a student is distilled at: MB and its smaller batch."""
    return RO.MB, RO.T5_SMALL_MB[student]


def pick(rls, level, band, code, teacher, student, over):
    """One budget of one pair: {"C", "rl": [pass@1, rollouts per update], "runs": [{"run", "rollouts", "ttf", "tscore",
    "mb", "steps"}]}, or None while it is not ready."""
    arm = rl_arm(rls, level, band, student, is_matched(code, student, False), over)
    if not arm:
        return None
    runs = {}
    for mb in batches(student):
        for steps in STEPS:
            allow = arm[1] - MARGIN * COST[(teacher, student, mb)] * steps
            if allow < 0:
                continue
            t = teacher_pick(rls, level, band, teacher, is_matched(code, teacher, True), allow)
            if not t:
                return None
            runs[(t[0], t[1], mb)] = {"run": t[0], "rollouts": t[1], "ttf": round(t[2], 1), "tscore": t[3] and round(t[3], 2), "mb": mb, "steps": steps}
    return {"C": round(arm[1], 1), "rl": [round(arm[0], 2), arm[2]], "runs": list(runs.values())}


def base(level, code, size, teacher):
    return A.base(level, size, is_matched(code, size, teacher))


def pair(level, code, band, teacher, run, rollouts, student, mb):
    """rnd_opd.pair's name of the approach-2 kind."""
    return RO.pair(band, teacher, run, rollouts, student, mb, kind(level, code))


def job(level, code, band, teacher, run, rollouts, student, steps, mb):
    """rnd_opd.job's run from the approach-2 models: the teacher's checkpoint at `rollouts` of its RL run `run` (its base
    when run is BASE) into the student's base, `steps` steps at mb prompts a step."""
    data, name = P.t5_data(band), f"{pair(level, code, band, teacher, run, rollouts, student, mb)}_s{steps}"
    ckpt = base(level, code, teacher, True) if run == "BASE" else f"runs/{data}/rls/{run}/ckpts/r{rollouts:08d}"
    out, start = f"runs/{data}/opd/{name}", base(level, code, student, False)
    return {"run": out, "done": "COMPLETE.json", "inputs": [start, ckpt], "share": 1.0, "gpus": 1, "cmds": [[
        "fastrl.py", "--base", start, "--teacher", ckpt, "--data", f"data/{data}", "--out", out, "--batch", str(mb),
        "--minibatches", "1", "--n", "1", "--micro", str(RO.MICRO[student]), "--lr", f"{RO.rate(student, mb) * RO.LR[student]:g}", "--seed", "0",
        "--steps", str(steps), "--val-rollouts", str(VAL_EVERY * mb), "--val-n", "32", "--save-val-ckpts",
        "--warmup-updates", str(P.WU), "--patience", "1000000", "--collapse", "0.5", "--fast", "--decode-mem-gb", str(KV_GB),
        "--distill-loss", "rkl", "--wandb-project", "synth-chess-opd", "--wandb-id", name]]}


def key(level, band, code, teacher, student, over):
    return f"l{level}/{band}/{code or 'base'}/{teacher}>{student}/{over}"


def jobs_of(level, code, band, teacher, student, entry):
    """The runs of a picked budget: each of its checkpoints from every seed (a base teacher once)."""
    out = []
    for r in entry["runs"]:
        for run in ["BASE"] if r["run"] == "BASE" else [curves.seeded(r["run"], seed) for seed in A.SEEDS]:
            out.append(job(level, code, band, teacher, run, r["rollouts"], student, r["steps"], r["mb"]))
    return out


def due_jobs(level, band, cache, ledger, sync):
    """The level and band's runs to launch now: the budgets that are ready are picked (into the ledger's picks), and the
    picked runs come back that are not launched, a pair's checkpoint and batch once (to the most steps asked for;
    not again when it is launched to at least as many)."""
    rls = curves.mirror(cache, P.t5_data(band), "rls", [f"*_a2l*_{band.upper()}_*"], sync=sync)  # every level's: one sync a band
    want = {}
    for code, pairs in PAIRS.items():
        for teacher, student in pairs:
            for over in A.BUDGETS:
                k = key(level, band, code, teacher, student, over)
                if k not in ledger["picks"]:
                    entry = pick(rls, level, band, code, teacher, student, over)
                    if not entry:
                        continue
                    ledger["picks"][k] = entry
                for j in jobs_of(level, code, band, teacher, student, ledger["picks"][k]):
                    stem, steps = j["run"].rsplit("/", 1)[1].rsplit("_s", 1)
                    if int(steps) > want.get(stem, (0, None))[0]:
                        want[stem] = (int(steps), j)
    had = {}
    for name in ledger["runs"]:
        stem, steps = name.rsplit("_s", 1)
        had[stem] = max(had.get(stem, 0), int(steps))
    return [j for stem, (steps, j) in want.items() if steps > had.get(stem, 0)]


def in_use(ledger, also):
    """GPUs of the pods whose supervisor is up: this ledger's and `also`'s."""
    mine = [(pod["tag"], pod["gpus"]) for pod in ledger["pods"]]
    return sum(gpus for tag, gpus in dict(mine + also).items() if pods.alive(tag))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dir", required=True, help="where the plans and the ledger go; must exist")
    ap.add_argument("--code-ref", required=True, help="the commit of the main checkout the pods run")
    ap.add_argument("--cache", required=True, help="the local mirror of S3 runs/")
    ap.add_argument("--levels", nargs="+", type=int, default=list(A.LEVELS), choices=A.LEVELS)
    ap.add_argument("--bands", nargs="+", default=list(P.RND_BANDS), choices=P.RND_BANDS)
    ap.add_argument("--cap", type=int, default=A.CAP, help="GPUs in use at most, with the --also pods")
    ap.add_argument("--also", action="append", default=[], help="a jsonl ledger of other pods that count towards the cap")
    ap.add_argument("--no-sync", action="store_true", help="read the mirror as it is")
    ap.add_argument("--launch", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.state_dir):
        ap.error(f"--state-dir {a.state_dir} is not a directory")
    d = os.path.abspath(a.state_dir)
    path = f"{d}/a2_opd.json"
    ledger = read_json(path) if os.path.exists(path) else {"code": a.code_ref, "picks": {}, "pods": [], "runs": {}}
    if ledger["code"] != a.code_ref:
        sys.exit(f"{path} was launched at code {ledger['code']}, not {a.code_ref}")
    also = [(row["tag"], row["gpus"]) for name in a.also if os.path.exists(name) for row in map(json.loads, open(name))]
    used, failed = in_use(ledger, also), []
    for level in a.levels:
        for band in a.bands:
            before = len(ledger["picks"])
            jobs = due_jobs(level, band, a.cache, ledger, not a.no_sync and level == a.levels[0])
            if a.launch and len(ledger["picks"]) > before:
                write_json(path, ledger)
            mine = sum(k.startswith(f"l{level}/{band}/") for k in ledger["picks"])
            print(f"level {level} {band}: {mine} of {sum(map(len, PAIRS.values())) * len(A.BUDGETS)} budgets picked, {len(jobs)} runs due; {used} of {a.cap} GPUs in use")
            for g in groups(jobs, RO.PER):
                word = f"chess-a2l{level}opd-{band}-g"
                tag, names = f"{word}{sum(pod['tag'].startswith(word) for pod in ledger['pods'])}", [j["run"].rsplit("/", 1)[1] for j in g]
                fits = used < a.cap
                if not fits or not a.launch:
                    print(f"  {'would launch' if fits else 'waits for a GPU'}: " + " ".join(names))
                    used += fits
                    continue
                plan = f"{d}/plans/{tag}.json"
                os.makedirs(f"{d}/plans", exist_ok=True)
                write_json(plan, {"data": [P.t5_data(band)], "jobs": g})
                rc, line = pods.launch(tag, plan, 1, True, a.code_ref)
                print(f"  {tag}: {line[:100]}")
                if rc:
                    failed.append(tag)
                    continue
                used += 1
                ledger["pods"].append({"tag": tag, "level": level, "band": band, "gpus": 1, "launched": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())})
                ledger["runs"].update({name: tag for name in names})
                write_json(path, ledger)
                with open(f"{d}/a2_opd_pods.jsonl", "a") as f:
                    f.write(json.dumps({"tag": tag, "gpus": 1}) + "\n")
    if failed:
        sys.exit(f"not submitted: {' '.join(failed)}: the next pass tries their runs again")


if __name__ == "__main__":
    main()
