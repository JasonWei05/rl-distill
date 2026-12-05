"""On-policy distillation (fastrl --teacher) launched in waves while the teachers' RL ladder trains: a call launches the
runs whose teacher checkpoints are final (pick_teachers.py: the size's starting model, its first saved checkpoint and
the best checkpoint in every 2x bin of RL TFLOPs) and that the launch ledger does not list yet.

Recipe: B1's (plans/opd_plan.py) for 500 steps on the band's data. One sample per prompt and one update per step, 32 and
128 prompts per step, twice the student's RL rate after a 10-update warmup, validation (300 puzzles x 32 samples) every
25 steps with the weights kept.

  kind     teachers: the checkpoints of                    students                                     ledger
  b2, b3,  the band's RL ladder (pack_ladder.py),          the 5B base of every smaller size            launched.json
  b4       50m / 100m / 200m
  b3fkl    the forward-KL students' B3 ladder              the 20m 5B base and the smaller              launched.json
           (pack_ladder.py --fkl)                          forward-KL students
  b3same   the B3 ladder's 50m and 100m                    the forward-KL student of the teacher's      launched_same.json
                                                           size: the same-size control
  b3long, b3rkl, b3hyb, b3cos, b3lr   the under-training ablations: six of b3same's 128-prompt runs       launched_ablation.json
           (ABLATED), each as <run>_<suffix> with the flags of ABLATIONS changed; two per GPU

Models are named as in the run names: <size>5B is the size's 5B base, <size>fkl its forward-KL student (the base
distilled from the 20m 5B base, drivers/fkl_local.py). A run is runs/chess_rlb_<band>full/opd/opd_<b2|b3|b4|b3fkl>_
<teacher>_<base | its RL cell and rollouts>_to_<student>_mb<prompts>.

Packing: one-GPU groups (groups), each a one-GPU pod queued on both capacity pools, chess-opd-<kind>w<wave>-g<k>
(borrowing) and -d<k> (dedicated); racer.py cancels the copy that starts second.

    python drivers/opd_waves.py b3fkl --state-dir DIR --code-ref SHA --runs DIR/runs.json --cache CACHE [--sync] [--init] [--launch]

--runs is the launch ledger of the teachers' ladder and --cache the local mirror of S3 runs/ (the pages' --cache); the
ablations take neither. Without --launch the call prints the picks and the new runs from the mirror of the ladder's
records as it is (--sync refreshes it from S3 first) and writes nothing. With --launch it syncs the mirror, writes the
picks to DIR/teachers.json (b3same: teachers_same.json; the pages read them), the group plans to DIR/plans/<pod
prefix>p<k>.json, starts the pods and a racer.py (its output in DIR/race_<pod prefix>.out, its log DIR/race_<pod
prefix>.log), and adds the wave to the ledger.

The ledger must exist and be the kind's (b2, b3, b4 and b3fkl all call theirs launched.json): a missing or foreign one
would mean every run is new, so only --init starts one. A wave's plans without its ledger entry are a launch that was
interrupted, and --launch refuses (the launcher would replace the supervisors of its pods while their jobs run on). So
is a wave any of whose tags has a supervisor state dir: the ledger is behind its pods, and --launch stops before it copies
a run dir, writes a plan or submits a pod. A tag the launcher did not accept (its COMPLETE marker exists, the upload failed, or its supervisor is up: pods.launch)
is named and the call exits non-zero; a group neither copy of which was accepted is not recorded, so its runs are new
again for the next wave.

The pods run --code-ref, whose fastrl.py must know every flag of the kind: --teacher from 2297c88e, --distill-loss from
625bbc50, --off-policy-steps from 5252d9b3, --lr-decay from 86e2d561.

While a ladder trains, a loop repeats the call (and the page build, reports/matched_report.py, after it):

    while :; do timeout 1200 python drivers/opd_waves.py b3fkl ... --launch >> DIR/autorun.log 2>&1; sleep 1800; done

What was launched, wave by wave, and where those launches differ from this file: ledgers/README.md.
"""
import argparse
import collections
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers import paths, pods  # noqa: E402
from drivers.pick_teachers import picks, show  # noqa: E402
from files import read_json, write_json  # noqa: E402
from plans.opd_plan import KV_GB, MBS, NODE_MICRO, OPD_LR, VAL_EVERY  # noqa: E402
from plans.rl_scale_plan import WU, f_base  # noqa: E402
from reports.curves import mirror  # noqa: E402

STEPS = 500
# band: the data chess_rlb_<band>full; tag: opd_<tag>_ starts the run names; teachers: the teacher models are <size><teachers>
# and their ladder's runs <size>_<teachers>_<BAND>_...; students: teacher size -> student models; ledger: its file in the
# state dir; per: runs per GPU
Kind = collections.namedtuple("Kind", "band tag teachers students ledger per")
BASES = {"50m": ("20m5B",), "100m": ("20m5B", "50m5B"), "200m": ("20m5B", "50m5B", "100m5B")}
FKLS = {"50m": ("20m5B",), "100m": ("20m5B", "50mfkl"), "200m": ("20m5B", "50mfkl", "100mfkl")}
SAME = {"50m": ("50mfkl",), "100m": ("100mfkl",)}
# The same-size runs the ablations vary, as (teacher run, rollouts): the base, a mid and the strongest checkpoint per size.
ABLATED = {"50m": [("BASE", 0), ("50m_5B_B3_b32x4_n16_lr5.66e-05_lv", 655360), ("50m_5B_B3_b32x4_n16_lr5.66e-05_lv", 4194304)],
           "100m": [("BASE", 0), ("100m_5B_B3_b8x4_n16_lr5.66e-05_lv", 327680), ("100m_5B_B3_b16x4_n16_lr5.66e-05_lv", 2097152)]}
# kind: [(run-name suffix, the fastrl flags it changes: a string is the new value, a number that multiple of the run's)].
# reports/ablation_report.py draws every variant listed here.
ABLATIONS = {
    "b3long": [("s2000", {"--steps": "2000"})],  # the finished 500-step run continued (constant rate: as one 2,000-step run)
    "b3rkl": [("rkl", {"--distill-loss": "rkl"})],  # the exact full-vocabulary reverse KL instead of the sampled-token gradient
    # N steps of forward KL on the teacher's own samples, then reverse KL on the student's, the warmup in each phase
    "b3hyb": [(f"off{n}", {"--distill-loss": "rkl", "--off-policy-steps": str(n), "--steps": "1000"}) for n in (200, 500)],
    "b3cos": [("rkl_cos", {"--distill-loss": "rkl", "--lr-decay": "0.1"})],  # the rate on a cosine to 10% at step 500
    "b3lr": [(f"rkl_lr{m}x", {"--distill-loss": "rkl", "--lr": m}) for m in (2, 4, 8, 15)],
}
CONTINUED = "s2000"  # this suffix's runs resume the original run: its S3 run dir is copied to the new name first
KINDS = {**{b: Kind(b, b, "5B", BASES, "launched.json", 5) for b in ("b2", "b3", "b4")},
         "b3fkl": Kind("b3", "b3fkl", "fkl", FKLS, "launched.json", 5),
         "b3same": Kind("b3", "b3fkl", "5B", SAME, "launched_same.json", 5),
         **{kind: Kind("b3", "b3fkl", "5B", SAME, "launched_ablation.json", 2) for kind in ABLATIONS}}


def base(model):
    """A model's S3 dir."""
    return f"chess/bases/fkl20m_{model[:-3]}_5B" if model.endswith("fkl") else f_base(model[:-2])


def job(kind, teacher, run, rollouts, student, mb):
    """One distillation run of `kind`: the model `teacher` at `rollouts` of its RL run `run` (the model itself when run is
    BASE) into the model `student`, mb prompts per step."""
    k, size = KINDS[kind], re.match(r"\d+m", student).group()
    data = f"chess_rlb_{k.band}full"
    cell = "base" if run == "BASE" else "{}_lr{}_r{:08d}".format(*re.search(r"_(b\d+x4)_n16_lr([0-9.e-]+)_lv$", run).groups(), rollouts)
    name = f"opd_{k.tag}_{teacher}_{cell}_to_{student}_mb{mb}"
    ckpt = base(teacher) if run == "BASE" else f"runs/{data}/rls/{run}/ckpts/r{rollouts:08d}"
    out = f"runs/{data}/opd/{name}"
    return {"run": out, "done": "COMPLETE.json", "inputs": [base(student), ckpt], "share": 1.0, "gpus": 1, "cmds": [[
        "fastrl.py", "--base", base(student), "--teacher", ckpt, "--data", f"data/{data}", "--out", out, "--batch", str(mb),
        "--minibatches", "1", "--n", "1", "--micro", str(NODE_MICRO[size]), "--lr", f"{OPD_LR[size]:g}", "--seed", "0",
        "--steps", str(STEPS), "--val-rollouts", str(VAL_EVERY * mb), "--val-n", "32", "--save-val-ckpts",
        "--warmup-updates", str(WU), "--patience", "1000000", "--collapse", "0.5", "--fast", "--decode-mem-gb", str(KV_GB),
        "--wandb-project", "synth-chess-opd", "--wandb-id", name]]}


def variant(j, suffix, flags):
    """Job j as <run>_<suffix> (run dir and W&B id) with its fastrl flags changed; a flag the command lacks is added."""
    old = j["run"].rsplit("/", 1)[1]
    cmd = [x.replace(old, f"{old}_{suffix}") for x in j["cmds"][0]]
    for flag, value in flags.items():
        if not isinstance(value, str):
            value = f"{value * float(cmd[cmd.index(flag) + 1]):.6g}"
        if flag in cmd:
            cmd[cmd.index(flag) + 1] = value
        else:
            cmd += [flag, value]
    return {**j, "run": f"{j['run']}_{suffix}", "cmds": [cmd]}


def new_runs(kind, table, launched):
    """The jobs of the kind's next wave: every (final teacher, student, prompts per step), and for an ablation every
    variant of it, whose run is not in `launched`. table: teacher size -> [(run | "BASE", rollouts, ..., final)]."""
    k = KINDS[kind]
    jobs = [job(kind, t + k.teachers, run, r, s, mb) for t in k.students for run, r, *_, final in table[t] if final
            for s in k.students[t] for mb in ((128,) if kind in ABLATIONS else MBS)]
    if kind in ABLATIONS:
        jobs = [variant(j, suffix, flags) for j in jobs for suffix, flags in ABLATIONS[kind]]
    return [j for j in jobs if j["run"] not in launched]


def groups(jobs, per):
    """The jobs dealt into one-GPU groups, each job's share set to 1 / its group's size: runs with a 200m teacher three per
    GPU, the others `per` per GPU; the costliest first (student size, twice at 128 prompts), each into the lightest group
    with room; at most one 100m student per group."""
    sizes = lambda j: re.search(r"/opd_[^_]+_(\d+m).*_to_(\d+m)", j["run"]).groups()  # (teacher, student)
    cost = lambda j: {"100m": 3, "50m": 2, "20m": 1}[sizes(j)[1]] * (2 if "_mb128" in j["run"] else 1)
    out = []
    for heavy, n in ((True, 3), (False, per)):
        sub = [j for j in jobs if (sizes(j)[0] == "200m") == heavy]
        g = [[] for _ in range(-(-len(sub) // n))]
        for j in sorted(sub, key=lambda j: -cost(j)):
            ok = [x for x in g if len(x) < n and not (sizes(j)[1] == "100m" and any(sizes(y)[1] == "100m" for y in x))] or [g.append([]) or g[-1]]
            min(ok, key=lambda x: sum(map(cost, x))).append(j)
        out += [x for x in g if x]
    for x in out:
        for j in x:
            j["share"] = 1 / len(x)
    return out


def launch(kind, new, G, led, ledger, d, code_ref):
    """Queue each group of G on both pools, start the pairs' race watcher and add the wave to the ledger (led: its
    contents, ledger: its path)."""
    w = len(led["waves"])
    prefix = f"chess-opd-{kind}w{w}-"
    plans = [f"{d}/plans/{prefix}p{k}.json" for k in range(len(G))]
    if os.path.exists(plans[0]):
        sys.exit(f"{plans[0]} exists and {ledger} has no wave {w}: its launch was interrupted. Cancel the {prefix}* pods that "
                 "exist and remove these plans, or add the wave to the ledger")
    known = pods.known([f"{prefix}{side}{k}" for k in range(len(G)) for side in "gd"])
    if known:  # before a run dir is copied, a plan written or a pod submitted
        sys.exit(f"wave {w}: {' '.join(known)} were launched before (a supervisor state dir exists): {ledger} is behind its pods")
    for j in new:
        if j["run"].endswith("_" + CONTINUED):  # without the completion marker, W&B files, log and validation checkpoints
            subprocess.run(["aws", "s3", "sync", "--only-show-errors", f"{paths.S3}/{j['run'][:-len(CONTINUED) - 1]}", f"{paths.S3}/{j['run']}",
                            "--exclude", "COMPLETE.json", "--exclude", "wandb/*", "--exclude", "job.log", "--exclude", "ckpts/*"],
                           env=pods.env(AWS_PROFILE="ml-worker"), check=True)  # the instance role cannot write the study's S3 root
    os.makedirs(f"{d}/plans", exist_ok=True)
    for plan, g in zip(plans, G):
        write_json(plan, {"data": [f"chess_rlb_{KINDS[kind].band}full"], "jobs": g})
    sent, failed = set(), []
    for k, plan in enumerate(plans):
        for side, borrow in (("g", True), ("d", False)):
            rc, line = pods.launch(f"{prefix}{side}{k}", plan, 1, borrow, code_ref)
            print(" ", line[:90])
            if rc:
                failed.append(f"{prefix}{side}{k}")
            else:
                sent.add(k)
    if not sent:  # nothing to record or watch: without its plans the next call launches the wave again
        for plan in plans:
            os.remove(plan)
        sys.exit(f"wave {w}: no pod was submitted ({' '.join(failed)})")
    with open(f"{d}/race_{prefix.rstrip('-')}.out", "w") as out:
        subprocess.Popen(["setsid", "nohup", sys.executable, os.path.join(paths.SYNTH, "drivers", "racer.py"), "--state-dir", d,
                          "--prefix", prefix, "--pairs", str(len(G)), "--launch"], stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    runs = {j["run"] for k in sent for j in G[k]}
    led["runs"] += [j["run"] for j in new if j["run"] in runs]
    led["waves"].append({"wave": w, "prefix": prefix, "pods": len(sent), "runs": len(runs), "code": code_ref,
                         "time": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())})
    write_json(ledger, led)
    print(f"wave {w}: {len(runs)} runs in {len(sent)} one-GPU pods")
    if failed:
        sys.exit(f"wave {w}: not submitted: {' '.join(failed)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=KINDS)
    ap.add_argument("--state-dir", required=True, help="where the ledger, the picks and the plans are; must exist")
    ap.add_argument("--code-ref", required=True, help="the commit of the main checkout the pods run")
    ap.add_argument("--runs", help="the launch ledger of the teachers' RL ladder (every kind but the ablations)")
    ap.add_argument("--cache", help="the local mirror of S3 runs/, the pages' --cache (every kind but the ablations)")
    ap.add_argument("--sync", action="store_true", help="refresh the mirror from S3 first (--launch always does)")
    ap.add_argument("--init", action="store_true", help="start a new ledger")
    ap.add_argument("--launch", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.state_dir):
        ap.error(f"--state-dir {a.state_dir} is not a directory")
    k, d = KINDS[a.kind], os.path.abspath(a.state_dir)
    ledger = f"{d}/{k.ledger}"
    if os.path.exists(ledger) and a.init:
        sys.exit(f"{ledger} exists: --init would start it over")
    if not os.path.exists(ledger) and not a.init:
        sys.exit(f"no {ledger}: without the ledger every run would be launched again; --init starts a new one")
    led = {"runs": [], "waves": []} if a.init else read_json(ledger)
    if not all(f"/chess_rlb_{k.band}full/opd/opd_{k.tag}_" in r for r in led["runs"]):
        sys.exit(f"{ledger} is another kind's ledger: its runs are not all opd_{k.tag}_* of chess_rlb_{k.band}full")
    if a.kind in ABLATIONS:
        table = {size: [(run, r, True) for run, r in ts] for size, ts in ABLATED.items()}
    else:
        if not a.runs or not a.cache:
            ap.error(f"{a.kind} needs --runs and --cache")
        planned, ladder = [r for r in read_json(a.runs)["runs"] if r["size"] in k.students], f"_{k.teachers}_{k.band.upper()}_"
        if not planned or not all(ladder in r["run"] for r in planned):  # another ladder's runs would name the wrong teachers
            sys.exit(f"{a.runs} is not the ledger of the <size>{ladder}* ladder")
        root = mirror(a.cache, f"chess_rlb_{k.band}full", "rls", [f"*{ladder}*"], sync=a.launch or a.sync)
        table = {t: picks([r["run"] for r in planned if r["size"] == t], root) for t in k.students}
        for t, ps in table.items():
            show(t, ps)
        if a.launch:
            write_json(f"{d}/{k.ledger.replace('launched', 'teachers')}", {t: [list(p) for p in ps] for t, ps in table.items()})
    new = new_runs(a.kind, table, led["runs"])
    G = groups(new, k.per)
    print(f"new runs: {len(new)} in {len(G)} one-GPU groups")
    if not a.launch:
        return
    if a.init:
        write_json(ledger, led)
    if G:
        launch(a.kind, new, G, led, ledger, d, a.code_ref)


if __name__ == "__main__":
    main()
