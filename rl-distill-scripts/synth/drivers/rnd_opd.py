"""Reverse-KL distillation of the rounded-law RL ladders' teachers into the smaller rounded-law bases, launched in passes
under a GPU cap while the ladders train (drivers/rnd_ladder.py; the distillation half of RL against distillation on the
2^20-puzzle bands).

Teachers: pick_teachers.py's picks of the 50m, 100m and 200m of a band's ladder (the base, the first checkpoint, the
best checkpoint in every 2x bin of RL TFLOPs), each once it is final; the first checkpoint about equal in compute across
the sizes (rl_scale_plan.RND_FIRST: 4,096 rollouts of the 50m, 2,048 of the 100m, 1,024 of the 200m) and the bins from
1.25k TFLOPs up (RND_LOW). Students: the rounded-law base of every
smaller size (rl_scale_plan.rnd_base).

Recipe (the redone B1-B3 comparisons' "rkl4x"): fastrl --teacher --distill-loss rkl, the exact full-vocabulary reverse
KL, at 4x the on-policy distillation rate (plans/opd_plan.py OPD_LR: 6.4e-4 for the 20m, 4.52e-4 for the 50m and 100m),
128 prompts a step, one sample per prompt, one update per step, a 10-update warmup then a constant rate; validation
(300 puzzles x 32 samples: val/score, and val/rkl from code a9c713af on) every 25 steps with the weights kept.

Smaller batches for the cheap teachers (user, 2026-12-14 and 12-15; mbs), each a run of its own next to the 128-prompt
one: from a base teacher, and from a teacher of its size's two smallest RL batches (those equal in compute to the 20m's
RL at 32 or 64 rollouts an update, a size costing about twice the one before: the 50m at 16 or 32, the 100m at 8 or 16,
the 200m at 4 or 8), the batch of the student's own smallest RL rung as well: 32 prompts a step into the 20m, 16 into
the 50m, 8 into the 100m (the user, 12-15: no less than 32 into the 20m, than 16 into the 50m). So a distilled student
has points where its own RL's smallest batches do. The same recipe at its own rate (rate, SMALL_X: 2x OPD_LR for the
20m and the 50m, the user's; 0.25x for the 100m at 8); runs named _rkl<rate>x_mb<prompts>. The runs at other rates or
batches (at the 4x rate the smaller batches fell below the student's start; then 8 prompts into the 20m and the 50m at
0.25x) are no pair's run.

Stages of 500 steps. A pair's first run is <pair>_s500; once a stage is complete with its best validation in its last
200 steps, the next continues it for 500 more as <pair>_s<steps> (its S3 run dir copied to the new name first, without
the completion marker, W&B files, log and validation checkpoints), up to 2,000 steps. A pair:
runs/chess_rlm_<band>/opd/opd_rnd<band>_<teacher>_<base | cell_r<rollouts>>_to_<student>_rkl4x[_mb<prompts>] (_mb for a
batch other than 128).

Packing: one-GPU pods on borrowed capacity (or dedicated: --dedicated), chess-rndopd-<band>-g<k>, a band's new runs dealt as opd_waves.py deals them
(five to a GPU, three with a 200m teacher, at most one 100m student).

--matched (user 2026-12-15): the start-matched comparison instead. --ladder is the start-matched ladder's ledger
(drivers/rnd_ladder.py --matched): the teachers are the picks of its 50m, 100m and 200m runs (<size>_rndfkl_<BAND>_...)
and, as each size's base teacher, its start-matched base (rl_scale_plan.rndfkl_base: the forward-KL student of the
20m); the students are the start-matched bases of the smaller sizes (the 20m's is its rounded-law base). The same
recipe, batches and stages; pairs opd_rndfkl<band>_..., pods chess-rndfklopd-<band>-g<k>. Its state dir is its own.

--rerun LEDGER ... (user 2026-12-17: the distillations the keep-pad reruns change are done again): the teachers are
picked from the ladder with every rerun in its first run's place (rl_scale_plan.with_reruns; LEDGER: drivers/
rnd_ladder.py --rerun's, whose pods count towards the cap as the ladder's do), so a pick is a rerun's checkpoint, or a
first run's that the reruns made the best of its bin. Its pairs are named with the reruns' word, opd_rndkp<band>_...
(--matched: opd_rndfklkp<band>_...), pods chess-rndkpopd-<band>-g<k> (chess-rndfklkpopd-<band>-g<k>), and sample
with fastrl --keep-pad as the reruns do: every token the student samples is in the loss. --earlier LEDGER ...: the
ledgers (rnd_opd.json) of the distillations launched before from the ladder as it was; a pick that is still the same
checkpoint of a first run is distilled already under its opd_rnd<band>_... name and is not launched again (a rerun's
checkpoint shares its first run's cell and rollouts in that name, and is launched). The state dir is the redo's own.

    python drivers/rnd_opd.py --state-dir DIR --code-ref SHA --ladder DIR/rnd_ladder.json --cache CACHE [--cap 32]
        [--dedicated 0] [--also LEDGER.jsonl] [--no-sync] [--matched] [--rerun LEDGER ...] [--earlier LEDGER ...] [--launch]

A call is one pass: it mirrors the ladders' and the distillations' records into --cache (not with --no-sync), and lists
the runs that are due: the first stage of every final pick's pairs and the continuations. Without --launch it prints
them and writes nothing. With it, it launches their pods while the GPUs in use stay within --cap (in use: the pods of
--ladder, of this driver's ledger and of the --also ledgers whose supervisor is up), writing each pod's plan to
DIR/plans/ and recording it in the ledger DIR/rnd_opd.json (the code ref, the pods, every launched run) and in
DIR/rnd_opd_pods.jsonl (lines of {"tag", "gpus"}: rnd_ladder.py's --also). A run in the ledger is never launched again.
--dedicated N (user, 2026-12-15): once --cap is reached, pods launch on dedicated capacity instead (no borrowing), up to
N GPUs of them in use; the ledger marks them ("borrow": false) and they are not in rnd_opd_pods.jsonl, so neither
--cap nor rnd_ladder.py's cap counts them.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers import paths, pods  # noqa: E402
from drivers.opd_waves import groups  # noqa: E402
from drivers.pick_teachers import picks  # noqa: E402
from files import read_json, write_json  # noqa: E402
from plans.opd_plan import KV_GB, NODE_MICRO, OPD_LR, VAL_EVERY  # noqa: E402
from plans.rl_scale_plan import RND_BANDS, RND_FIRST, RND_KP, RND_LOW, WU, rnd_base, rnd_in_range, rndfkl_base, with_reruns  # noqa: E402
from reports import curves  # noqa: E402

STAGE, MAX_STEPS, LATE = 500, 2000, 200  # steps of a stage, of a run at most; a best this late continues the run
MB, LR_X, PER, CAP = 128, 4, 5, 32  # prompts a step, the rate over OPD_LR, runs per GPU, the study's GPUs
STUDENTS = {"50m": ("20m",), "100m": ("20m", "50m"), "200m": ("20m", "50m", "100m")}  # teacher size: student sizes
SIZES = ("20m", "50m", "100m", "200m")  # a size costs about twice the one before per rollout
SMALL = (32, 64)  # the 20m's two smallest RL batches (rollouts an update)
SMALL_X = {"20m": 2, "50m": 2, "100m": 0.25}  # the rate over OPD_LR at the student's smaller batch (rate)
BASES = {"rnd": rnd_base, "rndfkl": rndfkl_base}  # kind (the ladder's run-name word): a size's base; rndfkl: --matched
BASES.update({RND_KP[kind]: base for kind, base in list(BASES.items())})  # --rerun: the reruns' word names the pairs


def mbs(teacher, run, student):
    """The pair's distillation batches (prompts a step), each a run: MB always; and from a base teacher or a teacher of
    its size's two smallest RL batches (SMALL halved per size above the 20m: the 50m at 16 or 32 rollouts an update, the
    100m at 8 or 16, the 200m at 4 or 8) the student's own smallest RL batch as well (32 halved per size above the 20m:
    32, 16, 8), the smallest batch a student is distilled at."""
    if run != "BASE":
        p, n = map(int, re.search(r"_b(\d+)x4_n(\d+)_", run).groups())
        if p * n not in [b >> SIZES.index(teacher) for b in SMALL]:
            return (MB,)
    return MB, SMALL[0] >> SIZES.index(student)


def rate(student, mb):
    """The rate over OPD_LR at mb prompts a step: LR_X at MB, SMALL_X at the student's smaller batch. At LR_X the
    smaller batches fell below the student's start (B2, 2026-12-14: the 20m from the 200m's base at 8 prompts 26.3 ->
    17.6, the 50m 51.1 -> 42.2, the 100m 58.9 -> 45.3 in 500 steps; at 32 prompts from the 200m at 1,024 rollouts the 20m
    ended at 26.4 where the 128-prompt run reached 38.9). In proportion to the batch (0.25x at 8 prompts) the same three
    rose (28.5, 55.7, 63.0 after 50 steps): the 100m's rate. The 20m at 32 and the 50m at 16: 2x (user, 2026-12-15)."""
    return LR_X if mb == MB else SMALL_X[student]


def pair(band, teacher, run, rollouts, student, mb=MB, kind="rnd"):
    """A pair's run-name stem: the teacher size's checkpoint at `rollouts` of its RL run `run` (its base when run is
    BASE) into the student size's base, at mb prompts a step. kind: the ladder's (BASES), or with --rerun its reruns'."""
    cell = "base" if run == "BASE" else f"{curves.teacher_cell(run)}_r{rollouts:08d}"
    return f"opd_{kind}{band}_{teacher}_{cell}_to_{student}_rkl{rate(student, mb):g}x" + (f"_mb{mb}" if mb != MB else "")


def job(band, teacher, run, rollouts, student, steps, mb=MB, kind="rnd"):
    """The pair's run to `steps` steps (past the first stage: the earlier stage's run dir, copied, resumed). A pair of
    the reruns' kind (--rerun) samples with fastrl --keep-pad."""
    data, name, base = f"chess_rlm_{band}", f"{pair(band, teacher, run, rollouts, student, mb, kind)}_s{steps}", BASES[kind]
    ckpt = base(teacher) if run == "BASE" else f"runs/{data}/rls/{run}/ckpts/r{rollouts:08d}"
    out = f"runs/{data}/opd/{name}"
    return {"run": out, "done": "COMPLETE.json", "inputs": [base(student), ckpt], "share": 1.0, "gpus": 1, "cmds": [[
        "fastrl.py", "--base", base(student), "--teacher", ckpt, "--data", f"data/{data}", "--out", out, "--batch", str(mb),
        "--minibatches", "1", "--n", "1", "--micro", str(NODE_MICRO[student]), "--lr", f"{rate(student, mb) * OPD_LR[student]:g}", "--seed", "0",
        "--steps", str(steps), "--val-rollouts", str(VAL_EVERY * mb), "--val-n", "32", "--save-val-ckpts",
        "--warmup-updates", str(WU), "--patience", "1000000", "--collapse", "0.5", "--fast", "--decode-mem-gb", str(KV_GB),
        "--distill-loss", "rkl", "--wandb-project", "synth-chess-opd", "--wandb-id", name,
        *(["--keep-pad"] if kind in RND_KP.values() else [])]]}


def due(root, stem, launched):
    """The steps of the pair's run to launch now, or None: its first stage; or, once its last launched stage is complete
    with its best validation in that stage's last LATE steps, the next one. root: the mirror of the band's opd runs;
    launched: the run names of the ledger."""
    last = max((s for s in range(STAGE, MAX_STEPS + 1, STAGE) if f"{stem}_s{s}" in launched), default=0)
    if not last:
        return STAGE
    name = f"{stem}_s{last}"
    late = curves.done(root, name) and curves.best(root, name)["best_step"] > last - LATE
    return last + STAGE if late and last < MAX_STEPS else None


def due_jobs(band, ladder, cache, launched, sync, only=None, kind="rnd", rerun=False, earlier=()):
    """The band's runs to launch now, from the ladder's ledger and the mirrors of its RL and distillation records; of the
    batches `only` (prompts a step) when given: the other batches' runs are held back. kind: the ladder's (BASES).
    rerun: the ladder holds reruns in their first runs' places (with_reruns), the pairs are named with the reruns' word,
    and a pick that is no rerun's checkpoint and whose first stage is in `earlier` (the run names launched before from
    the ladder as it was) is distilled already."""
    data, kinds = f"chess_rlm_{band}", (kind, RND_KP[kind]) if rerun else (kind,)
    rls = curves.mirror(cache, data, "rls", [f"*_{k}_{band.upper()}_*" for k in kinds], sync)
    opd = curves.mirror(cache, data, "opd", [f"opd_{k}{band}_*" for k in kinds], sync)
    planned = [row for pod in ladder["pods"] if pod["band"] == band for row in pod["rows"] if rnd_in_range(row["size"], row["B"])]  # the equal ladders
    jobs = []
    for teacher, students in STUDENTS.items():
        for run, rollouts, *_, final in picks([r["run"] for r in planned if r["size"] == teacher], rls, RND_FIRST[teacher], RND_LOW):
            for student, mb in [(s, mb) for s in students if final for mb in mbs(teacher, run, s) if not only or mb in only]:
                if f"_{kinds[-1]}_" not in run and f"{pair(band, teacher, run, rollouts, student, mb, kind)}_s{STAGE}" in earlier:
                    continue  # the same checkpoint (a first run's, or the base) as before: distilled already
                steps = due(opd, pair(band, teacher, run, rollouts, student, mb, kinds[-1]), launched)
                if steps:
                    jobs.append(job(band, teacher, run, rollouts, student, steps, mb, kinds[-1]))
    return jobs


def in_use(ladder, ledger, also):
    """GPUs of the borrowed pods whose supervisor is up: the ladder's, this ledger's and `also`'s (a pod that is in two
    of them, as a rerun's pod is in the ladder with reruns and in its own --also file, counts once)."""
    mine = [(pod["tag"], pod["gpus"]) for pod in ladder["pods"] + ledger["pods"] if pod["launched"] and pod.get("borrow", True)]
    return sum(gpus for tag, gpus in dict(mine + also).items() if pods.alive(tag))


def dedicated(ledger):
    """GPUs of this ledger's pods on dedicated capacity whose supervisor is up."""
    return sum(pod["gpus"] for pod in ledger["pods"] if not pod.get("borrow", True) and pods.alive(pod["tag"]))


def continue_from(run):
    """Copy the earlier stage's S3 run dir to `run`'s, for the resume."""
    stem, steps = re.fullmatch(r"(.+)_s(\d+)", run).groups()
    subprocess.run(["aws", "s3", "sync", "--only-show-errors", f"{paths.S3}/{stem}_s{int(steps) - STAGE}", f"{paths.S3}/{run}",
                    "--exclude", "COMPLETE.json", "--exclude", "wandb/*", "--exclude", "job.log", "--exclude", "ckpts/*"],
                   env=pods.env(AWS_PROFILE="ml-worker"), check=True)  # the instance role cannot write the study's S3 root


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dir", required=True, help="where the plans and the ledger go; must exist")
    ap.add_argument("--code-ref", required=True, help="the commit of the main checkout the pods run")
    ap.add_argument("--ladder", required=True, help="drivers/rnd_ladder.py's ledger: the teachers' runs")
    ap.add_argument("--cache", required=True, help="the local mirror of S3 runs/ (the pages' --cache)")
    ap.add_argument("--bands", nargs="+", default=list(RND_BANDS[:2]), choices=RND_BANDS)
    ap.add_argument("--batches", nargs="+", type=int, help="launch only the runs at these prompts a step (default: every batch of a pair)")
    ap.add_argument("--cap", type=int, default=CAP, help="GPUs in use at most, with the ladder's and the --also pods")
    ap.add_argument("--dedicated", type=int, default=0, help="GPUs of dedicated capacity (no borrowing) for the pods past --cap")
    ap.add_argument("--also", action="append", default=[], help="a jsonl ledger of other pods that count towards the cap")
    ap.add_argument("--no-sync", action="store_true", help="read the mirror as it is")
    ap.add_argument("--matched", action="store_true", help="the start-matched comparison: --ladder is the start-matched ladder's ledger")
    ap.add_argument("--rerun", nargs="+", default=[], help="drivers/rnd_ladder.py --rerun's ledgers: the teachers are picked from the "
                    "ladder with every rerun in its first run's place; the pairs take the reruns' word and fastrl --keep-pad")
    ap.add_argument("--earlier", nargs="+", default=[], help="with --rerun: the ledgers (rnd_opd.json) of the distillations launched "
                    "before; their pairs from checkpoints that are still picked are not launched again")
    ap.add_argument("--launch", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.state_dir):
        ap.error(f"--state-dir {a.state_dir} is not a directory")
    d = os.path.abspath(a.state_dir)
    path, ladder = f"{d}/rnd_opd.json", read_json(a.ladder)
    if a.matched != bool(ladder.get("matched")):
        ap.error(f"--ladder {a.ladder} is {'' if ladder.get('matched') else 'not '}a start-matched ladder's ledger")
    if a.earlier and not a.rerun:
        ap.error("--earlier is --rerun's")
    reruns = [read_json(name) for name in a.rerun]
    if any(not r.get("rerun") or bool(r.get("matched")) != a.matched for r in reruns):
        ap.error(f"--rerun: not all are {'start-matched' if a.matched else 'rounded-law'} ladders' rerun ledgers")
    kind, earlier = "rndfkl" if a.matched else "rnd", {run for name in a.earlier for run in read_json(name)["runs"]}
    if reruns:
        ladder = with_reruns(ladder, reruns)  # the reruns' pods count towards the cap as the ladder's do
    ledger = read_json(path) if os.path.exists(path) else {"code": a.code_ref, "pods": [], "runs": {}}
    if ledger["code"] != a.code_ref:
        sys.exit(f"{path} was launched at code {ledger['code']}, not {a.code_ref}")
    also = [(row["tag"], row["gpus"]) for name in a.also for row in map(json.loads, open(name))]
    used, ded, failed = in_use(ladder, ledger, also), dedicated(ledger), []
    for band in a.bands:
        jobs = due_jobs(band, ladder, a.cache, set(ledger["runs"]), not a.no_sync, a.batches, kind, bool(reruns), earlier)
        print(f"{band}: {len(jobs)} runs due ({sum('_s500' not in j['run'] for j in jobs)} continuations); {used} of {a.cap} GPUs in use"
              + (f", {ded} of {a.dedicated} dedicated" if a.dedicated else ""))
        for g in groups(jobs, PER):
            word = RND_KP[kind] if reruns else kind
            tag, names = f"chess-{word}opd-{band}-g{sum(pod['band'] == band for pod in ledger['pods'])}", [j["run"].rsplit("/", 1)[1] for j in g]
            borrow = used < a.cap  # the borrowed pool first; past its cap, dedicated capacity
            fits = borrow or ded < a.dedicated
            if not fits or not a.launch:
                print(f"  {'would launch' if fits else 'waits for a GPU'}: " + " ".join(names))
                used, ded = used + borrow, ded + (fits and not borrow)
                continue
            for name in names:
                if not name.endswith(f"_s{STAGE}"):
                    continue_from(f"runs/chess_rlm_{band}/opd/{name}")
            plan = f"{d}/plans/{tag}.json"
            os.makedirs(f"{d}/plans", exist_ok=True)
            write_json(plan, {"data": [f"chess_rlm_{band}"], "jobs": g})
            rc, line = pods.launch(tag, plan, 1, borrow, a.code_ref)
            print(f"  {tag}: {line[:100]}")
            if rc:
                failed.append(tag)
                continue
            used, ded = used + borrow, ded + (not borrow)
            now = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
            ledger["pods"].append({"tag": tag, "band": band, "gpus": 1, "launched": now, **({} if borrow else {"borrow": False})})
            ledger["runs"].update({name: tag for name in names})
            write_json(path, ledger)
            if borrow:
                with open(f"{d}/rnd_opd_pods.jsonl", "a") as f:
                    f.write(json.dumps({"tag": tag, "gpus": 1}) + "\n")
    if failed:
        sys.exit(f"not submitted: {' '.join(failed)}: the next pass tries their runs again")


if __name__ == "__main__":
    main()
