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

--t5 --seeds 0 1 2 --all-seeds (user 2027-01-02: "do all 3 teachers that have the best mean teacher rl and use the
mean distill as the distill point"): once a pick's middle-seed pair has run all its stages, the same pair from the
other seeds' checkpoints of that cell at the same rollouts (named with the seed in the cell, ..._lr8e-05s2_r...), each
one run of the middle seed's final number of steps (<pair>_s<steps>, not staged), so the three students' curves share
their steps and the distilled point is their mean. A seed's pair that was launched before (the seed-0 runs of
--earlier) is left as it is. Not for a base teacher (it has no seed).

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

--t5 (user 2026-12-20): the 500-token ladders' comparison instead. --ladder is drivers/t5_ladder.py's ledger: the
teachers are the picks of its 20m, 50m and 100m runs (<size>_t5_<BAND>_..., on chess_rl5_<band>; first checkpoints
rl_scale_plan.T5_FIRST) and each size's base (rl_scale_plan.t5_base); the students are the bases of the smaller sizes,
the 10m among them at the 20m's rates ("distill can be the same 4x rule based on 20M lrs"). The same recipe and
stages; the smaller batch is the one tested before for the student, at 2x: 32 prompts a step into the 10m and the
20m, 16 into the 50m, from a base teacher or a teacher at its size's two smallest RL batches (16 or 32 rollouts an
update of the 20m, 8 or 16 of the 50m, 4 or 8 of the 100m). Pairs opd_t5<band>_..., pods chess-t5opd-<band>-g<k>;
every band by default.

--t5 --matched (user 2026-12-21): the 500-token start-matched comparison. --ladder is drivers/t5_ladder.py --matched's
ledger: the teachers are the picks of its 20m, 50m and 100m runs (<size>_t5m_<BAND>_...) and, as each size's base
teacher, its start-matched base (rl_scale_plan.t5m_base: the forward-KL student of the 10m); the students are the
start-matched bases of the smaller sizes (the 10m's is its own 500-token base). The same recipe, batches and stages
as --t5; pairs opd_t5m<band>_..., pods chess-t5mopd-<band>-g<k>. Its state dir is its own. A ledger with "word": "t5w"
(t5_ladder.py --matched --word t5w: the weight-decay 0.1 students): pairs opd_t5w<band>_..., pods chess-t5wopd-...

--t5 --seeds 0 1 2 (user 2026-12-29: three seeds of every run at a size's smaller rate, drivers/t5_seeds.py; the
distillation itself is not repeated): the teachers are picked from the mean over the seeds of each batch size's runs
at the smaller rate, and a pick is the checkpoint of the cell's middle seed at the picked step (pick_teachers.picks);
a pair from another seed's checkpoint names the seed in its cell (..._b4x4_lr8e-05s2_r...). --earlier LEDGER ...: the
ledgers of the distillations launched before from the same ladder; their runs count as launched here, so a pick that
is the seed-0 checkpoint distilled before is not launched again (its later stages follow the usual rule). The state
dir is its own, and its pods are chess-<word>sdopd-<band>-g<k> (the earlier distillations' tags are taken).

--t5 --seeds 0 1 2 --pretrain (user 2026-12-30: hold the size, vary the pretraining; the mirror of the start-matched
comparison): --ladder is the regular 500-token ladder's ledger; the teachers are its 20m, 50m and 100m picks as with
--seeds, and each is distilled into the weight-decay 0.1 start-matched base of its own size (t5m_base(size, "t5w"),
the forward-KL student of the 10m), whose own RL is the t5w ladder's. B2 and B3 (the bands of that ladder). The same
recipe and stages; a 100m student has no tested smaller batch and is distilled at 128 prompts only. Pairs
opd_t5p<band>_..., pods chess-t5psdopd-<band>-g<k>. Its state dir is its own.

    python drivers/rnd_opd.py --state-dir DIR --code-ref SHA --ladder DIR/rnd_ladder.json --cache CACHE [--cap 32]
        [--dedicated 0] [--also LEDGER.jsonl] [--no-sync] [--matched | --t5] [--rerun LEDGER ...] [--earlier LEDGER ...]
        [--seeds 0 1 2 [--pretrain] [--all-seeds]] [--launch]

A call is one pass: it mirrors the ladders' and the distillations' records into --cache (not with --no-sync), and lists
the runs that are due: the first stage of every final pick's pairs and the continuations. Without --launch it prints
them and writes nothing else. With it, it launches their pods while the GPUs in use stay within --cap (in use: the pods of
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
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from drivers import pods  # noqa: E402
from drivers.opd_waves import groups  # noqa: E402
from drivers.pick_teachers import picks  # noqa: E402
from files import read_json, write_json  # noqa: E402
from plans.opd_plan import KV_GB, NODE_MICRO, OPD_LR, VAL_EVERY  # noqa: E402
from plans.rl_scale_plan import (RND_BANDS, RND_FIRST, RND_KP, RND_LOW, T5_FIRST, T5_LRS, T5_TOP, WU, rnd_base, rnd_in_range,  # noqa: E402
                                 rndfkl_base, t5_base, t5_data, t5k_data, t5m_base, with_reruns)
from reports import curves  # noqa: E402

STAGE, MAX_STEPS, LATE = 500, 2000, 200  # steps of a stage, of a run at most; a best this late continues the run
MB, LR_X, PER, CAP = 128, 4, 5, 32  # prompts a step, the rate over OPD_LR, runs per GPU, the study's GPUs
STUDENTS = {"50m": ("20m",), "100m": ("20m", "50m"), "200m": ("20m", "50m", "100m")}  # teacher size: student sizes
SIZES = ("20m", "50m", "100m", "200m")  # a size costs about twice the one before per rollout
SMALL = (32, 64)  # the 20m's two smallest RL batches (rollouts an update)
SMALL_X = {"20m": 2, "50m": 2, "100m": 0.25}  # the rate over OPD_LR at the student's smaller batch (rate)
BASES = {"rnd": rnd_base, "rndfkl": rndfkl_base}  # kind (the ladder's run-name word): a size's base; rndfkl: --matched
BASES.update({RND_KP[kind]: base for kind, base in list(BASES.items())})  # --rerun: the reruns' word names the pairs
# --t5, the 500-token ladders: the 10m joins below the 20m (at the 20m's rates and memory settings) and the 200m is gone
T5, T5M, T5W = "t5", "t5m", "t5w"  # the ladder's run-name word; t5m, t5w: --t5 --matched, the start-matched ones
BASES.update({T5: t5_base, T5M: t5m_base, T5W: lambda size: t5m_base(size, T5W)})
T5K = "t5k"  # the data-constrained 500-token ladder (--t5, t5_ladder.py --word t5k's ledger): its own bases, the 1,024-puzzle data
BASES[T5K] = t5_base
T5P = "t5p"  # --pretrain: the regular ladder's teachers (its bases as base teachers) into the t5w base of the same size
BASES[T5P] = t5_base
STUDENT_BASES = {T5P: lambda size: t5m_base(size, T5W)}  # kind: a student size's base, where it is not BASES[kind]
T5_KINDS = (T5, T5M, T5W, T5K, T5P)
T5P_STUDENTS, T5P_BANDS = {"20m": ("20m",), "50m": ("50m",), "100m": ("100m",)}, ("b2", "b3")
T5_SIZES, T5_STUDENTS = tuple(T5_LRS), {"20m": ("10m",), "50m": ("10m", "20m"), "100m": ("10m", "20m", "50m")}
T5_SMALL_MB = {"10m": 32, "20m": 32, "50m": 16}  # the student's smaller batch (prompts a step), each tested before at 2x
SMALL_X["10m"] = SMALL_X["20m"]
LR, MICRO = {**OPD_LR, "10m": OPD_LR["20m"]}, {**NODE_MICRO, "10m": NODE_MICRO["20m"]}


def data_of(kind, band):
    """The band's RL data of a ladder kind."""
    return t5k_data(band) if kind == T5K else t5_data(band) if kind in T5_KINDS else f"chess_rlm_{band}"


def mbs(teacher, run, student, kind="rnd"):
    """The pair's distillation batches (prompts a step), each a run: MB always; and from a base teacher or a teacher of
    its size's two smallest RL batches (SMALL halved per size above the 20m: the 50m at 16 or 32 rollouts an update, the
    100m at 8 or 16, the 200m at 4 or 8) the student's own smallest RL batch as well (32 halved per size above the 20m:
    32, 16, 8), the smallest batch a student is distilled at. kind t5: the sizes start at the 10m (the 20m's two
    smallest RL batches are 16 and 32, ...), and the student's smaller batch is T5_SMALL_MB's."""
    sizes = T5_SIZES if kind in T5_KINDS else SIZES
    if run != "BASE":
        p, n = map(int, re.search(r"_b(\d+)x4_n(\d+)_", run).groups())
        if p * n not in [b >> sizes.index(teacher) for b in SMALL]:
            return (MB,)
    if kind in T5_KINDS:
        return (MB, T5_SMALL_MB[student]) if student in T5_SMALL_MB else (MB,)  # a 100m student (T5P): no tested smaller batch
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
    data, name = data_of(kind, band), f"{pair(band, teacher, run, rollouts, student, mb, kind)}_s{steps}"
    ckpt = BASES[kind](teacher) if run == "BASE" else f"runs/{data}/rls/{run}/ckpts/r{rollouts:08d}"
    out, start = f"runs/{data}/opd/{name}", STUDENT_BASES.get(kind, BASES[kind])(student)
    return {"run": out, "done": "COMPLETE.json", "inputs": [start, ckpt], "share": 1.0, "gpus": 1, "cmds": [[
        "fastrl.py", "--base", start, "--teacher", ckpt, "--data", f"data/{data}", "--out", out, "--batch", str(mb),
        "--minibatches", "1", "--n", "1", "--micro", str(MICRO[student]), "--lr", f"{rate(student, mb) * LR[student]:g}", "--seed", "0",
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


def due_jobs(band, ladder, cache, launched, sync, only=None, kind="rnd", rerun=False, earlier=(), seeds=None, all_seeds=False):
    """The band's runs to launch now, from the ladder's ledger and the mirrors of its RL and distillation records; of the
    batches `only` (prompts a step) when given: the other batches' runs are held back. kind: the ladder's (BASES).
    rerun: the ladder holds reruns in their first runs' places (with_reruns), the pairs are named with the reruns' word,
    and a pick that is no rerun's checkpoint and whose first stage is in `earlier` (the run names launched before from
    the ladder as it was) is distilled already. seeds: the three-seed ladders' picks (pick_teachers.picks: the cells
    are the ladder's runs at each size's smaller rate, the ones drivers/t5_seeds.py repeats; their seeds' records are
    mirrored with the ladder's). kind T5P: the ladder is the regular 500-token one and each teacher's student is the
    start-matched base of its own size. all_seeds: also every other seed's pair of a pick whose middle-seed pair has
    run all its stages (other_seeds)."""
    data, kinds = data_of(kind, band), (kind, RND_KP[kind]) if rerun else (kind,)
    students, first = (T5_STUDENTS, T5_FIRST) if kind in T5_KINDS else (STUDENTS, RND_FIRST)
    students = T5P_STUDENTS if kind == T5P else students
    in_range = (lambda size, b: b <= T5_TOP[size]) if kind in T5_KINDS else rnd_in_range
    rls = curves.mirror(cache, data, "rls", [f"*_{T5 if k == T5P else k}_{band.upper()}_*" for k in kinds], sync)
    opd = curves.mirror(cache, data, "opd", [f"opd_{k}{band}_*" for k in kinds], sync)
    planned = [row for pod in ladder["pods"] if pod["band"] == band for row in pod["rows"] if in_range(row["size"], row["B"])]  # the equal ladders
    if seeds:
        planned = [row for row in planned if row["lr"] == min(T5_LRS[row["size"]])]
    jobs = []
    for teacher, smaller in students.items():
        for run, rollouts, *_, final in picks([r["run"] for r in planned if r["size"] == teacher], rls, first[teacher], RND_LOW, seeds):
            for student, mb in [(s, mb) for s in smaller if final for mb in mbs(teacher, run, s, kind) if not only or mb in only]:
                if f"_{kinds[-1]}_" not in run and f"{pair(band, teacher, run, rollouts, student, mb, kind)}_s{STAGE}" in earlier:
                    continue  # the same checkpoint (a first run's, or the base) as before: distilled already
                steps = due(opd, pair(band, teacher, run, rollouts, student, mb, kinds[-1]), launched)
                if steps:
                    jobs.append(job(band, teacher, run, rollouts, student, steps, mb, kinds[-1]))
                elif all_seeds and run != "BASE":
                    jobs += other_seeds(opd, band, teacher, run, rollouts, student, mb, kinds[-1], launched, seeds)
    return jobs


def other_seeds(root, band, teacher, run, rollouts, student, mb, kind, launched, seeds):
    """The jobs of the other seeds' pairs of a pick (run: its middle seed's RL run, with no stage due): none until the
    middle seed's last launched stage is complete; then, for every other seed of the cell without a launched run, one
    run from its checkpoint at the same rollouts, of that stage's steps."""
    stages = range(STAGE, MAX_STEPS + 1, STAGE)
    last = max((s for s in stages if f"{pair(band, teacher, run, rollouts, student, mb, kind)}_s{s}" in launched), default=0)
    if not last or not curves.done(root, f"{pair(band, teacher, run, rollouts, student, mb, kind)}_s{last}"):
        return []
    cell = re.sub(r"_s\d+_lv$", "_lv", run)  # the cell's seed-0 name
    others = [curves.seeded(cell, seed) for seed in seeds if curves.seeded(cell, seed) != run]
    return [job(band, teacher, other, rollouts, student, last, mb, kind) for other in others
            if not any(f"{pair(band, teacher, other, rollouts, student, mb, kind)}_s{s}" in launched for s in stages)]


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
    pods.copy_run(f"{stem}_s{int(steps) - STAGE}", run)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dir", required=True, help="where the plans and the ledger go; must exist")
    ap.add_argument("--code-ref", required=True, help="the commit of the main checkout the pods run")
    ap.add_argument("--ladder", required=True, help="drivers/rnd_ladder.py's ledger: the teachers' runs")
    ap.add_argument("--cache", required=True, help="the local mirror of S3 runs/ (the pages' --cache)")
    ap.add_argument("--bands", nargs="+", choices=RND_BANDS, help="default: b1 b2 (--t5: every band)")
    ap.add_argument("--batches", nargs="+", type=int, help="launch only the runs at these prompts a step (default: every batch of a pair)")
    ap.add_argument("--cap", type=int, default=CAP, help="GPUs in use at most, with the ladder's and the --also pods")
    ap.add_argument("--dedicated", type=int, default=0, help="GPUs of dedicated capacity (no borrowing) for the pods past --cap")
    ap.add_argument("--also", action="append", default=[], help="a jsonl ledger of other pods that count towards the cap")
    ap.add_argument("--no-sync", action="store_true", help="read the mirror as it is")
    ap.add_argument("--matched", action="store_true", help="the start-matched comparison: --ladder is the start-matched ladder's ledger")
    ap.add_argument("--t5", action="store_true", help="the 500-token ladders' comparison: --ladder is drivers/t5_ladder.py's ledger")
    ap.add_argument("--rerun", nargs="+", default=[], help="drivers/rnd_ladder.py --rerun's ledgers: the teachers are picked from the "
                    "ladder with every rerun in its first run's place; the pairs take the reruns' word and fastrl --keep-pad")
    ap.add_argument("--earlier", nargs="+", default=[], help="with --rerun: the ledgers (rnd_opd.json) of the distillations launched "
                    "before; their pairs from checkpoints that are still picked are not launched again")
    ap.add_argument("--seeds", nargs="+", type=int, help="with --t5: pick the teachers from the mean over these seeds of the smaller-rate "
                    "runs, each pick the middle seed's checkpoint; --earlier's runs count as launched")
    ap.add_argument("--all-seeds", action="store_true", help="with --seeds: also the other seeds' checkpoints of every pick whose "
                    "middle-seed pair is finished, each one run of the middle seed's final steps")
    ap.add_argument("--pretrain", action="store_true", help="with --t5 --seeds on the regular ladder: each teacher into the "
                    "start-matched (t5w) base of its own size, B2 and B3")
    ap.add_argument("--launch", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.state_dir):
        ap.error(f"--state-dir {a.state_dir} is not a directory")
    d = os.path.abspath(a.state_dir)
    path, ladder = f"{d}/rnd_opd.json", read_json(a.ladder)
    if a.matched != bool(ladder.get("matched")):
        ap.error(f"--ladder {a.ladder} is {'' if ladder.get('matched') else 'not '}a start-matched ladder's ledger")
    if a.earlier and not (a.rerun or a.seeds):
        ap.error("--earlier is --rerun's or --seeds'")
    if a.seeds and not a.t5:
        ap.error("--seeds is --t5's")
    if a.all_seeds and not a.seeds:
        ap.error("--all-seeds is --seeds'")
    t5 = all(any(f"_{k}_" in row["run"] for k in T5_KINDS) for pod in ladder["pods"] for row in pod["rows"])
    if a.t5 != t5 or (a.t5 and a.rerun):
        ap.error(f"--ladder {a.ladder} is {'' if t5 else 'not '}a 500-token ladder's ledger (--t5, without --rerun)")
    kind = ladder.get("word", T5M if a.matched else T5) if a.t5 else "rndfkl" if a.matched else "rnd"
    if a.pretrain and not (a.seeds and kind == T5):
        ap.error("--pretrain is --t5 --seeds' on the regular ladder's ledger")
    kind = T5P if a.pretrain else kind
    a.bands = a.bands or list(T5P_BANDS if a.pretrain else RND_BANDS if a.t5 else RND_BANDS[:2])
    if a.pretrain and set(a.bands) - set(T5P_BANDS):
        ap.error(f"--pretrain: the start-matched students have RL on {' '.join(T5P_BANDS)} only")
    reruns = [read_json(name) for name in a.rerun]
    if any(not r.get("rerun") or bool(r.get("matched")) != a.matched for r in reruns):
        ap.error(f"--rerun: not all are {'start-matched' if a.matched else 'rounded-law'} ladders' rerun ledgers")
    earlier = {run for name in a.earlier for run in read_json(name)["runs"]}
    if reruns:
        ladder = with_reruns(ladder, reruns)  # the reruns' pods count towards the cap as the ladder's do
    ledger = read_json(path) if os.path.exists(path) else {"code": a.code_ref, "pods": [], "runs": {}}
    if ledger["code"] != a.code_ref:
        sys.exit(f"{path} was launched at code {ledger['code']}, not {a.code_ref}")
    also = [(row["tag"], row["gpus"]) for name in a.also for row in map(json.loads, open(name))]
    used, ded, failed = in_use(ladder, ledger, also), dedicated(ledger), []
    for band in a.bands:
        launched = set(ledger["runs"]) | (earlier if a.seeds else set())
        jobs = due_jobs(band, ladder, a.cache, launched, not a.no_sync, a.batches, kind, bool(reruns), earlier, a.seeds, a.all_seeds)
        print(f"{band}: {len(jobs)} runs due ({sum(not j['run'].endswith(f'_s{STAGE}') for j in jobs)} continuations); {used} of {a.cap} GPUs in use"
              + (f", {ded} of {a.dedicated} dedicated" if a.dedicated else ""))
        for g in groups(jobs, PER):
            word = RND_KP[kind] if reruns else f"{kind}sd" if a.seeds else kind  # --seeds: the earlier distillations hold chess-<kind>opd-...
            tag, names = f"chess-{word}opd-{band}-g{sum(pod['band'] == band for pod in ledger['pods'])}", [j["run"].rsplit("/", 1)[1] for j in g]
            borrow = used < a.cap  # the borrowed pool first; past its cap, dedicated capacity
            fits = borrow or ded < a.dedicated
            if not fits or not a.launch:
                print(f"  {'would launch' if fits else 'waits for a GPU'}: " + " ".join(names))
                used, ded = used + borrow, ded + (fits and not borrow)
                continue
            for name in names:
                stem, steps = re.fullmatch(r"(.+)_s(\d+)", name).groups()
                if f"{stem}_s{int(steps) - STAGE}" in launched:  # a continuation (not an --all-seeds run, which starts at its steps)
                    continue_from(f"runs/{data_of(kind, band)}/opd/{name}")
            plan = f"{d}/plans/{tag}.json"
            os.makedirs(f"{d}/plans", exist_ok=True)
            write_json(plan, {"data": [data_of(kind, band)], "jobs": g})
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
