"""pack.py plans of the chess RL scaling sweeps: per model size a batch size x learning rate grid, every run trained to a
rollout budget (after DeepSeek LLM, arXiv 2401.02954, section 3.1: the optimal batch size and learning rate as functions of
the compute budget).

Every family: fastrl.py GRPO (PPO clip x TIS, cap 2), group size N = 16, MINIBATCHES = 4 updates per step of `prompts`
prompts each (a step samples 64 x prompts rollouts; the pages' batch size is 16 x prompts rollouts per update), a constant
lr after the warmup, no patience stop, --collapse 0.5 ends a collapsed run. A run validates at fixed rollout counts, so
every (batch, lr) cell has scores at the same budgets, and best.json keeps the cumulative training TFLOPs of each
validation. With a constant lr a run's score at a smaller budget is the score of a run planned for that budget, and a
finished run continued to a larger budget (the same run dir and W&B id, more --steps, its COMPLETE.json moved aside on S3
first) is that budget's run. Bases: chess/bases/cot410noinj_<size>_<1B|5B>@1875 (pretrained on 1B or 5B tokens, SFT'd on
the cot410 noinj traces); the rounded-law ladders' chess/bases/cot410tpp_rnd_<size>@1875. Data: chess_rlb_b1full (every B1
puzzle of the RL pool outside the 300 validation puzzles' games), the band ladders chess_rlb_<band>full, the rounded-law
ladders chess_rlm_<band>. Runs: runs/<data>/rls/<name>, W&B synth-chess-rls, id rls-<name> (wandb_id).

Families (builder: model, grid, budget -> run name; <cell> = b<prompts>x4_n16_lr<lr>):
  plans                 20m 1B: 8 batch sizes (2 .. 256 prompts) x LRS, the 20-step warmup, to PROMPTS' budgets (2^19 at 2
                        prompts, 2^20 at 4 and 8, else 2^21), validated every 32,768 rollouts and, up to 32 prompts, at
                        8,192 and 16,384 (EARLY). FIRST: the preliminary grid's rates (2x apart); its 16- and 64-prompt
                        runs at LRS continue to 2^21. PODS: pod -> (GPUs, borrowed capacity)  -> 20m_1B_noinj_<cell>
  redo_plans            the 20m 1B cells and the small-batch corner (CORNER) with the 10-update warmup, to redo_budget
                        (corner: 2^17)                                                       -> 20m_1B_noinj_<cell>_wu10
  cont_plans            the redo runs continued to their cells' full budgets                 -> the same runs
  mid_plans             50m 1B: 8 batch sizes x 4 rates (mid_lrs) to MID's budgets, 32 validation samples, every
                        validation's weights kept                                            -> 50m_1B_noinj_<cell>_wu10
  wide_plans            100m 1B: 4 batch sizes 4x apart x WIDE_LRS, the 20-step warmup; stopped early, its partial runs
                        are on S3                                                            -> 100m_1B_noinj_<cell>
  b5_plans              20m 5B: the 20m 1B grid and budgets, the 10-update warmup            -> 20m_5B_noinj_<cell>_wu10
  big_plans,            100m 1B on fastrl --fast: 8 batch sizes x LRS[:4] to MID's budgets; then 128 and 256 rollouts per
  big_extra_plans       update continued to 2^21 and the fifth rate (BIG_BUDGET)             -> 100m_1B_noinj_<cell>_fast
  lv_plans              seed 1 of the small batches (up to 32 prompts) of the 20m, 20m 5B, 50m and 100m x LRS to 2^19,
                        validated at the log-spaced LV_AT                                    -> <size>_<1B|5B>_noinj_<cell>_lv
  giant_a_plans,        200m 1B in two phases: 2 .. 32 prompts x LRS to 2^18, then every batch size at the two adjacent
  giant_b_plans         rates choose_giant_lrs picks, to G_BUDGET; validations G_AT          -> 200m_1B_noinj_<cell>_lv
  five_a_plans,         the 5B ladder: the 50m, 100m and 200m 5B in the 200m's two phases, four validations per doubling
  five_b_plans          (F_AT)                                                               -> <size>_5B_noinj_<cell>_lv
  ext_plans             the 20m 1B _wu10 and 20m 5B runs of EXT_CELLS continued from 2^21 to 2^23 rollouts, validated
                        every 262,144                                                        -> the same runs
  band_plans            the band ladders B2-B4: the four 5B sizes x two rates (BAND_LRS) x 8 batch sizes to band_budget,
                        the 5B ladder's flags                                                -> <size>_5B_<BAND>_<cell>_lv
  rnd_plans             the rounded-law ladders on the 2^20-puzzle bands B1 and B2: band_plans' grid and budgets from the
                        rounded-law bases, --reward strict (drivers/rnd_ladder.py)          -> <size>_rnd_<BAND>_<cell>_lv
  rnd_small_plans       their small-batch cells: one prompt per update for the 50m (16 rollouts), the 100m (16, 8) and
                        the 200m (16, 8, 4), the group below 16 being the batch            -> <size>_rnd_<BAND>_b1x4_n<n>_lr<lr>_lv
  rndfkl                a rounded-law ladder job of the 50m, 100m or 200m from its start-matched base (the forward-KL
                        student of the rounded-law 20m; drivers/rnd_ladder.py --matched)   -> <size>_rndfkl_<BAND>_<cell>_lv
  ev_jobs, ev_job       the even-validation sweep: the 20m and 50m 5B on B1, 9 batch sizes x 6 rates (EV_LRS) to 2^21 (one
                        prompt per update: 2^18), every run validated at the same 37 log-even budgets (EV_AT), seeds 0
                        and 1 (drivers/ev_sweep.py)                                          -> <size>_5B_B1_<cell>_s<seed>_ev

Run-name suffixes:
  _wu10   the 10-update warmup (--warmup-updates 10, about 5 x batch rollouts lost) instead of fastrl's 20 warmup steps
          (about 40 x rollouts per update lost, which biased small budgets against large batches). A 20m 1B cell has both
          runs: reports/rls_report.py shows the _wu10 run as far as it has reached and the original after.
  _early  a preliminary-grid run's first 32,768 rollouts again, for the EARLY validations it did not have.
  _fast   the 100m 1B detailed grid, on fastrl --fast (the stopped wide grid keeps the plain names).
  _lv     validations at log-spaced rollout counts (LV_AT, G_AT or F_AT) instead of every 32,768, 32 samples per puzzle,
          every validation's weights kept, --fast: lv_plans' second seeds, the 200m, the 5B ladder, the band ladders.
  _ev     the even-validation sweep's runs, after their seed: _s0_ev, _s1_ev.
W&B refuses a deleted run's id: the runs in RENAMED log to rls-<name>-r2 (wandb_id).

    python plans/rl_scale_plan.py /tmp/synth/plans   # -> rls2-, rls100m-, rls50m-, rls20r-<pod>.json
"""
import json
import math
import os
import re
import sys

BASE, DATA = "chess/bases/cot410noinj_20m_1B@1875", "chess_rlb_b1full"
WIDE_BASE, WIDE_LRS, WIDE_MICRO = "chess/bases/cot410noinj_100m_1B@1875", (2e-5, 4e-5, 8e-5, 1.6e-4), 24
WIDE = {4: (2 ** 20, 1, 0.5, 12), 16: (2 ** 20, 1, 1.0, 40), 64: (2 ** 20, 1, 1.0, 40), 256: (2 ** 21, 1, 1.0, 40)}
MID_BASE, MID_MICRO, MID_VAL_N = "chess/bases/cot410noinj_50m_1B@1875", 32, 32
# prompts per update: (rollout budget, GPU share, sampler KV budget in GB)
# two runs per GPU: a 16 GB KV budget and 16-row micro-batches (24 GB and 32 rows ran out of memory on the shared GPU;
# neither changes the update)
MID = {2: (2 ** 19, 0.5, 16), 4: (2 ** 20, 0.5, 16), 8: (2 ** 20, 1.0, 60), 16: (2 ** 20, 1.0, 60), 32: (2 ** 21, 1.0, 60),
       64: (2 ** 21, 1.0, 60), 128: (2 ** 21, 1.0, 60), 256: (2 ** 21, 1.0, 60)}
GATE = ["tests/run.py", "-q", "-x", "test_fastrl.py", "-k",
        "val_n_and_val_ckpts or val_at or val_rollouts_and_collapse or leaves_out or (train_and_resume and not two_rank)"]
GATE_WU = GATE[:-1] + [GATE[-1] + " or warmup_updates"]
WU, CORNER_LR = 10, 2.26e-4
REDO_SHARE = {1: (0.25, 12), 2: (0.25, 12), 4: (0.25, 12), 8: (0.5, 24), 16: (0.5, 24)}  # prompts: (share, KV GB); else (1, 60)


def redo_budget(prompts):
    """The first validation budget at which the 20-step warmup costs at most 10%: 400 x rollouts per update."""
    need = 400 * prompts * N
    return -(-need // VAL_ROLLOUTS) * VAL_ROLLOUTS if need > EARLY[-1] else EARLY[-1]


def redo_job(prompts, lr, budget):
    """A 20m run with the 10-update warmup to `budget` rollouts, after the one-GPU tests."""
    share, mem = REDO_SHARE.get(prompts, (1.0, 60))
    name, per_step = run_name(prompts, lr) + "_wu10", MINIBATCHES * prompts * N
    run = f"runs/{DATA}/rls/{name}"
    val_at = [x for x in EARLY if x % per_step == 0 and x < budget]
    return {"run": run, "done": "COMPLETE.json", "inputs": [BASE], "share": share, "gpus": 1, "cmds": [GATE_WU, [
        "fastrl.py", "--base", BASE, "--data", f"data/{DATA}", "--out", run, "--batch", str(MINIBATCHES * prompts),
        "--minibatches", str(MINIBATCHES), "--n", str(N), "--micro", str(MICRO), "--lr", f"{lr:g}", "--seed", "0",
        "--steps", str(budget // per_step), "--val-rollouts", str(VAL_ROLLOUTS), *(["--val-at", *map(str, val_at)] if val_at else []),
        "--warmup-updates", str(WU), "--patience", "1000000", "--collapse", "0.5", "--decode-mem-gb", str(mem),
        "--wandb-project", "synth-chess-rls", "--wandb-id", wandb_id(name)]]}


def fit2(jobs, prefix):
    """pod -> plan: the jobs, in the order given, each onto the first 2-GPU pod with room for its share."""
    pods, room = [], []
    for j in jobs:
        i = next((i for i, r in enumerate(room) if r >= j["share"] - 1e-9), None)
        if i is None:
            pods.append([]), room.append(2.0)
            i = len(pods) - 1
        pods[i].append(j)
        room[i] -= j["share"]
    return {f"{prefix}{i}": {"data": [DATA], "jobs": js} for i, js in enumerate(pods)}


def redo_plans():
    """pod -> plan: the redo cells and the corner cells packed onto 2-GPU pods, longest runs first."""
    jobs = [redo_job(p, lr, redo_budget(p)) for p in sorted(PROMPTS) for lr in LRS]
    jobs += [redo_job(p, lr, 2 ** 17) for p, lrs in CORNER.items() for lr in lrs]
    cost = lambda j: int(j["cmds"][1][j["cmds"][1].index("--steps") + 1]) * int(j["cmds"][1][j["cmds"][1].index("--batch") + 1])
    return fit2(sorted(jobs, key=lambda j: (-j["share"], -cost(j))), "r")


def cont_plans(extra=()):
    """pod -> plan: every grid cell's 10-update-warmup run continued from its redo checkpoint (ckpt.pt; the redo's
    COMPLETE.json moved aside to COMPLETE_redo.json on S3 first) to the cell's full budget, packed onto 2-GPU pods,
    longest first. extra: more fastrl flags (the sampler's)."""
    jobs = [redo_job(p, lr, PROMPTS[p][0]) for p in sorted(PROMPTS) for lr in LRS]
    for j in jobs:
        # late in training the longer responses leave no room for the update at the redo's budgets: a full GPU gets the
        # original grid's 44 GB, and no GPU holds more than two runs (24 GB each); neither changes the update
        j["share"] = max(j["share"], 0.5)
        c = j["cmds"][1]
        c[c.index("--decode-mem-gb") + 1] = "44" if j["share"] == 1.0 else "24"
        c += list(extra)
    left = lambda j: (PROMPTS[int(j["cmds"][1][j["cmds"][1].index("--batch") + 1]) // MINIBATCHES][0]
                      - redo_budget(int(j["cmds"][1][j["cmds"][1].index("--batch") + 1]) // MINIBATCHES))
    return fit2(sorted(jobs, key=lambda j: (-j["share"], -left(j))), "c")



def mid_lrs(prompts):
    """The 50m's rates: four sqrt 2 apart, one rung higher from 32 prompts (512 rollouts) per update."""
    return LRS[:4] if prompts <= 16 else LRS[1:]
MINIBATCHES, N, MICRO, VAL_ROLLOUTS, EARLY = 4, 16, 64, 32768, (8192, 16384)
LRS = (4e-5, 5.66e-5, 8e-5, 1.13e-4, 1.6e-4)
CORNER = {1: LRS[1:], 2: (CORNER_LR,), 4: (CORNER_LR,)}  # the small-batch corner cells (10-update warmup, to 2^17)
# prompts per update: (rollout budget, GPUs, share of each, sampler KV budget in GB)
PROMPTS = {2: (2 ** 19, 1, 0.25, 12), 4: (2 ** 20, 1, 0.25, 12), 8: (2 ** 20, 1, 0.5, 24), 16: (2 ** 21, 1, 0.5, 24),
           32: (2 ** 21, 1, 1.0, 60), 64: (2 ** 21, 1, 1.0, 60), 128: (2 ** 21, 1, 1.0, 60), 256: (2 ** 21, 1, 1.0, 60)}
FIRST = {4: (1e-5, 2e-5, 4e-5, 8e-5, 1.6e-4), 16: (1e-5, 2e-5, 4e-5, 8e-5, 1.6e-4), 64: (2e-5, 4e-5, 8e-5, 1.6e-4),
         256: (2e-5, 4e-5, 8e-5, 1.6e-4)}
CONTINUED, EARLY_AGAIN, EARLY_MAX = (16, 64), (4, 16), 32


def cells(prompts):
    """The learning rates run at this batch size: the grid's and the preliminary grid's (and the corner's, CORNER)."""
    if prompts not in PROMPTS:  # a corner-only batch size
        return sorted(CORNER[prompts])
    return sorted({*LRS, *FIRST.get(prompts, ())} | set(CORNER.get(prompts, ())))


def run_name(prompts, lr, size="20m"):
    # the 50m's grid ran with the 10-update warmup (_wu10); the 20-step-warmup runs it replaced keep the plain names
    return f"{size}_1B_noinj_b{prompts}x{MINIBATCHES}_n{N}_lr{lr:g}" + "_wu10" * (size == "50m")


# runs whose first W&B run was deleted (started on 2 GPUs, restarted on one): W&B refuses a deleted run's id
RENAMED = {"100m_1B_noinj_b64x4_n16_lr4e-05", "100m_1B_noinj_b64x4_n16_lr8e-05"}


def wandb_id(name):
    return f"rls-{name}" + "-r2" * (name in RENAMED)


def job(prompts, lr, early=False, share=None, gpus=None, mem=None):
    """A run to its budget; early: a preliminary run's first VAL_ROLLOUTS rollouts again, with the EARLY validations."""
    budget, mem = PROMPTS[prompts][0], mem or PROMPTS[prompts][3]
    gpus, share = gpus or PROMPTS[prompts][1], share or PROMPTS[prompts][2]
    name, per_step = run_name(prompts, lr) + "_early" * early, MINIBATCHES * prompts * N
    if early:
        budget, gpus = VAL_ROLLOUTS, 1
    run = f"runs/{DATA}/rls/{name}"
    val_at = ["--val-at", *map(str, EARLY)] if early or prompts <= EARLY_MAX and lr not in FIRST.get(prompts, ()) else []
    return {"run": run, "done": "COMPLETE.json", "inputs": [BASE], "share": share, "gpus": gpus, "cmds": [[
        "fastrl.py", "--base", BASE, "--data", f"data/{DATA}", "--out", run, "--batch", str(MINIBATCHES * prompts),
        "--minibatches", str(MINIBATCHES), "--n", str(N), "--micro", str(MICRO), "--lr", f"{lr:g}", "--seed", "0",
        "--gpus", str(gpus), "--steps", str(budget // per_step), "--val-rollouts", str(VAL_ROLLOUTS), *val_at,
        "--patience", "1000000", "--collapse", "0.5", "--decode-mem-gb", str(mem), "--wandb-project", "synth-chess-rls",
        "--wandb-id", f"rls-{name}"]]}


def runs(prompts, lrs=LRS, first=False, share=None, gpus=None, mem=None):
    """The grid's runs at these rates: the new ones, or (first) the preliminary grid's, continued."""
    return [job(prompts, lr, share=share, gpus=gpus, mem=mem) for lr in lrs if (lr in FIRST.get(prompts, ())) == first]


def early(prompts):
    return [job(prompts, lr, early=True) for lr in LRS if lr in FIRST[prompts]]


PODS = {"small": (4, False), "mid": (4, False), "b1024": (4, False), "big": (4, False),
        **{pod: (2, True) for pod in ("xa1", "xa2", "xb1", "xb2", "xc", "xd2", "xe1")}, "xe3": (1, True)}


def plans():
    """pod -> plan; pack.py starts jobs in this order as GPUs have room."""
    jobs = {"small": [*early(4), *runs(2), *runs(8)],
            "mid": [*runs(16, share=1.0), *runs(4, share=0.5), *runs(32, LRS[:1]), *early(16)],
            "b1024": [*runs(64), *runs(32, LRS[2:4])],
            "big": runs(256, LRS[1:2], gpus=4, mem=44),
            "xa1": runs(16, first=True, share=1.0)[:2],
            "xa2": [*runs(16, first=True, share=1.0)[2:], *runs(32, LRS[1:2])],
            "xb1": runs(64, first=True)[:2],
            "xb2": [*runs(64, first=True)[2:], *runs(32, LRS[4:])],
            "xc": [*runs(256, LRS[3:4]), *runs(128, LRS[2:3])],
            "xd2": runs(128, LRS[3:4], gpus=2, mem=44),
            "xe1": runs(128, LRS[:2]), "xe3": runs(128, LRS[4:])}
    assert set(jobs) == set(PODS)
    return {pod: {"data": [DATA], "jobs": js} for pod, js in jobs.items()}


def wide_job(prompts, lr):
    """A 100m run of the wide grid."""
    budget, gpus, share, mem = WIDE[prompts]
    name, per_step = run_name(prompts, lr, "100m"), MINIBATCHES * prompts * N
    run = f"runs/{DATA}/rls/{name}"
    return {"run": run, "done": "COMPLETE.json", "inputs": [WIDE_BASE], "share": share, "gpus": gpus, "cmds": [[
        "fastrl.py", "--base", WIDE_BASE, "--data", f"data/{DATA}", "--out", run, "--batch", str(MINIBATCHES * prompts),
        "--minibatches", str(MINIBATCHES), "--n", str(N), "--micro", str(WIDE_MICRO), "--lr", f"{lr:g}", "--seed", "0",
        "--gpus", str(gpus), "--steps", str(budget // per_step), "--val-rollouts", str(VAL_ROLLOUTS),
        *(["--val-at", *map(str, EARLY)] if prompts <= 16 else []), "--patience", "1000000", "--collapse", "0.5",
        "--decode-mem-gb", str(mem), "--wandb-project", "synth-chess-rls", "--wandb-id", wandb_id(name)]]}


def mid_job(prompts, lr):
    """A 50m run of the detailed grid, after the one-GPU tests of the options it uses."""
    budget, share, mem = MID[prompts]
    name, per_step = run_name(prompts, lr, "50m"), MINIBATCHES * prompts * N
    run = f"runs/{DATA}/rls/{name}"
    return {"run": run, "done": "COMPLETE.json", "inputs": [MID_BASE], "share": share, "gpus": 1, "cmds": [GATE_WU, [
        "fastrl.py", "--base", MID_BASE, "--data", f"data/{DATA}", "--out", run, "--batch", str(MINIBATCHES * prompts),
        "--minibatches", str(MINIBATCHES), "--n", str(N), "--micro", str(MID_MICRO if share == 1.0 else MID_MICRO // 2),
        "--lr", f"{lr:g}", "--seed", "0",
        "--steps", str(budget // per_step), "--val-rollouts", str(VAL_ROLLOUTS), "--val-n", str(MID_VAL_N), "--save-val-ckpts",
        *(["--val-at", *map(str, EARLY)] if prompts <= 32 else []), "--warmup-updates", str(WU), "--patience", "1000000",
        "--collapse", "0.5", "--decode-mem-gb", str(mem), "--wandb-project", "synth-chess-rls", "--wandb-id", wandb_id(name)]]}


def mid_plans():
    """pod -> plan for the 50m: borrowed 2-GPU pods; 2 and 4 prompts four runs a pod, the others two."""
    jobs = {"m32": [mid_job(2, lr) for lr in mid_lrs(2)], "m64": [mid_job(4, lr) for lr in mid_lrs(4)],
            **{f"m{p * N}{h}": [mid_job(p, lr) for lr in lrs] for p in (8, 16, 32, 64, 128, 256)
               for h, lrs in (("a", mid_lrs(p)[:2]), ("b", mid_lrs(p)[2:]))}}
    return {pod: {"data": [DATA], "jobs": js} for pod, js in jobs.items()}


def wide_plans():
    """pod -> plan for the 100m's wide grid: every pod 2 GPUs, borrowed."""
    tests = {"run": "runs/test_fastrl/80ba29b7", "done": "DONE", "inputs": [], "share": 1.0, "gpus": 2, "cmds": [[
        "tests/run.py", "-q", "-o", "faulthandler_timeout=900", "test_fastrl.py"]]}
    jobs = {"w64": [tests, *(wide_job(4, lr) for lr in WIDE_LRS)],
            **{f"w{prompts * N}{half}": [wide_job(prompts, lr) for lr in lrs]
               for prompts in (16, 64, 256) for half, lrs in (("a", WIDE_LRS[:2]), ("b", WIDE_LRS[2:]))}}
    # the two batch-1,024 runs renamed in W&B run on their own pod (their first start failed on the deleted ids)
    moved = [j for pod in ("w1024a", "w1024b") for j in jobs[pod] if j["run"].split("/")[-1] in RENAMED]
    jobs = {pod: [j for j in js if j not in moved] for pod, js in jobs.items()} | {"w1024c": moved}
    return {pod: {"data": [DATA], "jobs": js} for pod, js in jobs.items()}



B5_BASE = "chess/bases/cot410noinj_20m_5B@1875"  # the 20m pretrained on 5B tokens, the same SFT (export.py at step 1875)


def b5_name(prompts, lr):
    return f"20m_5B_noinj_b{prompts}x{MINIBATCHES}_n{N}_lr{lr:g}_wu10"


def b5_plans():
    """pod -> plan: the 20m-5B grid, the 20m-1B's 8 batches x 5 rates and budgets, with the 10-update warmup from the
    start and every validation's weights kept; a run gets a full GPU (44 GB sampler budget) or half of one (24 GB),
    packed onto 2-GPU pods, longest first."""
    jobs = []
    for p in sorted(PROMPTS):
        for lr in LRS:
            share = 1.0 if p >= 32 else 0.5
            name, per_step, budget = b5_name(p, lr), MINIBATCHES * p * N, PROMPTS[p][0]
            run = f"runs/{DATA}/rls/{name}"
            val_at = [x for x in EARLY if x % per_step == 0 and x < budget]
            jobs.append({"run": run, "done": "COMPLETE.json", "inputs": [B5_BASE], "share": share, "gpus": 1, "cmds": [GATE_WU, [
                "fastrl.py", "--base", B5_BASE, "--data", f"data/{DATA}", "--out", run, "--batch", str(MINIBATCHES * p),
                "--minibatches", str(MINIBATCHES), "--n", str(N), "--micro", str(MICRO), "--lr", f"{lr:g}", "--seed", "0",
                "--steps", str(budget // per_step), "--val-rollouts", str(VAL_ROLLOUTS), *(["--val-at", *map(str, val_at)] if val_at else []),
                "--warmup-updates", str(WU), "--patience", "1000000", "--collapse", "0.5", "--save-val-ckpts",
                "--decode-mem-gb", "44" if share == 1.0 else "24", "--wandb-project", "synth-chess-rls", "--wandb-id", wandb_id(name)]]})
    return fit2(sorted(jobs, key=lambda j: -j["share"]), "f")



BIG_BASE, BIG_MICRO = "chess/bases/cot410noinj_100m_1B@1875", 24  # the 100m (1B tokens, the same SFT); micro per the fast path's note


def big_name(prompts, lr):
    """The 100m detailed grid's runs (the stopped wide grid's 100m_1B_noinj_* names and W&B ids stay apart)."""
    return f"100m_1B_noinj_b{prompts}x{MINIBATCHES}_n{N}_lr{lr:g}_fast"


BIG_BUDGET = {**{p: v[0] for p, v in MID.items()}, 8: 2 ** 21, 16: 2 ** 21}  # 128 and 256 rollouts per update continued to 2M


def big_job(prompts, lr, budget):
    """A 100m run of the detailed grid to `budget` rollouts (an existing run resumes from its ckpt.pt)."""
    per_step, name = MINIBATCHES * prompts * N, big_name(prompts, lr)
    run = f"runs/{DATA}/rls/{name}"
    return {"run": run, "done": "COMPLETE.json", "inputs": [BIG_BASE], "share": 1.0, "gpus": 1, "cmds": [GATE_WU, [
        "fastrl.py", "--base", BIG_BASE, "--data", f"data/{DATA}", "--out", run, "--batch", str(MINIBATCHES * prompts),
        "--minibatches", str(MINIBATCHES), "--n", str(N), "--micro", str(BIG_MICRO), "--lr", f"{lr:g}", "--seed", "0",
        "--steps", str(budget // per_step), "--val-rollouts", str(VAL_ROLLOUTS), "--val-n", str(MID_VAL_N), "--save-val-ckpts",
        *(["--val-at", *map(str, EARLY)] if prompts <= 32 else []), "--warmup-updates", str(WU), "--patience", "1000000",
        "--collapse", "0.5", "--fast", "--decode-mem-gb", "60", "--wandb-project", "synth-chess-rls", "--wandb-id", wandb_id(name)]]}


def big_plans():
    """pod -> plan for the 100m detailed grid, as the 50m's (MID budgets, 32 validation samples, every validation kept,
    10-update warmup) but the same four rates 4e-5 ... 1.13e-4 at every batch size (the lr optimum stayed ~8e-5 at every
    budget on the 20m, 20m-5B and 50m: fix the rates, scale the batch), on fastrl --fast: every run a full GPU (60 GB
    sampler budget), two per 2-GPU pod."""
    jobs = [big_job(p, lr, MID[p][0]) for p in sorted(MID) for lr in LRS[:4]]
    return {f"h{i // 2}": {"data": [DATA], "jobs": jobs[i:i + 2]} for i in range(0, len(jobs), 2)}


def big_extra_plans():
    """pod -> plan for the 100m's completion (2026-11-26): its 128 and 256 rollouts-per-update runs continued from 1M to 2M
    (their COMPLETE.json moved aside to COMPLETE_1M.json on S3 first), so the 2M-budget grid brackets the ridge past 1M,
    and the fifth rate, 1.6e-4, at every batch size (BIG_BUDGET); longest first, two per 2-GPU pod."""
    jobs = [big_job(p, lr, BIG_BUDGET[p]) for p in (8, 16) for lr in LRS[:4]]
    jobs += [big_job(p, LRS[4], BIG_BUDGET[p]) for p in sorted(MID)]
    return pack2(jobs, "x")

LV_BUDGET = 2 ** 19
LV_AT = (4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 196608, 262144, 393216)  # and LV_BUDGET
LV = {  # model: (base, run-name prefix, batch sizes as prompts per update, (GPU share, sampler GB, micro))
    "20m": (BASE, "20m_1B_noinj", (1, 2, 4, 8, 16, 32), (0.5, 24, MICRO)),
    "20m-5b": (B5_BASE, "20m_5B_noinj", (2, 4, 8, 16, 32), (0.5, 24, MICRO)),
    "50m": (MID_BASE, "50m_1B_noinj", (2, 4, 8, 16, 32), (0.5, 16, MID_MICRO // 2)),
    "100m": (BIG_BASE, "100m_1B_noinj", (2, 4, 8, 16, 32), (1.0, 60, BIG_MICRO))}


def lv_name(model, prompts, lr):
    """A small-batch run with log-spaced validations (lv_plans): a second seed of its grid cell up to LV_BUDGET."""
    return f"{LV[model][1]}_b{prompts}x{MINIBATCHES}_n{N}_lr{lr:g}_lv"


def lv_plans():
    """pod -> plan (2026-11-26): every model's small batches (32 ... 512 rollouts per update, and 16 for the 20m) x all five
    rates to 512k rollouts, validated at log-spaced budgets (LV_AT, about two per doubling, the same budgets for every batch
    size) with 32 samples per puzzle and every validation kept, seed 1, on fastrl --fast; longest first, packed two
    GPUs a pod."""
    jobs = []
    for model, (base, _, prompts_all, (share, mem, micro)) in LV.items():
        for prompts in prompts_all:
            for lr in LRS:
                per_step, name = MINIBATCHES * prompts * N, lv_name(model, prompts, lr)
                run = f"runs/{DATA}/rls/{name}"
                jobs.append({"run": run, "done": "COMPLETE.json", "inputs": [base], "share": share, "gpus": 1, "cmds": [GATE_WU, [
                    "fastrl.py", "--base", base, "--data", f"data/{DATA}", "--out", run, "--batch", str(MINIBATCHES * prompts),
                    "--minibatches", str(MINIBATCHES), "--n", str(N), "--micro", str(micro), "--lr", f"{lr:g}", "--seed", "1",
                    "--steps", str(LV_BUDGET // per_step), "--val-rollouts", str(LV_BUDGET),
                    "--val-at", *[str(x) for x in LV_AT if x % per_step == 0], "--val-n", "32", "--save-val-ckpts",
                    "--warmup-updates", str(WU), "--patience", "1000000", "--collapse", "0.5", "--fast", "--decode-mem-gb", str(mem),
                    "--wandb-project", "synth-chess-rls", "--wandb-id", wandb_id(name)]]})
    cost = lambda j: (LV_BUDGET // (int(j["cmds"][1][j["cmds"][1].index("--batch") + 1]) * N)) * (2 if "100m" in j["run"] else 1)
    return fit2(sorted(jobs, key=lambda j: (-j["share"], -cost(j))), "v")


GIANT_BASE, GIANT_MICRO = "chess/bases/cot410noinj_200m_1B@1875", 16  # the 200m (1B tokens, the same SFT); micro per the fast path's note
G_AT = LV_AT + (2 ** 19, 3 * 2 ** 18, 2 ** 20, 3 * 2 ** 19)  # log-spaced validations (about two per doubling), then the run's budget
G_BUDGET = {**{p: 2 ** 21 for p in MID}, 2: 2 ** 19, 4: 2 ** 20}  # phase B: 2M from 128 rollouts per update, 1M at 64, 512k at 32
G_A_PROMPTS, G_A_BUDGET = (2, 4, 8, 16, 32), 2 ** 18  # phase A: 32 ... 512 rollouts per update to 256k
G_LRS = (5.66e-05, 8e-05)  # phase B's two rates, set once phase A has chosen them (choose_giant_lrs)


def g_name(prompts, lr):
    return f"200m_1B_noinj_b{prompts}x{MINIBATCHES}_n{N}_lr{lr:g}_lv"


def g_job(prompts, lr, budget):
    """A 200m run to `budget` rollouts (phase B continues a phase-A run from its ckpt.pt), validated at the G_AT budgets
    below it and at the budget, 32 samples per puzzle, every validation kept, fastrl --fast on a full GPU."""
    return lv_job(GIANT_BASE, GIANT_MICRO, g_name(prompts, lr), prompts, lr, budget)


def lv_job(base, micro, name, prompts, lr, budget, at=G_AT, data=DATA, n=N):
    """g_job's run for any base: `name` from `base` to `budget` rollouts with `micro`-row micro-batches, validated at the
    `at` budgets below it (those on a step boundary) and at the budget, on `data` (default the B1 RL data); n: the
    samples per prompt, the group."""
    per_step, run = MINIBATCHES * prompts * n, f"runs/{data}/rls/{name}"
    return {"run": run, "done": "COMPLETE.json", "inputs": [base], "share": 1.0, "gpus": 1, "cmds": [GATE_WU, [
        "fastrl.py", "--base", base, "--data", f"data/{data}", "--out", run, "--batch", str(MINIBATCHES * prompts),
        "--minibatches", str(MINIBATCHES), "--n", str(n), "--micro", str(micro), "--lr", f"{lr:g}", "--seed", "0",
        "--steps", str(budget // per_step), "--val-rollouts", str(budget),
        "--val-at", *[str(x) for x in at if x % per_step == 0 and x < budget], "--val-n", "32", "--save-val-ckpts",
        "--warmup-updates", str(WU), "--patience", "1000000", "--collapse", "0.5", "--fast", "--decode-mem-gb", "60",
        "--wandb-project", "synth-chess-rls", "--wandb-id", wandb_id(name)]]}


def pack2(jobs, prefix):
    """Two full-GPU jobs per 2-GPU pod, the longest (most steps) first."""
    jobs = sorted(jobs, key=lambda j: -int(j["cmds"][1][j["cmds"][1].index("--steps") + 1]))
    return {f"{prefix}{i // 2}": {"data": [DATA], "jobs": jobs[i:i + 2]} for i in range(0, len(jobs), 2)}


def giant_a_plans():
    """pod -> plan, 200m phase A: 32 ... 512 rollouts per update x all five rates to 256k."""
    return pack2([g_job(p, lr, G_A_BUDGET) for p in G_A_PROMPTS for lr in LRS], "a")


def giant_b_plans(lrs):
    """pod -> plan, 200m phase B: every batch size at two adjacent rates (lrs, chosen from phase A by choose_giant_lrs)
    to G_BUDGET; the phase-A runs at those rates continue from 256k (their COMPLETE.json moved aside first)."""
    return pack2([g_job(p, lr, G_BUDGET[p]) for p in sorted(MID) for lr in lrs], "b")


# The 5B ladder: the 50m, 100m and 200m pretrained on 5B tokens, the same SFT (export.py at step 1875:
# chess/bases/cot410noinj_<size>_5B@1875), each with the 200m's two-phase protocol: phase A 32 ... 512 rollouts per update
# x the five rates to 256k, phase B every batch size at the two adjacent rates phase A picks (choose_giant_lrs) to
# G_BUDGET, the phase-A runs at those rates continuing. The 200m's flags (lv_job): fastrl --fast, 32 validation samples,
# every validation kept, the 10-update warmup. One-GPU pods (2-GPU pods stayed queued for hours).
FIVE_B_MICRO = {"50m": MID_MICRO, "100m": BIG_MICRO, "200m": GIANT_MICRO}  # micro-batch rows per size, as its 1B runs
# validations: four per doubling of rollouts (twice the 200m's G_AT), at 1, 1.25, 1.5 and 1.75 x each power of two from
# 4,096 (round numbers, so on a step boundary for most batches)
F_AT = tuple(2 ** k * q // 4 for k in range(12, 24) for q in (4, 5, 6, 7))


def f_base(size):
    return f"chess/bases/cot410noinj_{size}_5B@1875"


def f_name(size, prompts, lr):
    return f"{size}_5B_noinj_b{prompts}x{MINIBATCHES}_n{N}_lr{lr:g}_lv"


def f_job(size, prompts, lr, budget):
    return lv_job(f_base(size), FIVE_B_MICRO[size], f_name(size, prompts, lr), prompts, lr, budget, F_AT)


def pack_seq(jobs, prefix, per_pod):
    """One-GPU pods running per_pod jobs one after another (pack.py queues a job until the GPU frees), the longest (most
    steps) paired with the shortest so the pods finish together."""
    jobs = sorted(jobs, key=lambda j: -int(j["cmds"][1][j["cmds"][1].index("--steps") + 1]))
    pods = [[] for _ in range(-(-len(jobs) // per_pod))]
    for i, j in enumerate(jobs):
        k, r = divmod(i, len(pods))
        pods[r if k % 2 == 0 else len(pods) - 1 - r].append(j)
    return {f"{prefix}{i}": {"data": [DATA], "jobs": js} for i, js in enumerate(pods)}


def five_a_plans(size):
    """pod -> plan, a 5B-ladder size's phase A: 32 ... 512 rollouts per update x all five rates to 256k, two per pod."""
    return pack_seq([f_job(size, p, lr, G_A_BUDGET) for p in G_A_PROMPTS for lr in LRS], "a", 2)


def five_b_plans(size, lrs):
    """pod -> plan, a 5B-ladder size's phase B: every batch size at the two rates phase A picked to G_BUDGET, a run per
    pod; the phase-A runs at those rates continue from 256k (their COMPLETE.json moved aside first)."""
    return {f"b{i}": {"data": [DATA], "jobs": [j]} for i, j in enumerate([f_job(size, p, lr, G_BUDGET[p]) for p in sorted(MID) for lr in lrs])}


EXT_BUDGET, EXT_VAL = 2 ** 23, 2 ** 18  # the 20m / 20m-5B continuations: to 8M rollouts, a validation every 262,144
EXT_CELLS = {8e-5: (16, 32, 64, 128, 256), 1.13e-4: (64, 128, 256)}  # lr: prompts per update (256 ... 4,096 rollouts)
def ext_job(model, prompts, lr):
    """A 20m-1B or 20m-5B 10-update-warmup run (the 1B's <run>_wu10 redo, continued to 2M by cont_plans: the run the page
    shows up to 2M; every one on one GPU) continued from its 2M ckpt.pt to EXT_BUDGET (its COMPLETE.json moved aside to
    COMPLETE_2M.json on S3 first): the run's own flags (the same code path, no --fast), plus 32 validation samples, every
    validation's weights kept and a full GPU (44 GB sampler budget)."""
    base, name = (BASE, run_name(prompts, lr) + "_wu10") if model == "20m" else (B5_BASE, b5_name(prompts, lr))
    per_step, run = MINIBATCHES * prompts * N, f"runs/{DATA}/rls/{name}"
    return {"run": run, "done": "COMPLETE.json", "inputs": [base], "share": 1.0, "gpus": 1, "cmds": [GATE_WU, [
        "fastrl.py", "--base", base, "--data", f"data/{DATA}", "--out", run, "--batch", str(MINIBATCHES * prompts),
        "--minibatches", str(MINIBATCHES), "--n", str(N), "--micro", str(MICRO), "--lr", f"{lr:g}", "--seed", "0",
        "--steps", str(EXT_BUDGET // per_step), "--val-rollouts", str(EXT_VAL), "--val-n", "32", "--save-val-ckpts", "--warmup-updates", str(WU),
        "--patience", "1000000", "--collapse", "0.5", "--decode-mem-gb", "44", "--wandb-project", "synth-chess-rls",
        "--wandb-id", wandb_id(name)]]}


def ext_plans():
    """pod -> plan: the 20m-1B and 20m-5B continued from 2M to 8M rollouts, whether the frontier bends into a sigmoid. The
    same cells for both: lr 8e-5 at 256 ... 4,096 rollouts per update and 1.13e-4 at 1,024 ... 4,096, which bracket the
    band's predicted position (B/lr^2 ~ x^0.6) by a factor 2 on each side at 4M and 8M; one run per one-GPU pod. The 1B's
    are the _wu10 runs, whose 0-2M curve the page shows (the 20-step-warmup originals differ by up to 3 points at 2M)."""
    jobs = [ext_job(m, p, lr) for m in ("20m", "20m-5b") for lr, ps in EXT_CELLS.items() for p in ps]
    return {f"{'w' if '_1B_' in j['run'] else 'f'}{i % 8}": {"data": [DATA], "jobs": [j]} for i, j in enumerate(jobs)}


def choose_giant_lrs(root, name=g_name):
    """Phase B's rates from phase A's best.json files under root (runs/<DATA>/rls synced): per rate, the best batch's
    score (validation pass@1 smoothed over three neighbouring validations) at each budget from 64k to 256k, averaged over
    those budgets; the two adjacent rates (a factor sqrt 2 apart) with the highest sum. Returns (lrs, per-rate means).
    name(prompts, lr): the run names (the 200m's; a 5B ladder size's: lambda p, lr: f_name(size, p, lr))."""
    means = {}
    for lr in LRS:
        env = {}
        for p in G_A_PROMPTS:
            f = os.path.join(root, name(p, lr), "best.json")
            if not os.path.exists(f):
                continue
            h = json.load(open(f))["history"]
            s = [v for _, v in h]
            for i, (step, _) in enumerate(h):
                n = step * MINIBATCHES * p * N
                if 2 ** 16 <= n <= G_A_BUDGET:
                    env[n] = max(env.get(n, 0), sum(s[max(0, i - 1):i + 2]) / len(s[max(0, i - 1):i + 2]))
        means[lr] = 100 * sum(env.values()) / len(env) if env else float("-inf")
    i = max(range(len(LRS) - 1), key=lambda i: means[LRS[i]] + means[LRS[i + 1]])
    return (LRS[i], LRS[i + 1]), means


# The band ladders: B2-B4 RL data the size of B1's (chess_rlb_<band>full: 24,800 train puzzles, the 300 validation puzzles
# of rl_bands_full; built by datagen/rl_bands_eq_cands.py, rl_bands_eq.py and rl_band_data.py), each run with the 5B ladder's
# protocol on every size: the 5B bases, two rates per size (B1's pairs), the eight batch sizes (32 ... 4,096 rollouts per
# update), to the standard budgets (8M rollouts for the 20m, 4M for the 50m, 2M for the 100m, 1M for the 200m: about equal
# training FLOPs), the smaller batches stopping earlier as on B1 (at 2^18 rollouts per prompt per update: 512k at 32
# rollouts per update, 1M at 64, ...; at most 4,096 steps). lv_job's flags, F_AT validations; one run per one-GPU pod.
BAND_LRS = {"20m": (8e-5, 1.13e-4), "50m": (5.66e-5, 8e-5), "100m": (5.66e-5, 8e-5), "200m": (4e-5, 5.66e-5)}
BAND_BUDGET = {"20m": 2 ** 23, "50m": 2 ** 22, "100m": 2 ** 21, "200m": 2 ** 20}
BAND_MICRO = {"20m": MICRO, **FIVE_B_MICRO}


def band_budget(size, prompts):
    return min(BAND_BUDGET[size], 2 ** 18 * prompts)


def band_name(size, band, prompts, lr):
    return f"{size}_5B_{band.upper()}_b{prompts}x{MINIBATCHES}_n{N}_lr{lr:g}_lv"


def band_job(size, band, prompts, lr):
    return lv_job(f_base(size), BAND_MICRO[size], band_name(size, band, prompts, lr), prompts, lr, band_budget(size, prompts),
                  F_AT, data=f"chess_rlb_{band.lower()}full")


def band_plans(band):
    """tag suffix -> plan: every size x rate x batch size of a band's ladder, one run per one-GPU pod."""
    jobs = [band_job(size, band, p, lr) for size, lrs in BAND_LRS.items() for lr in lrs for p in sorted(MID)]
    return {j["run"].rsplit("/", 1)[1]: {"data": [f"chess_rlb_{band.lower()}full"], "jobs": [j]} for j in jobs}


# The rounded-law ladders (user 2026-12-14): the band ladders' runs (BAND_LRS x the eight batch sizes to band_budget,
# lv_job's flags, F_AT) from the rounded-law bases, on the 2^20-puzzle bands, rewarding only well-formed responses.
# Bases: each size pretrained on 100 tokens of games per non-embedding parameter at the rounded law of the step and the
# rate (plans/pt_tpp_plan.py: the step to a factor of 2, the rate on the sqrt-2 ladder), then SFT'd on the cot410tpp
# traces of the 410m of that recipe, final step (chess/bases/cot410tpp_rnd_<size>@1875). Data: chess_rlm_<band>
# (datagen/rl_bands_1m.py, rl_band_data.py: 2^20 train and 300 validation puzzles of the band from the Lichess puzzle
# database, none from a 2022 game or the SFT pool), so the largest budget, 8M rollouts of 16 a puzzle, sees half of
# them once. fastrl --reward strict (tasks.Chess.well_formed: the think block closed once, exactly one complete move
# before every <call_env>, nothing after the last); validation keeps the score.
# b3 (user 2026-12-15; rating 1600-1999): its 2^20 puzzles keep the 2022 games' (without them the band is ~50k short),
# and its ladder runs one run per GPU from its own state dir (drivers/rnd_ladder.py --solo). The drivers' default bands
# are the first two, the ladders launched together on 2026-12-14.
RND_BANDS = ("b1", "b2", "b3")


def rnd_base(size):
    return f"chess/bases/cot410tpp_rnd_{size}@1875"


def rnd_name(size, band, prompts, lr):
    return f"{size}_rnd_{band.upper()}_b{prompts}x{MINIBATCHES}_n{N}_lr{lr:g}_lv"


def rnd_job(size, band, prompts, lr):
    j = lv_job(rnd_base(size), BAND_MICRO[size], rnd_name(size, band, prompts, lr), prompts, lr, band_budget(size, prompts),
               F_AT, data=f"chess_rlm_{band.lower()}")
    return {**j, "cmds": [j["cmds"][0], [*j["cmds"][1], "--reward", "strict"]]}


def rnd_plans(band):
    """tag suffix -> plan: every size x rate x batch size of a band's rounded-law ladder, one run per one-GPU pod."""
    jobs = [rnd_job(size, band, p, lr) for size, lrs in BAND_LRS.items() for lr in lrs for p in sorted(MID)]
    return {j["run"].rsplit("/", 1)[1]: {"data": [f"chess_rlm_{band.lower()}"], "jobs": [j]} for j in jobs}


# The rounded-law ladders' small-batch cells (user 2026-12-14: so the larger sizes have RL checkpoints, and teachers to
# distil, at small compute). One prompt per update, below the ladders' smallest batch of two prompts: the 50m at 16
# rollouts per update, the 100m at 16 and 8, the 200m at 16, 8 and 4 (a rollout of the 50m / 100m / 200m costs about
# 2 / 4 / 6 times the 20m's, whose smallest batch is 32). Under 16 the group is the batch: 8 or 4 samples of the one
# prompt (fastrl --n), so the advantage is over that group. Both rates of the size, 4,096 steps (2^14 x the group's
# rollouts: 262k, 131k, 66k), rnd_job's flags and validations.
RND_SMALL = {"50m": (16,), "100m": (16, 8), "200m": (16, 8, 4)}  # size: the rollouts per update, one prompt's group each
# The equal ladders (user 2026-12-16): ten batch sizes a size, the range halving with each size up as a rollout's cost
# about doubles: the 20m 32 ... 16,384 rollouts per update, the 50m 16 ... 8,192, the 100m 8 ... 4,096, the 200m
# 4 ... 2,048, so every size's largest batch takes 512 updates of its standard budget and its smallest is one prompt
# (two for the 20m). The ladders as launched end at 4,096 for every size: the 20m's 8,192 and 16,384 and the 50m's
# 8,192 are drivers/rnd_ladder.py --prompts' rungs, and the 200m's runs at 4,096 are left out of the comparisons
# (the frontiers and the teacher picks: rnd_in_range).
RND_TOP = {"20m": 1024, "50m": 512, "100m": 256, "200m": 128}  # size: its largest batch, prompts per update (x N samples)


def rnd_in_range(size, rollouts):
    """Whether a batch of `rollouts` per update is in the size's equal ladder."""
    return rollouts <= N * RND_TOP[size]
# The first checkpoint a teacher size is distilled from, about equal in training compute across the sizes (user
# 2026-12-14: with the small batches, distil the larger sizes from earlier than 4,096 rollouts): 4,096 rollouts of the
# 50m, 2,048 of the 100m, 1,024 of the 200m, each about 1.5-1.8k TFLOPs. The small-batch cells of the 100m and 200m, the
# only ones with 16 updates behind them that early, validate and keep their weights four times per doubling from there
# (rnd_at). RND_LOW: the end of the first TFLOPs bin drivers/pick_teachers.py picks a best checkpoint in (1e4 for the
# earlier ladders), so the checkpoints between the first and 5k TFLOPs can be teachers too.
RND_FIRST, RND_LOW = {"50m": 4096, "100m": 2048, "200m": 1024}, 1250.0


def rnd_at(size):
    """The validation budgets of a size's small-batch cells: F_AT, from the size's first distilled checkpoint on."""
    return tuple(x for x in (2 ** k * q // 4 for k in (10, 11) for q in (4, 5, 6, 7)) if x >= RND_FIRST[size]) + F_AT


def rnd_small_name(size, band, n, lr):
    return f"{size}_rnd_{band.upper()}_b1x{MINIBATCHES}_n{n}_lr{lr:g}_lv"


def rnd_small_job(size, band, n, lr):
    """A small-batch cell's run. The 100m's and 200m's were started over with rnd_at's early validations (their first
    start, 15 minutes long, had F_AT only), so they log to a new W&B id, rls-<name>-r2."""
    name = rnd_small_name(size, band, n, lr)
    j = lv_job(rnd_base(size), BAND_MICRO[size], name, 1, lr, 2 ** 14 * n, rnd_at(size), data=f"chess_rlm_{band.lower()}", n=n)
    c = [*j["cmds"][1], "--reward", "strict"]
    if rnd_at(size) != F_AT:
        c[c.index("--wandb-id") + 1] = f"rls-{name}-r2"
    return {**j, "cmds": [j["cmds"][0], c]}


def rnd_small_plans(band):
    """tag suffix -> plan: the band's small-batch cells, one run per one-GPU pod."""
    jobs = [rnd_small_job(size, band, n, lr) for size, ns in RND_SMALL.items() for lr in BAND_LRS[size] for n in ns]
    return {j["run"].rsplit("/", 1)[1]: {"data": [f"chess_rlm_{band.lower()}"], "jobs": [j]} for j in jobs}


# The 500-token ladders (user 2026-12-20: "switch to using 10M 20M 50M 100M as our main 4 models, and 10M can go to
# 16M rollouts (using all the data exactly once with group size 16), 20M can go to 8M, 50M go to 4M, and 100M go to
# 2M ... rl vs distill on B1 - B3 as usual ... let's move all batch sizes down a rung so 32 to 16k for 10M ... same lrs
# for 10M and 20M ... no rl for 5m and 200m"). Bases: each size pretrained on 500 tokens of games per non-embedding
# parameter of the shuffled Lichess 2022 corpus (chess_l22s), then SFT'd for 10,000 steps on two half-length traces of
# each of 320,000 puzzles of the RL supply (chess_cot320k4x2_noinj), final step: chess/bases/cot320k4x2_<size>@10000.
# Data: chess_rl5_<band>, the 2^20-puzzle bands again, built against that SFT config (rl_band_data.py). The equal
# ladders one rung down: ten batch sizes a size, doubling, the range halving with each size up: the 10m 32 ... 16,384
# rollouts per update, the 20m 16 ... 8,192, the 50m 8 ... 4,096, the 100m 4 ... 2,048. From 32 rollouts on a batch is
# prompts of 16 samples; 16, 8 and 4 are one prompt whose group is the batch (fastrl --n), as the rounded-law
# ladders' small-batch cells. Budgets: 2^24 rollouts for the 10m (each of the band's 2^20 puzzles once), 2^23, 2^22,
# 2^21; a run stops at 4,096 steps (2^14 x its rollouts per update) where that is earlier, as before. rnd_job's flags:
# fastrl --reward strict, F_AT validations with the weights kept; the one-prompt cells of the 50m and 100m validate
# from the size's first distilled checkpoint on (rnd_at).
T5_LRS = {"10m": (8e-5, 1.13e-4), "20m": (8e-5, 1.13e-4), "50m": (5.66e-5, 8e-5), "100m": (5.66e-5, 8e-5)}
T5_BUDGET = {"10m": 2 ** 24, "20m": 2 ** 23, "50m": 2 ** 22, "100m": 2 ** 21}
T5_TOP = {"10m": 2 ** 14, "20m": 2 ** 13, "50m": 2 ** 12, "100m": 2 ** 11}  # size: its largest batch, rollouts per update
T5_MICRO = {"10m": MICRO, **{size: BAND_MICRO[size] for size in ("20m", "50m", "100m")}}
T5_STEPS, T5_RUNGS = 4096, 10
# The first checkpoint a teacher size is distilled from, at the rounded-law ladders' rollout counts (RND_FIRST: 4,096 of
# the 50m, 2,048 of the 100m) and twice the 50m's for the 20m, the new smallest teacher (drivers/rnd_opd.py --t5).
T5_FIRST = {"20m": 8192, "50m": 4096, "100m": 2048}


def t5_base(size):
    return f"chess/bases/cot320k4x2_{size}@10000"


def t5_data(band):
    return f"chess_rl5_{band.lower()}"


def t5_batches(size):
    """The size's ten batch sizes, rollouts per update, smallest first."""
    return [T5_TOP[size] >> k for k in range(T5_RUNGS - 1, -1, -1)]


def t5_cell(rollouts):
    """(prompts per update, samples per prompt) of a batch of `rollouts` per update."""
    assert rollouts in (4, 8) or rollouts % N == 0, rollouts
    return (rollouts // N, N) if rollouts >= N else (1, rollouts)


def t5_budget(size, rollouts):
    return min(T5_BUDGET[size], MINIBATCHES * T5_STEPS * rollouts)


def t5_name(size, band, rollouts, lr):
    prompts, n = t5_cell(rollouts)
    return f"{size}_t5_{band.upper()}_b{prompts}x{MINIBATCHES}_n{n}_lr{lr:g}_lv"


def t5_job(size, band, rollouts, lr):
    (prompts, n), at = t5_cell(rollouts), rnd_at(size) if size in RND_FIRST and rollouts <= N else F_AT
    j = lv_job(t5_base(size), T5_MICRO[size], t5_name(size, band, rollouts, lr), prompts, lr, t5_budget(size, rollouts), at,
               data=t5_data(band), n=n)
    return {**j, "cmds": [j["cmds"][0], [*j["cmds"][1], "--reward", "strict"]]}


def t5_runs(band):
    """(size, rollouts per update, rate) of every run of a band's ladder: 4 sizes x 2 rates x 10 batch sizes."""
    return [(size, b, lr) for size, lrs in T5_LRS.items() for lr in lrs for b in t5_batches(size)]


def t5_plans(band):
    """tag suffix -> plan: every run of a band's 500-token ladder, one run per one-GPU pod."""
    jobs = [t5_job(*cell[:1], band, *cell[1:]) for cell in t5_runs(band)]
    return {j["run"].rsplit("/", 1)[1]: {"data": [t5_data(band)], "jobs": [j]} for j in jobs}


# The 500-token start-matched ladder (user 2026-12-21: "we need to do start matched with 10M - 100M models"; "launch the
# rl vs distill with these start matched models on B3"; as the rounded-law one below): the 20m, 50m and 100m start RL
# at the 10m's level. Their bases are forward-KL students of the 500-token 10m base (fkl.py, the full-vocabulary forward
# KL on 1,024,000 traces of the 10m, one of each of 341,333 distinct RL train prompts of B1, B2 and B3; 8,000 steps of
# 128 traces at twice the student's pretraining rate, 4e-3 / 4e-3 / 2.83e-3, 100 warmup steps, cosine to 10%), each
# with its residual stream scaled by 1/4 along the network's exact scale symmetry so that fp16 sampling stays in range
# (the training had grown every weight matrix about 1.7x; the fp32 forward is bit-identical): chess/bases/
# fklt5_10m_<size>. Their ladder is the band's 500-token ladder from those bases (t5m of t5_job), runs
# <size>_t5m_<BAND>_... on the same data. The 10m is not distilled: its ladder is the 500-token one.
T5M_SIZES = ("20m", "50m", "100m")
# The start-matched students, by the word in their runs' names. t5m: fkl.py's weight decay 0.01, the weights grown 1.7x
# and rescaled for fp16. t5w (user 2026-12-22: "start the rl vs distill again for these new models ... for both B2 and
# B3"): the same distillation with pretraining's weight decay, 0.1 (fkl.py --weight-decay): no growth (weights 0.74 to
# 0.87x their bases'), no rescale, fp16-safe as trained.
T5M_BASES = {"t5m": "chess/bases/fklt5_10m_{}", "t5w": "chess/bases/fklt5wd_10m_{}"}


def t5m_base(size, word="t5m"):
    """The size's start-matched base: the forward-KL student of the 500-token 10m base; for the 10m, that base."""
    return t5_base(size) if size == "10m" else T5M_BASES[word].format(size)


def t5m(job, size, band, word="t5m"):
    """A 500-token ladder job of the size (t5_job) as the start-matched ladder's: from the size's start-matched base,
    the run named <size>_<word>_<BAND>_... (its run dir, --out and W&B id)."""
    assert size in T5M_SIZES, size
    old, new = f"{size}_t5_{band.upper()}_", f"{size}_{word}_{band.upper()}_"
    return json.loads(json.dumps(job).replace(t5_base(size), t5m_base(size, word)).replace(old, new))


def t5m_runs(band):
    """(size, rollouts per update, rate) of every run of a band's start-matched ladder: 3 sizes x 2 rates x 10 batch sizes."""
    return [cell for cell in t5_runs(band) if cell[0] in T5M_SIZES]


# The 500-token data-constrained ladder (user 2026-12-26: "test out what happens when data constrained, so instead of a
# 1M sizes trainined dataset, let's just do a 1024 sizes dataset for each. Randomley selected. Keep the same vals ...
# redo rl vs distill for B1-B3"; "do 16M rollouts for 10M, 8M for 20M, ... like we did intiially"): every run of the
# band's 500-token ladder again, same bases, rates, batch sizes, budgets and validations, on chess_rl5k_<band>: 1,024
# of the band's 2^20 train puzzles (datagen/rl_subset.py, seed 0) and its 300 validation puzzles. Runs
# <size>_t5k_<BAND>_... under runs/chess_rl5k_<band>/. The 10m at 2^24 rollouts samples each puzzle 16 times in 1,024
# epochs. The cells of more than 1,024 prompts a step (4 x the update's: the 10m's two largest batches and the 20m's
# largest) take 2 or 4 whole epochs a step (fastrl.PromptOrder).
T5K = "t5k"


def t5k_data(band):
    return f"chess_rl5k_{band.lower()}"


def t5k(job, size, band):
    """A 500-token ladder job of the size (t5_job) as the data-constrained ladder's: on the band's 1,024-puzzle data,
    the run named <size>_t5k_<BAND>_... (its run dir, --out and W&B id)."""
    old, new = f"{size}_t5_{band.upper()}_", f"{size}_{T5K}_{band.upper()}_"
    return json.loads(json.dumps(job).replace(t5_data(band), t5k_data(band)).replace(old, new))


# The rounded-law start-matched ladder (user 2026-12-15; as the 5B bases' B3 start-matched ladder of 2026-12-02): the
# 50m, 100m and 200m start RL at the 20m's level. Their bases are forward-KL students of the rounded-law 20m base
# (fkl.py on 320,000 traces of the 20m, one of each of 106,667 distinct RL train prompts of B1, B2 and B3; 5,000 steps
# of 64 traces at twice the student's pretraining rate, 4e-3 / 4e-3 / 2.83e-3, a 5% warmup, cosine to 1%):
# chess/bases/fklrnd20m_<size>. Their ladder is the band's rounded-law ladder, the small-batch cells included, from
# those bases (rndfkl of rnd_job and rnd_small_job). The 20m is not distilled: its ladder is the rounded-law one.
RNDFKL_SIZES = ("50m", "100m", "200m")


def rndfkl_base(size):
    """The size's start-matched base: the forward-KL student of the rounded-law 20m base; for the 20m, that base."""
    return rnd_base(size) if size == "20m" else f"chess/bases/fklrnd20m_{size}"


def rndfkl(job, size, band):
    """A rounded-law ladder job of the size (rnd_job, rnd_small_job) as the start-matched ladder's: from the size's
    start-matched base, the run named <size>_rndfkl_<BAND>_... (its run dir, --out and W&B id)."""
    assert size in RNDFKL_SIZES, size
    old, new = f"{size}_rnd_{band.upper()}_", f"{size}_rndfkl_{band.upper()}_"
    return json.loads(json.dumps(job).replace(rnd_base(size), rndfkl_base(size)).replace(old, new))


# The keep-pad reruns (user 2026-12-16). The chess pad is its <bos> (id 0). The sampler ended a row at a sampled pad and
# left the pad out of the loss, an ending nothing penalised: runs learned to end their thinking with it (rollouts
# without a closed think block and without a call, none of them at the length caps, the score falling with them). Seen
# in 9 of the 50m's ladder runs on B2 and B3, late, and in most of the start-matched ladder. fastrl --keep-pad keeps a
# sampled pad in the row as a trained token, as verl does (model.Decoder keep_pad). The runs that showed it are run
# again with it under names of their own, the first runs left as they are: <size>_rndkp_<BAND>_... and, start-matched,
# <size>_rndfklkp_<BAND>_... (drivers/rnd_ladder.py --rerun).
RND_KP = {"rnd": "rndkp", "rndfkl": "rndfklkp"}  # a ladder's run-name word: its keep-pad reruns'
RND_RUN = re.compile(r"(\d+m)_(rnd|rndfkl)_(B\d)_b(\d+)x4_n(\d+)_lr([0-9.e-]+)_lv")


def rnd_parse(name):
    """(size, kind, band, prompts per update, group size, rate) of a rounded-law or start-matched ladder run's name
    (rnd_name, rnd_small_name; rndfkl's)."""
    size, kind, band, prompts, n, lr = RND_RUN.fullmatch(name).groups()
    return size, kind, band.lower(), int(prompts), int(n), float(lr)


def keep_pad(job, size, band):
    """A rounded-law ladder job of the size (rnd_job, rnd_small_job; as it is or rndfkl's) with fastrl --keep-pad, the
    run named <size>_rndkp_<BAND>_... or <size>_rndfklkp_<BAND>_... (its run dir, --out and W&B id)."""
    s = json.dumps(job)
    for kind, new in RND_KP.items():
        s = s.replace(f"{size}_{kind}_{band.upper()}_", f"{size}_{new}_{band.upper()}_")
    j = json.loads(s)
    assert j["run"] != job["run"], job["run"]
    return {**j, "cmds": [*j["cmds"][:-1], [*j["cmds"][-1], "--keep-pad"]]}


def with_reruns(ledger, reruns):
    """A ladder's ledger with every rerun (a row with "of", in the ledgers of drivers/rnd_ladder.py --rerun) in its first
    run's place: the first run's row leaves its pod, and the reruns' pods join the ledger with the rows whose first runs
    the ledger has. The ladder then has one run per cell, the rerun where there is one: what the pages show, and what
    the distillations' teachers are picked from (drivers/rnd_opd.py --rerun)."""
    first = {row["run"] for pod in ledger["pods"] for row in pod["rows"]}
    more = [{**pod, "rows": [row for row in pod["rows"] if row.get("of") in first]} for led in reruns for pod in led["pods"]]
    of = {row["of"] for pod in more for row in pod["rows"]}
    return {**ledger, "pods": [{**pod, "rows": [row for row in pod["rows"] if row["run"] not in of]} for pod in ledger["pods"]]
            + [pod for pod in more if pod["rows"]]}



# The even-validation sweep: the 20m and 50m pretrained on 5B tokens (f_base), on B1, a full grid to 2^21
# rollouts with the same validation budgets for every run: four per doubling evenly spaced in log rollouts from 4,096 (EV_AT,
# each rounded to a 16th of its power of two, then to the run's step), 32 samples per puzzle, every validation's weights kept.
# Grid: 8 batch sizes (32 ... 4,096 rollouts per update) x 6 rates sqrt 2 apart (EV_LRS: the 20m's five plus 2.26e-4, the 50m's
# shifted one rung down), and batch 16 (one prompt per update) to 2^18 for the small budgets' corner. lv_job's recipe otherwise
# (10-update warmup, --collapse 0.5, --fast), no startup tests (the pods' code passed them on the band ladders). Seed 0 for
# every cell; seed 1 for the cells within 1.5 points of a budget's best, picked as the seed-0 budgets complete
# (drivers/ev_sweep.py: NEAR). Packed by memory
# (EV_SHARE, EV_MEM: micro-batch rows and the sampler's KV budget scaled with the GPU share; the band ladders' settings).
EV_LRS = {"20m": (4e-5, 5.66e-5, 8e-5, 1.13e-4, 1.6e-4, 2.26e-4), "50m": (2.83e-5, 4e-5, 5.66e-5, 8e-5, 1.13e-4, 1.6e-4)}
EV_PROMPTS, EV_BUDGET, EV_CORNER = (1, 2, 4, 8, 16, 32, 64, 128, 256), 2 ** 21, 2 ** 18
EV_T = tuple(4096 * 2 ** (k / 4) for k in range(37))  # the target budgets, 4,096 ... 2^21 rollouts
EV_AT = tuple(round(t / 2 ** (math.floor(math.log2(t)) - 4)) * 2 ** (math.floor(math.log2(t)) - 4) for t in EV_T)
EV_SHARE = {"20m": {1: 1 / 4, 2: 1 / 4, 4: 1 / 3, 8: 1 / 3, 16: 1 / 3}, "50m": {1: 1 / 3, 2: 1 / 2, 4: 1 / 2, 8: 1 / 2}}
EV_FULL = {"20m": 1 / 2, "50m": 1.0}  # the larger batches' share
EV_MEM = {("20m", 4): (16, 12), ("20m", 3): (16, 16), ("20m", 2): (32, 24), ("50m", 3): (8, 12), ("50m", 2): (16, 24), ("50m", 1): (32, 60)}


def ev_name(size, prompts, lr, seed):
    return f"{size}_5B_B1_b{prompts}x{MINIBATCHES}_n{N}_lr{lr:g}_s{seed}_ev"


def ev_budget(prompts):
    return EV_CORNER if prompts == 1 else EV_BUDGET


def ev_val_at(prompts, budget):
    """The run's validation budgets below `budget` (validated too, by --val-rollouts): each EV_AT budget rounded to a
    multiple of the run's step (4 x prompts x 16 rollouts), at least one step."""
    s = MINIBATCHES * prompts * N
    return sorted({round(t / s) * s for t in EV_AT if s <= round(t / s) * s < budget})


def ev_share(size, prompts):
    return EV_SHARE[size].get(prompts, EV_FULL[size])


def ev_job(size, prompts, lr, seed, budget=None):
    """A sweep cell to `budget` rollouts (default ev_budget; a seed-1 run stops at twice the last budget where its cell is
    near-optimal and is continued from its ckpt.pt, the same run dir, when a later budget flags it)."""
    share, budget, name = ev_share(size, prompts), budget or ev_budget(prompts), ev_name(size, prompts, lr, seed)
    micro, mem = EV_MEM[(size, round(1 / share))]
    per_step, run = MINIBATCHES * prompts * N, f"runs/{DATA}/rls/{name}"
    return {"run": run, "done": "COMPLETE.json", "inputs": [f_base(size)], "share": share, "gpus": 1, "cmds": [[
        "fastrl.py", "--base", f_base(size), "--data", f"data/{DATA}", "--out", run, "--batch", str(MINIBATCHES * prompts),
        "--minibatches", str(MINIBATCHES), "--n", str(N), "--micro", str(micro), "--lr", f"{lr:g}", "--seed", str(seed),
        "--steps", str(budget // per_step), "--val-rollouts", str(budget), "--val-at", *map(str, ev_val_at(prompts, budget)),
        "--val-n", "32", "--save-val-ckpts", "--warmup-updates", str(WU), "--patience", "1000000", "--collapse", "0.5",
        "--fast", "--decode-mem-gb", str(mem), "--wandb-project", "synth-chess-rls", "--wandb-id", wandb_id(name)]]}


def ev_jobs(seed=0):
    """Every seed-`seed` cell of the even-validation sweep."""
    return [ev_job(size, p, lr, seed) for size in EV_LRS for p in EV_PROMPTS for lr in EV_LRS[size]]


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):  # no out dir, or --help
        sys.exit(__doc__)
    for pod, plan in redo_plans().items():
        json.dump(plan, open(f"{sys.argv[1]}/rls20r-{pod}.json", "w"), indent=1)
    for pod, plan in mid_plans().items():
        json.dump(plan, open(f"{sys.argv[1]}/rls50m-{pod}.json", "w"), indent=1)
    for pod, plan in wide_plans().items():
        json.dump(plan, open(f"{sys.argv[1]}/rls100m-{pod}.json", "w"), indent=1)
    for pod, plan in plans().items():
        path = f"{sys.argv[1]}/rls2-{pod}.json"
        json.dump(plan, open(path, "w"), indent=1)
        print(path, len(plan["jobs"]), "jobs,", sum(j["share"] * j["gpus"] for j in plan["jobs"]), "GPUs of shares")
