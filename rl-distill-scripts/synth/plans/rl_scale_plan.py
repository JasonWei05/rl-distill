"""The batch size x learning rate RL sweep's pack.py plans (after DeepSeek LLM, arXiv 2401.02954, section 3.1: the
optimal batch size and learning rate as functions of the compute budget).

Base: the 20m pretrained on 1B tokens, SFT'd on the cot410 noinj traces (chess/bases/cot410noinj_20m_1B@1875). Data:
chess_rlb_b1full (rl_bands.py --n-train 0 + rl_band_data.py: every B1 puzzle of the RL pool outside the 300 validation
puzzles' games; validation on those 300 x 16 samples).
fastrl.py: GRPO, PPO clip x TIS (cap 2), group size 16, 4 updates per step of PROMPTS prompts each, 20 warmup steps,
constant lr. Every run trains to its rollout budget (no patience stop; --collapse 0.5 ends a collapsed run) and
validates every 32,768 rollouts, so every (batch, lr) has scores at the same budgets; best.json keeps the cumulative
training TFLOPs of each validation. A constant lr makes a run's score at a smaller budget the score of a run planned for
that budget, and a finished run continued to a larger budget (same run dir, more --steps) that budget's run.

Grid: 8 batch sizes (2 .. 256 prompts per update, x 16 rollouts) x LRS (sqrt 2 apart). Budgets: 2^21 rollouts; 2^20 for
4 and 8 prompts and 2^19 for 2 (small batches leave the frontier early). Runs of up to 32 prompts per update also
validate at 8,192 and 16,384 rollouts (EARLY).
FIRST: the preliminary grid (lr 1e-5 .. 1.6e-4, 2x apart; 2^20 rollouts, 2^21 at 256 prompts; a GPU each, two 16-prompt
runs per GPU). Its 16- and 64-prompt runs at LRS continue to 2^21 (the done marker COMPLETE.json removed on S3 first);
its 4- and 16-prompt runs at LRS are run again for their first 32,768 rollouts as <run>_early, for the EARLY validations.

PODS: (GPUs, borrowed capacity: preemptible; a relaunched pod resumes from S3). A run has a
GPU to itself, except 2 and 4 prompts (four / two per GPU) and 8 prompts (two per GPU). No run takes more than one GPU
(user, 19:40Z), but the two that had started on more: 256 prompts at 5.66e-5 on 4 and 128 prompts at 1.13e-4 on 2
(a 44 GB KV budget: at 60 a rank fills its GPU, 79 GB, and the first backward fails to allocate).
(Launched 2026-11-23 16:36Z as four pods with the later jobs queued; at 17:50Z mid, b1024 and big were restarted with
these plans and the queued jobs moved to new pods, half of them on borrowed capacity; 4-GPU pods stayed queued, so the
one-GPU and two-GPU jobs went to 2-GPU pods at 18:20Z: the borrowed ones started within minutes, the others stayed
queued (the dedicated capacity was the 12 GPUs in use), so every new pod is a borrowed 2-GPU pod from 18:40Z, and the
256-prompt run that had not started runs on 2 GPUs. The 16-prompt runs shared GPUs in pairs until 17:50Z.)
bench.py on an H100, s per step alone at 4 / 16 / 64 prompts per update: 5.3 / 11.4 / 38.6, a validation 39-43 s; two
16-prompt runs on a GPU 17.7 each; four 4-prompt runs 10.3 each (2x the throughput); four 16-prompt runs do not fit
(22 GB each at an 12 GB KV budget). The preliminary grid: about 48 / 49 / 98 / 63 rollouts per second per run at
4 / 16 (two per GPU) / 64 / 256 prompts on one GPU.

The 100m (WIDE: chess/bases/cot410noinj_100m_1B@1875, the same data and recipe), a wide first grid as the 20m's
preliminary one: 4 batch sizes 4x apart x 4 rates 2x apart, 2^20 rollouts (2^21 at 256 prompts), validations at 8,192
and 16,384 too up to 16 prompts. fastrl from 80ba29b7: zero-advantage groups stay out of the update and of the TFLOPs.
Its KV cache is twice the 20m's per token and its activations about three times: a 30 GB KV budget, 24-row
micro-batches; 4 prompts two runs per GPU (a 12 GB KV budget), the others a GPU each (40 GB). Seven borrowed 2-GPU
pods (w...); w64 first runs the fastrl tests of the update.

The 100m was stopped on 2026-11-24 ~01:20Z (user: the 50m first); its partial runs stay on S3.

The 50m (MID: chess/bases/cot410noinj_50m_1B@1875, the same data and recipe), the detailed grid at once: 8 batch sizes
(32 .. 4,096 rollouts per update) x 4 rates sqrt 2 apart, the band shifted with the batch along the 20m's ridge (4e-5 ..
1.13e-4 up to 256 rollouts per update, 5.66e-5 .. 1.6e-4 from 512). Budgets 2^19 at 32, 2^20 at 64 - 256, 2^21 from
512. 32 samples per validation puzzle (half the sampling variance of 16), the weights of every validation kept
(--save-val-ckpts), validations at 8,192 and 16,384 too up to 512 rollouts per update; fastrl with zero-advantage
groups out of the update. Every run first runs the one-GPU fastrl tests of these options (the run starts only if they
pass). A run per GPU; 32 and 64 rollouts per update two per GPU. Borrowed 2-GPU pods m<rollouts per update>[a|b].

The 20m redo (REDO, 2026-11-24): the 20-step warmup costs a run about 40 x (rollouts per update) of effective rollouts,
which biased the small budgets against large batches. Every 20m grid cell (the 5 rates x 8 batch sizes) again with a
10-update warmup (--warmup-updates 10: ~5 x batch rollouts lost), as <run>_wu10, only up to the first validation budget
where the old warmup costs at most 10% (400 x rollouts per update); the page uses the redo below that budget and the
original run from it on. With them, the small-batch corner: batch 16 (one prompt) at 5.66e-5 .. 1.6e-4 and 2.26e-4 at
batch 32 and 64, to 131,072 rollouts. Same recipe otherwise (16 validation samples); every run first runs the one-GPU
fastrl tests. Borrowed 2-GPU pods r<i>.

    python plans/rl_scale_plan.py /tmp/synth/plans   # -> rls2-, rls100m-, rls50m-, rls20r-<pod>.json
"""
import json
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
    return max(EARLY[-1], -(-need // VAL_ROLLOUTS) * VAL_ROLLOUTS) if need > EARLY[-1] else EARLY[-1]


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


def redo_plans():
    """pod -> plan: the redo cells and the corner cells packed onto 2-GPU pods, longest runs first."""
    jobs = [redo_job(p, lr, redo_budget(p)) for p in sorted(PROMPTS) for lr in LRS]
    jobs += [redo_job(p, lr, 2 ** 17) for p, lrs in CORNER.items() for lr in lrs]
    cost = lambda j: int(j["cmds"][1][j["cmds"][1].index("--steps") + 1]) * int(j["cmds"][1][j["cmds"][1].index("--batch") + 1])
    pods, room = [], []
    for j in sorted(jobs, key=lambda j: (-j["share"], -cost(j))):
        i = next((i for i, r in enumerate(room) if r >= j["share"] - 1e-9), None)
        if i is None:
            pods.append([]), room.append(2.0)
            i = len(pods) - 1
        pods[i].append(j)
        room[i] -= j["share"]
    return {f"r{i}": {"data": [DATA], "jobs": js} for i, js in enumerate(pods)}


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
    pods, room = [], []
    for j in sorted(jobs, key=lambda j: (-j["share"], -left(j))):
        i = next((i for i, r in enumerate(room) if r >= j["share"] - 1e-9), None)
        if i is None:
            pods.append([]), room.append(2.0)
            i = len(pods) - 1
        pods[i].append(j)
        room[i] -= j["share"]
    return {f"c{i}": {"data": [DATA], "jobs": js} for i, js in enumerate(pods)}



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
    # the 50m restarted with the 10-update warmup (2026-11-24 ~04:30Z); its 20-step-warmup runs keep the plain names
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
    pods, room = [], []
    for j in sorted(jobs, key=lambda j: -j["share"]):
        i = next((i for i, r in enumerate(room) if r >= j["share"] - 1e-9), None)
        if i is None:
            pods.append([]), room.append(2.0)
            i = len(pods) - 1
        pods[i].append(j)
        room[i] -= j["share"]
    return {f"f{i}": {"data": [DATA], "jobs": js} for i, js in enumerate(pods)}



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
    jobs.sort(key=lambda j: -int(j["cmds"][1][j["cmds"][1].index("--steps") + 1]))
    return {f"x{i // 2}": {"data": [DATA], "jobs": jobs[i:i + 2]} for i in range(0, len(jobs), 2)}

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
    pods, room = [], []
    for j in sorted(jobs, key=lambda j: (-j["share"], -cost(j))):
        i = next((i for i, r in enumerate(room) if r >= j["share"] - 1e-9), None)
        if i is None:
            pods.append([]), room.append(2.0)
            i = len(pods) - 1
        pods[i].append(j)
        room[i] -= j["share"]
    return {f"v{i}": {"data": [DATA], "jobs": js} for i, js in enumerate(pods)}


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


def lv_job(base, micro, name, prompts, lr, budget, at=G_AT):
    """g_job's run for any base: `name` from `base` to `budget` rollouts with `micro`-row micro-batches, validated at the
    `at` budgets below it (those on a step boundary) and at the budget."""
    per_step, run = MINIBATCHES * prompts * N, f"runs/{DATA}/rls/{name}"
    return {"run": run, "done": "COMPLETE.json", "inputs": [base], "share": 1.0, "gpus": 1, "cmds": [GATE_WU, [
        "fastrl.py", "--base", base, "--data", f"data/{DATA}", "--out", run, "--batch", str(MINIBATCHES * prompts),
        "--minibatches", str(MINIBATCHES), "--n", str(N), "--micro", str(micro), "--lr", f"{lr:g}", "--seed", "0",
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


# The 5B ladder (user, 2026-11-30: "move to 5B across the board"): the 50m, 100m and 200m pretrained on 5B tokens, the
# same SFT (export.py at step 1875: chess/bases/cot410noinj_<size>_5B@1875, exported 2026-11-30; the 20m's re-export
# matched its base byte for byte), each with the 200m's two-phase protocol: phase A 32 ... 512 rollouts per update x the
# five rates to 256k, phase B every batch size at the two adjacent rates phase A picks (choose_giant_lrs) to G_BUDGET,
# the phase-A runs at those rates continuing. The 200m's flags (lv_job): fastrl --fast, 32 validation samples, every
# validation kept, the 10-update warmup. One-GPU pods (the 2-GPU ones queued for hours on 2026-11-28).
FIVE_B_MICRO = {"50m": MID_MICRO, "100m": BIG_MICRO, "200m": GIANT_MICRO}  # micro-batch rows per size, as its 1B runs
# validations: four per doubling of rollouts (user, 2026-11-30: twice the 200m's G_AT), at 1, 1.25, 1.5 and 1.75 x each
# power of two from 4,096 (round numbers, so on a step boundary for most batches)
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
    wu, gpus = ["--warmup-updates", str(WU)], 1
    return {"run": run, "done": "COMPLETE.json", "inputs": [base], "share": 1.0, "gpus": gpus, "cmds": [GATE_WU, [
        "fastrl.py", "--base", base, "--data", f"data/{DATA}", "--out", run, "--batch", str(MINIBATCHES * prompts),
        "--minibatches", str(MINIBATCHES), "--n", str(N), "--micro", str(MICRO), "--lr", f"{lr:g}", "--seed", "0",
        *(["--gpus", str(gpus)] if gpus > 1 else []), "--steps", str(EXT_BUDGET // per_step), "--val-rollouts", str(EXT_VAL), "--val-n", "32", "--save-val-ckpts", *wu,
        "--patience", "1000000", "--collapse", "0.5", "--decode-mem-gb", "44", "--wandb-project", "synth-chess-rls",
        "--wandb-id", wandb_id(name)]]}


def ext_plans():
    """pod -> plan (user 2026-11-28): the 20m-1B and 20m-5B continued from 2M to 8M rollouts, whether the frontier bends
    into a sigmoid. The same cells for both: lr 8e-5 at 256 ... 4,096 rollouts per update and 1.13e-4 at 1,024 ... 4,096,
    which bracket the band's predicted position (B/lr^2 ~ x^0.6) by a factor 2 on each side at 4M and 8M; one run per
    one-GPU pod (the 2-GPU pods queued for hours on 2026-11-28). (Launched first, 06:50Z, on the 1B's original 20-step-warmup
    runs; switched at ~10:10Z to the _wu10 runs, whose 0-2M curve the page shows: the two differ by up to 3 points at 2M.)"""
    jobs = [ext_job(m, p, lr) for m in ("20m", "20m-5b") for lr, ps in EXT_CELLS.items() for p in ps]
    return {f"{'w' if '_1B_' in j['run'] else 'f'}{i % 8}": {"data": [DATA], "jobs": [j]} for i, j in enumerate(jobs)}


def choose_giant_lrs(root, name=g_name):
    """Phase B's rates from phase A's best.json files under root (runs/<DATA>/rls synced): per rate, the best batch's
    score (validation pass@1 smoothed over three neighbouring validations) at each budget from 64k to 256k, averaged over
    those budgets; the two adjacent rates (a factor sqrt 2 apart) with the highest sum. Returns (lrs, per-rate means).
    name(prompts, lr): the run names (the 200m's; a 5B ladder size's: lambda p, lr: f_name(size, p, lr))."""
    import os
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


if __name__ == "__main__":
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
