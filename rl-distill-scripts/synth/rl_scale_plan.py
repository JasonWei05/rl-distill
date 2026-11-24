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

    python rl_scale_plan.py /tmp/synth/plans   # -> rls2-<pod>.json, rls100m-<pod>.json, rls50m-<pod>.json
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


def mid_lrs(prompts):
    """The 50m's rates: four sqrt 2 apart, one rung higher from 32 prompts (512 rollouts) per update."""
    return LRS[:4] if prompts <= 16 else LRS[1:]
MINIBATCHES, N, MICRO, VAL_ROLLOUTS, EARLY = 4, 16, 64, 32768, (8192, 16384)
LRS = (4e-5, 5.66e-5, 8e-5, 1.13e-4, 1.6e-4)
# prompts per update: (rollout budget, GPUs, share of each, sampler KV budget in GB)
PROMPTS = {2: (2 ** 19, 1, 0.25, 12), 4: (2 ** 20, 1, 0.25, 12), 8: (2 ** 20, 1, 0.5, 24), 16: (2 ** 21, 1, 0.5, 24),
           32: (2 ** 21, 1, 1.0, 60), 64: (2 ** 21, 1, 1.0, 60), 128: (2 ** 21, 1, 1.0, 60), 256: (2 ** 21, 1, 1.0, 60)}
FIRST = {4: (1e-5, 2e-5, 4e-5, 8e-5, 1.6e-4), 16: (1e-5, 2e-5, 4e-5, 8e-5, 1.6e-4), 64: (2e-5, 4e-5, 8e-5, 1.6e-4),
         256: (2e-5, 4e-5, 8e-5, 1.6e-4)}
CONTINUED, EARLY_AGAIN, EARLY_MAX = (16, 64), (4, 16), 32


def cells(prompts):
    """The learning rates run at this batch size: the grid's and the preliminary grid's."""
    return sorted({*LRS, *FIRST.get(prompts, ())})


def run_name(prompts, lr, size="20m"):
    return f"{size}_1B_noinj_b{prompts}x{MINIBATCHES}_n{N}_lr{lr:g}"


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
    return {"run": run, "done": "COMPLETE.json", "inputs": [MID_BASE], "share": share, "gpus": 1, "cmds": [GATE, [
        "fastrl.py", "--base", MID_BASE, "--data", f"data/{DATA}", "--out", run, "--batch", str(MINIBATCHES * prompts),
        "--minibatches", str(MINIBATCHES), "--n", str(N), "--micro", str(MID_MICRO if share == 1.0 else MID_MICRO // 2),
        "--lr", f"{lr:g}", "--seed", "0",
        "--steps", str(budget // per_step), "--val-rollouts", str(VAL_ROLLOUTS), "--val-n", str(MID_VAL_N), "--save-val-ckpts",
        *(["--val-at", *map(str, EARLY)] if prompts <= 32 else []), "--patience", "1000000", "--collapse", "0.5",
        "--decode-mem-gb", str(mem), "--wandb-project", "synth-chess-rls", "--wandb-id", wandb_id(name)]]}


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


if __name__ == "__main__":
    for pod, plan in mid_plans().items():
        json.dump(plan, open(f"{sys.argv[1]}/rls50m-{pod}.json", "w"), indent=1)
    for pod, plan in wide_plans().items():
        json.dump(plan, open(f"{sys.argv[1]}/rls100m-{pod}.json", "w"), indent=1)
    for pod, plan in plans().items():
        path = f"{sys.argv[1]}/rls2-{pod}.json"
        json.dump(plan, open(path, "w"), indent=1)
        print(path, len(plan["jobs"]), "jobs,", sum(j["share"] * j["gpus"] for j in plan["jobs"]), "GPUs of shares")
