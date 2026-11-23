"""The batch size x learning rate RL sweep's pack.py plans (after DeepSeek LLM, arXiv 2401.02954, section 3.1: the
optimal batch size and learning rate as functions of the compute budget), preliminary grid.

Base: the 20m pretrained on 1B tokens, SFT'd on the cot410 noinj traces (chess/bases/cot410noinj_20m_1B@1875). Data:
chess_rlb_b1full (rl_bands.py --n-train 0 + rl_band_data.py: every B1 puzzle of the RL pool outside the 300 validation
puzzles' games; validation on those 300 x 16 samples).
fastrl.py: GRPO, PPO clip x TIS (cap 2), group size 16, 4 updates per step of PROMPTS prompts each, 20 warmup steps,
constant lr. Every run trains to its rollout budget (no patience stop; --collapse 0.5 ends a collapsed run) and
validates every 32,768 rollouts, so every (batch, lr) has scores at the same budgets; best.json keeps the cumulative
training TFLOPs of each validation.
Grid: PROMPTS x LRS, plus LOW_LR for the two smallest batches; 2^20 rollouts each, 2^21 for the largest batch (64
steps would be a third warmup).
Four 4-GPU pods, named by rollouts per update. A run per GPU, except the 16-prompt runs, two per GPU. bench.py on an
H100, s per step alone at 4 / 16 / 64 prompts per update: 5.3 / 11.4 / 38.6, a validation 39-43 s; two 16-prompt runs
on a GPU 17.7 each (1.29x the throughput); four 4-prompt runs 10.3 each (2x, but 13 h a run); four 16-prompt runs do
not fit (22 GB each at an 12 GB KV budget).

    python rl_scale_plan.py /tmp/synth/plans   # -> rls-<pod>.json
"""
import json
import sys

BASE, DATA = "chess/bases/cot410noinj_20m_1B@1875", "chess_rlb_b1full"
MINIBATCHES, N, MICRO, VAL_ROLLOUTS = 4, 16, 64, 32768
LRS, LOW_LR = (2e-5, 4e-5, 8e-5, 1.6e-4), 1e-5
# prompts per update: (rollout budget, GPU share, sampler KV budget in GB)
PROMPTS = {4: (2 ** 20, 1.0, 60), 16: (2 ** 20, 0.5, 24), 64: (2 ** 20, 1.0, 60), 256: (2 ** 21, 1.0, 60)}


def lrs(prompts):
    return (LOW_LR, *LRS) if prompts <= 16 else LRS


def run_name(prompts, lr):
    return f"20m_1B_noinj_b{prompts}x{MINIBATCHES}_n{N}_lr{lr:g}"


def job(prompts, lr):
    budget, share, mem = PROMPTS[prompts]
    name, per_step = run_name(prompts, lr), MINIBATCHES * prompts * N
    run = f"runs/{DATA}/rls/{name}"
    return {"run": run, "done": "COMPLETE.json", "inputs": [BASE], "share": share, "gpus": 1, "cmds": [[
        "fastrl.py", "--base", BASE, "--data", f"data/{DATA}", "--out", run, "--batch", str(MINIBATCHES * prompts),
        "--minibatches", str(MINIBATCHES), "--n", str(N), "--micro", str(MICRO), "--lr", f"{lr:g}", "--seed", "0",
        "--steps", str(budget // per_step), "--val-rollouts", str(VAL_ROLLOUTS), "--patience", "1000000",
        "--collapse", "0.5", "--decode-mem-gb", str(mem), "--wandb-project", "synth-chess-rls",
        "--wandb-id", f"rls-{name}"]]}


def plans():
    """pod -> plan, named by rollouts per update; the fifth 64-rollout run goes with the 256-rollout ones (3.5 GPUs)."""
    runs = {"b64": [(4, lr) for lr in lrs(4)[:4]], "b256": [(4, lrs(4)[4]), *((16, lr) for lr in lrs(16))],
            "b1024": [(64, lr) for lr in lrs(64)], "b4096": [(256, lr) for lr in lrs(256)]}
    return {pod: {"data": [DATA], "jobs": [job(*r) for r in rs]} for pod, rs in runs.items()}


if __name__ == "__main__":
    for pod, plan in plans().items():
        path = f"{sys.argv[1]}/rls-{pod}.json"
        json.dump(plan, open(path, "w"), indent=1)
        print(path, len(plan["jobs"]), "jobs,", sum(j["share"] for j in plan["jobs"]), "GPUs of shares")
