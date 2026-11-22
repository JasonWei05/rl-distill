"""The band RL lr sweep's pack.py plans: per (model, band) one 4-GPU pod running its 4 lrs, one run per GPU.

Bases: the 1B-token pretrained models SFT'd on the cot410 noinj traces, final step (chess/bases/cot410noinj_<size>_1B@1875,
export.py). Data: chess_rlb_b1 / chess_rlb_b4 (rl_band_data.py: the band's 3,000 train puzzles, validation on its 300 val
puzzles x 4 every 20 steps, no early stop). fastrl.py: GRPO, PPO clip x TIS (cap 2), group size 4, 4 updates per step of
PROMPTS[size] prompts each (rollouts per update about inversely proportional to size), 20 warmup steps, 2,000 steps.

    python rl_band_plan.py /tmp/synth/plans   # -> rlb-<size>-<band>.json
"""
import json
import sys

PROMPTS = {"50m": 128, "100m": 64, "200m": 32, "410m": 16}  # prompts per mini-batch (update)
MICRO = {"50m": 32, "100m": 16, "200m": 8, "410m": 4}  # samples per micro-batch
LRS = (2e-6, 5e-6, 1e-5, 2e-5)
BANDS = ("b1", "b4")
MINIBATCHES, N, STEPS = 4, 4, 2000


def run_name(size, lr):
    return f"{size}_1B_noinj_b{PROMPTS[size]}x{MINIBATCHES}_n{N}_lr{lr:g}"


def plan(size, band):
    data, base = f"chess_rlb_{band}", f"chess/bases/cot410noinj_{size}_1B@1875"
    jobs = []
    for lr in LRS:
        name = run_name(size, lr)
        run = f"runs/{data}/rl/{name}"
        jobs.append({"run": run, "done": "COMPLETE.json", "inputs": [base], "share": 1.0, "gpus": 1, "cmds": [[
            "fastrl.py", "--base", base, "--data", f"data/{data}", "--out", run, "--batch", str(MINIBATCHES * PROMPTS[size]),
            "--minibatches", str(MINIBATCHES), "--n", str(N), "--micro", str(MICRO[size]), "--lr", f"{lr:g}",
            "--seed", "0", "--steps", str(STEPS), "--decode-mem-gb", "60",
            "--wandb-project", "synth-chess-rlb", "--wandb-id", f"rlb-{band}-{name}"]]})
    return {"data": [data], "jobs": jobs}


if __name__ == "__main__":
    for size in PROMPTS:
        for band in BANDS:
            path = f"{sys.argv[1]}/rlb-{size}-{band}.json"
            json.dump(plan(size, band), open(path, "w"), indent=1)
            print(path)
