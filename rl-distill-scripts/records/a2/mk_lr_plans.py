"""mk_lr_plans.py: peak-rate sweep for start matching, to replace "2x the student's pretraining rate" (which varies by
level) with one rate per student size (user, 2027-01-02: "ok let's find a set peak lr across levels"). Levels 1 and 4
(the extremes), students 20m / 50m / 100m, peak rates 1.41e-3, 7.1e-4, 3.5e-4; everything else as the level's
8,000-step run (same 1,024,000 traces, 8,000 x 128, warmup 100, cosine to 10%, weight decay 0.1, eval 64 samples).
The existing runs are the sweep's high-rate points (L1 5.66e-3 / 4e-3 / 4e-3, L4 2.83e-3).

  fkl_plans/chess-a2-fkl-lr-<size>.json  one pod per size (6 runs): 100m on 8 GPUs, 50m and 20m on 4

Runs runs/fkl_a2_lr/a2l<L>_10m_to_<size>_b128_s8000_lr<lr>_wd0.1 (a separate prefix: results.py reads runs/fkl_a2).
Writes nothing but the three plan files."""
import json, os
D = os.path.dirname(os.path.abspath(__file__))
BANDS = [f"data/chess_rl5_b{k}" for k in (1, 2, 3)]
SFT = {1: 1250, 4: 10000}
CHUNK = {"20m": 16, "50m": 16, "100m": 8}
for size in ("100m", "50m", "20m"):
    jobs = []
    for level in (4, 1):
        base = lambda s: f"chess/bases/a2l{level}_{s}@{SFT[level]}"
        traces = f"fkl/traces_a2l{level}_10m_b1b2b3_1024k"
        for lr in ("1.41e-3", "7.1e-4", "3.5e-4"):
            name = f"a2l{level}_10m_to_{size}_b128_s8000_lr{lr}_wd0.1"
            run = f"runs/fkl_a2_lr/{name}"
            jobs.append({"run": run, "done": "eval_n64.json", "inputs": [traces, base("10m"), base(size)], "share": 1.0, "gpus": 1, "cmds": [
                ["fkl.py", "--traces", traces, "--teacher", base("10m"), "--student", base(size), "--lr", lr, "--min-lr-frac", "0.1", "--warmup", "100",
                 "--weight-decay", "0.1", "--steps", "8000", "--batch", "128", "--chunk", str(CHUNK[size]), "--val-every", "100", "--val-at", "25", "50",
                 "--save-every", "4000", "--out", run, "--wandb-project", "synth-chess-fkl", "--wandb-id", "lrsweep_" + name],
                ["fkl_eval.py", "--run", run, "--step", "8000", "--data", *BANDS, "--n", "64", "--seed", "0", "--mem-gb", "48", "--out", f"{run}/eval_n64.json"]]})
    with open(f"{D}/fkl_plans/chess-a2-fkl-lr-{size}.json", "w") as f:
        json.dump({"data": [os.path.basename(d) for d in BANDS], "jobs": jobs}, f, indent=1)
    print(f"chess-a2-fkl-lr-{size}", len(jobs), "jobs")
